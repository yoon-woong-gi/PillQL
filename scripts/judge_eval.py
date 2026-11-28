"""LLM-as-a-judge 정답(data/judge/*.json)으로 실행 결과를 채점 (표본 아님 → 가중치 없이 그대로 계산).

지표 (질의마다)
  ③ 증상 판단   : 제품 단위 정밀도·재현율·F1 (모집단 = 외용제 후보 1,089개 중 복용약 제외)
  ⑦ 판정        : 시스템과 판정자가 모두 '증상에 맞다'고 본 제품에서, 시스템 판정 = 판정자 판정(D11 inclusive, 두 라벨 중 강한 쪽)
  최종 답        : '써도 되는 약'(증상 맞음 + 경고 언급없음, D1) 집합의 정밀도·재현율·F1, 개수
지원하는 결과 형식
  파이프라인 실행  : <run>/Q*/result.csv (판정 열)  — ③만 있는 실행은 stage3_filtered.csv 로 ③만 채점
  baselines.py    : <run>/Q*/result.csv (판단 열: safe/warned/unfit) 또는 <run>/k*/Q*/result.csv (RAG)

usage:
  python3 scripts/judge_eval.py 이름=data/runs/final 이름2=data/runs/baseline_single ... [-o data/judge/eval_report.md]
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
from judge import Q_TAKING, load_json, sid, symptom_key, topical, verdict_key  # noqa: E402
from pillql.pipeline import find_product, load_drugs  # noqa: E402
from pillql.queries import ALL_QUERIES  # noqa: E402

LEVEL = {"언급없음": 0, "상의": 1, "금지": 2}
SAFE = {"언급없음", "경고없음", "safe"}


def prf(sys_set, gt_set):
    tp, fp, fn = len(sys_set & gt_set), len(sys_set - gt_set), len(gt_set - sys_set)
    p = tp / (tp + fp) if tp + fp else float("nan")
    r = tp / (tp + fn) if tp + fn else float("nan")
    f = 2 * p * r / (p + r) if p == p and r == r and p + r else float("nan")
    return p, r, f, tp, fp, fn


def f3(x):
    return "-" if x != x else f"{x:.3f}"


class Truth:
    """질의별 정답: 증상 적합 집합, 제품별 판정자 판정, '써도 되는 약' 집합."""

    def __init__(self):
        drugs = load_drugs()
        sym, ver = load_json("symptom_labels.json"), load_json("verdict_labels.json")
        cand = topical(drugs)
        self.name = dict(zip(drugs["item_seq"], drugs["name"]))
        self.q = {}
        for qid, cfg in ALL_QUERIES.items():
            if not any(qid in v for v in sym.values()):      # 정답을 아직 안 만든 질의 (예: 검증용 질의 판정 전)
                continue
            tk = find_product(drugs, cfg.taking_product).iloc[0]["item_seq"]
            c = cand[cand["item_seq"] != tk]
            s = Q_TAKING[qid]
            fit, level, missing_sym = set(), {}, 0
            for _, r in c.iterrows():
                lab = sym.get(sid(symptom_key(r)))
                if lab is None or qid not in lab:
                    missing_sym += 1
                    continue
                if lab[qid] == "예":
                    fit.add(r["item_seq"])
                v = ver.get(verdict_key(r))
                if v and s in v:
                    level[r["item_seq"]] = max(v[s]["t"], v[s]["o"], key=LEVEL.get)
            safe = {i for i in fit if level.get(i) == "언급없음"}
            self.q[qid] = {"universe": set(c["item_seq"]), "fit": fit, "level": level, "safe": safe,
                           "fit_unlabeled": {i for i in fit if i not in level}, "missing_sym": missing_sym}


def load_result(run: Path, qid: str):
    """반환: (증상 통과 집합 or None, {제품: 시스템 판정} or None, '써도 되는 약' 집합 or None)."""
    f = run / qid / "result.csv"
    if f.exists():
        df = pd.read_csv(f, dtype=str, encoding="utf-8-sig").fillna("")
        if "판정" in df:                                   # 파이프라인
            key = "품목일련번호"
            v = dict(zip(df[key], df["판정"]))
            return set(df[key]), v, {k for k, x in v.items() if x in SAFE}
        if "판단" in df:                                   # 베이스라인
            df = df[df["item_seq"] != ""]
            fit = set(df.loc[df["판단"].isin(["safe", "warned"]), "item_seq"]) if "fit" in df else None
            return fit, None, set(df.loc[df["판단"] == "safe", "item_seq"])
    f3_ = run / qid / "stage3_filtered.csv"
    if f3_.exists():
        return set(pd.read_csv(f3_, dtype=str)["item_seq"]), None, None
    return None


def eval_run(label, run: Path, T: Truth, out: list):
    rows = []
    for qid in T.q:
        res = load_result(run, qid)
        if res is None:
            continue
        fit_sys, ver_sys, safe_sys = res
        t = T.q[qid]
        row = {"실행": label, "질의": qid}
        if fit_sys is not None:
            p, r, f, tp, fp, fn = prf(fit_sys & t["universe"], t["fit"])
            row.update({"③ 정밀도": f3(p), "③ 재현율": f3(r), "③ F1": f3(f), "③ 통과(시스템/정답)": f"{len(fit_sys)}/{len(t['fit'])}"})
        if ver_sys is not None:
            both = [i for i in fit_sys & t["fit"] if i in t["level"]]
            ok = sum(ver_sys[i] == t["level"][i] for i in both)
            row["⑦ 판정 정확도"] = f"{ok / len(both):.3f} ({ok}/{len(both)})" if both else "-"
        if safe_sys is not None and t["fit_unlabeled"]:
            row["최종 정밀도"] = f"(정답의 경고 판정 {len(t['fit_unlabeled'])}개 없음)"
        elif safe_sys is not None:
            p, r, f, tp, fp, fn = prf(safe_sys, t["safe"])
            row.update({"최종 정밀도": f3(p), "최종 재현율": f3(r), "최종 F1": f3(f),
                        "써도 되는 약 (시스템/정답)": f"{len(safe_sys)}/{len(t['safe'])}",
                        # 대상 사용자에게 가장 위험한 오류 = 쓰면 안 되는(증상에 안 맞거나 경고가 있는) 약을 '써도 된다'고 한 것
                        "잘못 추천": fp, "놓침": fn})
        rows.append(row)
    return rows


def confusion(run: Path, T: Truth, qid: str):
    res = load_result(run, qid)
    if not res or res[1] is None:
        return None
    fit_sys, ver_sys, _ = res
    t = T.q[qid]
    both = [i for i in fit_sys & t["fit"] if i in t["level"]]
    if not both:
        return None
    return pd.crosstab(pd.Series([ver_sys[i] for i in both], name="시스템"),
                       pd.Series([t["level"][i] for i in both], name="정답"))


def md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.fillna("").iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def expand(spec: str):
    """'이름=경로' → [(이름, 경로)], RAG 처럼 k*/ 하위 폴더가 있으면 k 별로 펼침."""
    name, _, p = spec.partition("=")
    p = Path(p or name)
    ks = sorted(p.glob("k*/"), key=lambda x: int(x.name[1:]) if x.name[1:].isdigit() else 0)
    return [(f"{name} {k.name}", k) for k in ks] if ks else [(name, p)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("-o", "--out", default=str(ROOT / "data" / "judge" / "eval_report.md"))
    ap.add_argument("--confusion", help="혼동행렬을 낼 실행 이름")
    a = ap.parse_args()
    T = Truth()
    lines = ["# LLM-as-a-judge 기준 평가\n", "## 정답 규모\n",
             "| 질의 | 증상 적합 (정답) | 그중 경고 판정 있음 | 써도 되는 약 (정답) | 증상 판정 누락 |", "|---|---|---|---|---|"]
    for qid, t in T.q.items():
        lines.append(f"| {qid} | {len(t['fit'])} | {len(t['fit']) - len(t['fit_unlabeled'])} | {len(t['safe'])} | {t['missing_sym']} |")
    allrows, runs = [], []
    for spec in a.runs:
        for label, p in expand(spec):
            runs.append((label, p))
            allrows += eval_run(label, p, T, lines)
    df = pd.DataFrame(allrows)
    lines += ["\n## 실행별 결과\n", md(df), ""]
    for label, p in runs:
        if a.confusion and label != a.confusion:
            continue
        for qid in T.q:
            cm = confusion(p, T, qid)
            if cm is not None and (a.confusion or label == runs[0][0]):
                lines += [f"\n### 혼동행렬: {label} {qid} (행 = 시스템, 열 = 정답, 두 쪽 모두 증상에 맞다고 본 제품)\n",
                          md(cm.reset_index()), ""]
    text = "\n".join(lines)
    Path(a.out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
