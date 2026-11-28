"""판정자 교차 검증: 다른 계열 모델(GPT, 예: Codex)이 같은 기준·같은 입력으로 표본을 다시 판정 → Claude 판정자와의 일치율.

목적: 정답(LLM-as-a-judge)을 만든 Claude 와 시스템의 추출(임시 결과)이 같은 계열이라 생기는 '순환 평가' 우려를 줄임.
두 번째 판정자에게는 Claude 판정 결과·시스템 결과를 주지 않음 (blind). 표본 구성은 파일에 적지 않고 채점할 때 다시 계산.

표본 (seed 고정)
  증상 판단 : 다툼 문구(어떤 질의에서든 시스템 ③ 결정 ≠ Claude 판정) 전부
              + 무작위 40개(Claude 가 어느 질의에서든 '예'라고 한 문구) + 무작위 40개(전부 '아니오')
  경고 판정 : 다툼 항목(시스템 판정 ≠ Claude 판정, 정방향 근거 불일치, Claude 판정에 '상의'가 있는 항목) 전부
              + 무작위 30개(경고 있음) + 무작위 30개(전부 언급없음)
  → 순서를 섞어서 한 파일로 내보냄 (다툼 항목이 어느 것인지 판정자가 알 수 없게)

usage:
  python3 scripts/xcheck.py export            # data/judge/xcheck/todo_*.jsonl, prompt_*.txt
  python3 scripts/xcheck.py check             # 두 번째 판정자용: 출력 파일 형식만 검사 (Claude 판정은 보지 않음)
  python3 scripts/xcheck.py agree             # out_*.jsonl 이 생긴 뒤: 일치율 → data/judge/xcheck/agreement_report.md
"""
import argparse
import json
import random
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
from judge import (Q_TAKING, TAKING, load_json, sid, symptom_key, symptom_prompt, topical,  # noqa: E402
                   verdict_key, verdict_prompt)
from pillql import operators as op  # noqa: E402
from pillql.pipeline import find_product, load_drugs  # noqa: E402
from pillql.queries import QUERIES  # noqa: E402

XD = ROOT / "data" / "judge" / "xcheck"
RUN = ROOT / "data" / "runs" / "final"
LEVEL = {"언급없음": 0, "상의": 1, "금지": 2}
SEED = 0


def strata():
    """(증상 문구 id → 층, 경고 항목 id → 층). 채점 때도 같은 함수로 다시 계산."""
    drugs = load_drugs()
    cand = topical(drugs)
    sym, ver = load_json("symptom_labels.json"), load_json("verdict_labels.json")
    texts = {symptom_key(r) for _, r in cand.iterrows()} - {""}
    # 증상: 시스템 ③ 결정 (②에서 빠진 문구는 '아니오'로 봄)
    contested = set()
    for qid in QUERIES:
        passed = set(pd.read_csv(RUN / qid / "stage3_filtered.csv", dtype=str)["item_seq"])
        sys_yes = {symptom_key(r) for _, r in cand.iterrows() if r["item_seq"] in passed}
        for t in texts:
            if (t in sys_yes) != (sym[sid(t)][qid] == "예"):
                contested.add(sid(t))
    rest = sorted({sid(t) for t in texts} - contested)
    pos = [i for i in rest if any(sym[i][q] == "예" for q in QUERIES)]
    neg = [i for i in rest if i not in pos]
    rnd = random.Random(SEED)
    s_str = {i: "다툼" for i in contested}
    s_str |= {i: "무작위-예있음" for i in rnd.sample(pos, min(40, len(pos)))}
    s_str |= {i: "무작위-전부아니오" for i in rnd.sample(neg, min(40, len(neg)))}

    # 경고: 시스템 판정·근거와 Claude 판정 비교
    by_item = cand.set_index("item_seq")
    v_contested = set()
    for qid in QUERIES:
        s = Q_TAKING[qid]
        table = json.loads((RUN / qid / "table.json").read_text())
        for r in table:
            k = verdict_key(by_item.loc[str(r["item_seq"])])
            v = ver.get(k)
            if not v:
                continue
            gl = max(v[s]["t"], v[s]["o"], key=LEVEL.get)
            fwd = any(m["direction"].startswith("정방향") for m in r["matched"])
            if r["verdict"] != gl or (fwd and v[s]["t"] == "언급없음"):
                v_contested.add(k)
    v_contested |= {k for k, v in ver.items() if any("상의" in (v[s]["t"], v[s]["o"]) for s in TAKING.values())}
    v_rest = sorted(set(ver) - v_contested)
    warn = [k for k in v_rest if any("금지" in (ver[k][s]["t"], ver[k][s]["o"]) for s in TAKING.values())]
    none = [k for k in v_rest if k not in warn]
    rnd = random.Random(SEED + 1)
    v_str = {k: "다툼" for k in v_contested}
    v_str |= {k: "무작위-경고있음" for k in rnd.sample(warn, min(30, len(warn)))}
    v_str |= {k: "무작위-전부언급없음" for k in rnd.sample(none, min(30, len(none)))}
    return s_str, v_str


def export(_a):
    drugs = load_drugs()
    cand = topical(drugs)
    s_str, v_str = strata()
    sym_items = {sid(symptom_key(r)): symptom_key(r) for _, r in cand.iterrows()}
    ver_items = {}
    for _, r in cand.iterrows():
        k = verdict_key(r)
        if k in v_str and k not in ver_items:
            ver_items[k] = {"id": k, "ingredients": op._norm(r["ingredient"]),
                            "label": op.extract_prompt(r) or "(주의사항 없음)"}
    rnd = random.Random(SEED + 2)
    s_list = [{"id": i, "efficacy": sym_items[i]} for i in sorted(s_str)]
    v_list = [ver_items[k] for k in sorted(v_str)]
    rnd.shuffle(s_list), rnd.shuffle(v_list)
    XD.mkdir(parents=True, exist_ok=True)
    half = (len(v_list) + 1) // 2
    files = [("sym", s_list, symptom_prompt), ("ver1", v_list[:half], verdict_prompt(drugs)),
             ("ver2", v_list[half:], verdict_prompt(drugs))]
    for name, items, pf in files:
        todo, out = XD / f"todo_{name}.jsonl", XD / f"out_{name}.jsonl"
        todo.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in items))
        (XD / f"prompt_{name}.txt").write_text(pf(todo, out))
    print(f"증상 문구 {len(s_list)}개 (다툼 {sum(v == '다툼' for v in s_str.values())}), "
          f"경고 항목 {len(v_list)}개 (다툼 {sum(v == '다툼' for v in v_str.values())}) → {XD}")


def kappa(a: list, b: list) -> float:
    n = len(a)
    if not n:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    cats = set(a) | set(b)
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def f3(x):
    return "-" if x != x else f"{x:.3f}"


def read_out(name):
    p = XD / f"out_{name}.jsonl"
    if not p.exists():
        return {}
    out = {}
    for line in p.read_text().splitlines():
        if line.strip():
            o = json.loads(line)
            out[o["id"]] = o
    return out


def agree(_a):
    sym, ver = load_json("symptom_labels.json"), load_json("verdict_labels.json")
    s_str, v_str = strata()
    gs = read_out("sym")
    gv = read_out("ver1") | read_out("ver2")
    model = (XD / "judge_model.txt").read_text().strip() if (XD / "judge_model.txt").exists() else "(기록 없음)"
    lines = ["# 판정자 교차 검증 (Claude 판정자 vs 두 번째 판정자)\n", f"- 두 번째 판정자: {model}",
             f"- 표본: 증상 문구 {len(s_str)}개 중 {len(gs)}개 응답, 경고 항목 {len(v_str)}개 중 {len(gv)}개 응답",
             "- '다툼' = 시스템과 Claude 판정자가 다르게 본 항목 (평가 결과를 좌우하는 항목). '무작위' = 나머지에서 무작위 추출\n"]

    lines += ["## 증상 판단 (예/아니오)\n", "| 질의 | 층 | 항목 수 | 일치율 | 카파 |", "|---|---|---|---|---|"]
    dis_rows = []
    for qid in QUERIES:
        for layer in ["다툼", "무작위-예있음", "무작위-전부아니오", "전체"]:
            ids = [i for i in gs if i in s_str and (layer == "전체" or s_str[i] == layer)]
            a = [sym[i][qid] for i in ids]
            b = [gs[i].get(qid) for i in ids]
            if not ids:
                continue
            ag = sum(x == y for x, y in zip(a, b)) / len(ids)
            lines.append(f"| {qid} | {layer} | {len(ids)} | {ag:.3f} | {f3(kappa(a, b))} |")
        for i in gs:
            if i in s_str and sym[i][qid] != gs[i].get(qid):
                dis_rows.append({"질의": qid, "층": s_str[i], "Claude": sym[i][qid], "두번째": gs[i].get(qid),
                                 "Claude 메모": sym[i].get("note", ""), "두번째 메모": gs[i].get("note", ""), "id": i})
    lines.append("\n_다툼 층에서 두 번째 판정자가 Claude 편이면 Claude 정답이 지지됨, 시스템 편이면 Claude 기준(정답)이 의심됨._\n")
    # 다툼 층: 두 번째 판정자가 누구 편인가
    drugs = load_drugs()
    cand = topical(drugs)
    lines += ["### 다툼 문구에서 두 번째 판정자는 누구 편인가\n", "| 질의 | 다툼 문구 | Claude 편 | 시스템 편 |", "|---|---|---|---|"]
    for qid in QUERIES:
        passed = set(pd.read_csv(RUN / qid / "stage3_filtered.csv", dtype=str)["item_seq"])
        sys_yes = {sid(symptom_key(r)) for _, r in cand.iterrows() if r["item_seq"] in passed}
        ids = [i for i in gs if s_str.get(i) == "다툼" and ((i in sys_yes) != (sym[i][qid] == "예"))]
        if ids:
            c = sum(gs[i].get(qid) == sym[i][qid] for i in ids)
            lines.append(f"| {qid} | {len(ids)} | {c} | {len(ids) - c} |")

    lines += ["\n## 경고 판정 (금지/상의/언급없음)\n", "| 복용약 | 층 | 항목 수 | t 일치율 | o 일치율 | 합친 수준(D11 inclusive) 일치율 | 카파(합친 수준) |",
              "|---|---|---|---|---|---|---|"]
    names = {sym_: prod for prod, sym_ in TAKING.items()}
    for s in TAKING.values():
        for layer in ["다툼", "무작위-경고있음", "무작위-전부언급없음", "전체"]:
            ids = [k for k in gv if k in v_str and (layer == "전체" or v_str[k] == layer) and isinstance(gv[k].get(s), dict)]
            if not ids:
                continue
            t = sum(ver[k][s]["t"] == gv[k][s].get("t") for k in ids) / len(ids)
            o = sum(ver[k][s]["o"] == gv[k][s].get("o") for k in ids) / len(ids)
            ca = [max(ver[k][s]["t"], ver[k][s]["o"], key=LEVEL.get) for k in ids]
            cb = [max(gv[k][s].get("t", "언급없음"), gv[k][s].get("o", "언급없음"), key=lambda x: LEVEL.get(x, 0)) for k in ids]
            ag = sum(x == y for x, y in zip(ca, cb)) / len(ids)
            lines.append(f"| {s} {names[s][:10]} | {layer} | {len(ids)} | {t:.3f} | {o:.3f} | {ag:.3f} | {f3(kappa(ca, cb))} |")
            if layer == "전체":
                for k, x, y in zip(ids, ca, cb):
                    if x != y:
                        dis_rows.append({"질의": f"복용약 {s}", "층": v_str[k], "Claude": x, "두번째": y,
                                         "Claude 메모": ver[k][s].get("why", ""), "두번째 메모": gv[k][s].get("why", ""), "id": k})
    lines += ["\n## 두 판정자가 다른 항목 (사람이 볼 목록)\n"]
    if dis_rows:
        df = pd.DataFrame(dis_rows)
        df.to_csv(XD / "disagreements.csv", index=False, encoding="utf-8-sig")
        lines.append(f"{len(df)}건 → `data/judge/xcheck/disagreements.csv` (팀원이 이것만 보고 누가 맞는지 판단하면 됨)\n")
    else:
        lines.append("없음\n")
    text = "\n".join(lines)
    (XD / "agreement_report.md").write_text(text)
    print(text)


def check(_a):
    """형식 검사만: 줄 수, id 순서, 허용 값. Claude 판정·시스템 결과는 읽지 않음."""
    ok = True
    for name in ["sym", "ver1", "ver2"]:
        todo = [json.loads(x) for x in (XD / f"todo_{name}.jsonl").read_text().splitlines() if x.strip()]
        p = XD / f"out_{name}.jsonl"
        if not p.exists():
            print(f"{name}: 출력 파일 없음 ({p.name})"); ok = False
            continue
        rows, bad = [], []
        for n, line in enumerate(p.read_text().splitlines(), 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                bad.append(f"{n}번째 줄 JSON 오류")
        if len(rows) != len(todo):
            bad.append(f"줄 수 {len(rows)} (입력 {len(todo)})")
        for i, (t, o) in enumerate(zip(todo, rows), 1):
            if t["id"] != o.get("id"):
                bad.append(f"{i}번째 id 불일치 ({o.get('id')} ≠ {t['id']})")
                continue
            if name == "sym":
                if not all(o.get(q) in ("예", "아니오") for q in QUERIES):
                    bad.append(f"{i}번째: Q1~Q4 값은 예/아니오")
            elif not all(isinstance(o.get(s), dict) and o[s].get("t") in LEVEL and o[s].get("o") in LEVEL
                         for s in TAKING.values()):
                bad.append(f"{i}번째: A/B/C 의 t, o 값은 금지/상의/언급없음")
        print(f"{name}: {'OK' if not bad else '문제 ' + str(len(bad)) + '건'} ({len(rows)}/{len(todo)}줄)")
        for b in bad[:10]:
            print("   ", b)
        ok &= not bad
    print("전체 형식 OK" if ok else "형식 문제를 고친 뒤 다시 실행")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("export")
    sp.add_parser("check")
    sp.add_parser("agree")
    a = ap.parse_args()
    {"export": export, "check": check, "agree": agree}[a.cmd](a)


if __name__ == "__main__":
    main()
