"""채워진 검수 시트로 정확도 계산 (표본층 가중치 반영).

usage: python3 scripts/evaluate.py [--review data/review] [-o data/review/eval_report.md]

A_symptom.csv (③ 증상 판단)
  질의별 정밀도·재현율·F1. '서로 다른 효능 문구' 단위와 '제품' 단위(가중치 × 같은 문구 제품 수) 두 가지로.
  가중치 = 층 크기 / 층 표본 수 → 층별로 뽑은 표본으로 전체를 추정 (Horvitz-Thompson 방식).
  '모름'·빈칸은 제외하고, 얼마나 채워졌는지(검수율)를 함께 보고.
B_verdict.csv (④~⑦ 판정)
  D11 정책별 정답: inclusive = 외용제라벨·복용약라벨 판정 중 강한 쪽 / strict = 외용제라벨 판정만.
  같은 정책의 시스템 판정과 비교: 정확도, 혼동행렬, '경고 없음'(질의의 최종 답) 정밀도·재현율. 가중치 반영.
B_verdict_blind.csv
  같은 행을 blind 시트와 일반 시트에서 다르게 판정한 비율 (검수자가 시스템 답에 끌려갔는지 확인).
"""
import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LEVEL = {"금지": 2, "상의": 1, "언급없음": 0}
YES, NO = {"예", "yes", "Y", "y", "O", "o", "1"}, {"아니오", "아니요", "no", "N", "n", "X", "x", "0"}


def norm_yn(v):
    v = str(v).strip()
    return True if v in YES else False if v in NO else None


def norm_level(v):
    v = str(v).strip().replace(" ", "")
    return v if v in LEVEL else None


def pr(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else float("nan")
    r = tp / (tp + fn) if tp + fn else float("nan")
    f = 2 * p * r / (p + r) if p == p and r == r and p + r else float("nan")
    return p, r, f


def fmt(x):
    return "-" if x != x else f"{x:.3f}"


def eval_symptom(A: pd.DataFrame) -> list[str]:
    out = ["## A. ③ 증상 판단 (가중치 반영 추정)\n"]
    A = A.assign(gt=A["검수_증상적합"].map(norm_yn), sys=A["시스템_증상판단"].eq("통과"))
    out.append("| 질의 | 검수율 | 단위 | 정밀도 | 재현율 | F1 |")
    out.append("|---|---|---|---|---|---|")
    for qid, g in list(A.groupby("질의")) + [("전체", A)]:
        lab = g[g["gt"].notna()]
        lab = lab.assign(gt=lab["gt"].astype(bool))
        cover = f"{len(lab)}/{len(g)}"
        for unit, w in [("문구", lab["가중치"]), ("제품", lab["가중치"] * lab["같은 문구 제품 수"])]:
            tp = (w * (lab["sys"] & lab["gt"])).sum()
            fp = (w * (lab["sys"] & ~lab["gt"])).sum()
            fn = (w * (~lab["sys"] & lab["gt"])).sum()
            p, r, f = pr(tp, fp, fn)
            out.append(f"| {qid} | {cover} | {unit} | {fmt(p)} | {fmt(r)} | {fmt(f)} |")
    out.append("\n_재현율의 분모(정답이 '예'인 탈락 문구)는 '탈락-유사도상위'·'탈락-나머지' 층의 가중치로 추정. "
               "표본이 작으면 오차가 큼 — 층별 검수 수를 함께 볼 것._\n")
    return out


def gt_level(row, policy):
    t, o = norm_level(row["검수_외용제라벨_판정"]), norm_level(row["검수_복용약라벨_판정"])
    if policy == "strict":
        return t
    if t is None or o is None:
        return None
    return max(t, o, key=LEVEL.get)


def eval_verdict(B: pd.DataFrame) -> list[str]:
    out = ["## B. ④~⑦ 최종 판정 (가중치 반영 추정)\n"]
    for policy, sys_col in [("inclusive", "시스템_판정(D11 inclusive)"), ("strict", "시스템_판정(D11 strict)")]:
        if sys_col not in B or B[sys_col].fillna("").eq("").all():
            out.append(f"### D11 = {policy}: 시스템 판정 열이 없음 (해당 정책으로 실행한 결과를 시트에 넣어야 함)\n")
            continue
        g = B.assign(gt=B.apply(lambda r: gt_level(r, policy), axis=1), sys=B[sys_col].fillna(""))
        lab = g[g["gt"].notna()]
        out.append(f"### D11 = {policy} (검수율 {len(lab)}/{len(g)})\n")
        if lab.empty:
            continue
        for unit, w in [("조합", lab["가중치"]), ("제품", lab["가중치"] * lab["같은 라벨·성분 제품 수"])]:
            acc = (w * (lab["sys"] == lab["gt"])).sum() / w.sum()
            sp, gp = lab["sys"].eq("언급없음"), lab["gt"].eq("언급없음")
            p, r, f = pr((w * (sp & gp)).sum(), (w * (sp & ~gp)).sum(), (w * (~sp & gp)).sum())
            out.append(f"- {unit} 단위: 판정 정확도 **{fmt(acc)}**, '경고 없음' 정밀도 {fmt(p)} / 재현율 {fmt(r)} / F1 {fmt(f)}")
        cm = (lab.assign(w=lab["가중치"] * lab["같은 라벨·성분 제품 수"])
              .pivot_table(index="sys", columns="gt", values="w", aggfunc="sum", fill_value=0).round(1))
        out.append("\n혼동행렬 (행 = 시스템, 열 = 정답, 값 = 추정 제품 수)\n")
        out.append("| 시스템 \\ 정답 | " + " | ".join(cm.columns) + " |")
        out.append("|---|" + "---|" * len(cm.columns))
        for idx, row in cm.iterrows():
            out.append(f"| {idx} | " + " | ".join(str(v) for v in row) + " |")
        out.append("")
    return out


def eval_blind(B: pd.DataFrame, Bb: pd.DataFrame) -> list[str]:
    out = ["## C. blind 비교 (검수자가 시스템 답에 끌려갔는지)\n"]
    m = Bb.merge(B, on=["질의", "품목일련번호"], suffixes=("_blind", ""))
    for col in ["검수_외용제라벨_판정", "검수_복용약라벨_판정"]:
        x = m[[f"{col}_blind", col]].apply(lambda s: s.map(norm_level))
        x = x.dropna()
        if x.empty:
            out.append(f"- {col}: 비교할 행 없음")
            continue
        agree = (x[f"{col}_blind"] == x[col]).mean()
        out.append(f"- {col}: 같은 행을 blind/일반 시트에서 같게 판정한 비율 **{agree:.1%}** ({len(x)}행)")
    out.append("")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--review", default=str(ROOT / "data" / "review"))
    ap.add_argument("-o", "--out")
    a = ap.parse_args()
    d = Path(a.review)
    rd = lambda f: pd.read_csv(d / f, dtype=str).fillna("") if (d / f).exists() else pd.DataFrame()
    A, B, Bb = rd("A_symptom.csv"), rd("B_verdict.csv"), rd("B_verdict_blind.csv")
    for df, cols in [(A, ["가중치", "같은 문구 제품 수"]), (B, ["가중치", "같은 라벨·성분 제품 수"])]:
        for c in cols:
            if c in df:
                df[c] = pd.to_numeric(df[c])
    lines = ["# 정답 평가 결과\n"]
    lines += eval_symptom(A) if not A.empty else ["A 시트 없음\n"]
    lines += eval_verdict(B) if not B.empty else ["B 시트 없음\n"]
    lines += eval_blind(B, Bb) if not (B.empty or Bb.empty) else []
    text = "\n".join(lines)
    out = Path(a.out) if a.out else d / "eval_report.md"
    out.write_text(text)
    print(text)
    print(f"\nsaved → {out}")


if __name__ == "__main__":
    main()
