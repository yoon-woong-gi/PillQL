"""정답 검수 시트 만들기 (D2: 1차 라벨 → 팀원 검수). 결과는 data/review/ 에 CSV(엑셀로 열림)로 저장.

시트 3종
  A_symptom.csv        ③ 증상 판단 평가. 질의마다 '통과'한 효능 문구와 '탈락'한 효능 문구를 섞어서 표본 추출
                       (탈락 쪽은 유사도가 높아 헷갈리기 쉬운 것 위주 = 놓친 제품, 즉 재현율 측정용)
  B_verdict.csv        ④~⑦ 판정 평가. 질의마다 증상을 통과한 제품을 판정별로 나눠 표본 추출. 시스템 판정이 보임
  B_verdict_blind.csv  B 중 일부를 시스템 판정을 가리고 따로 만든 것 (검수자가 시스템 답에 끌려가는지 확인용)
  + GUIDE.md           검수 규칙 (D3·D11·D12 등 현재 판정 정책)

같은 효능 문구 / 같은 (주의사항 문구, 성분) 조합은 하나로 묶어서 보여주고, 해당 제품 수를 함께 적음.

usage: python3 scripts/make_review_sheet.py --run data/runs/final [--n-symptom 20] [--n-verdict 25] [--n-blind 8]
"""
import argparse
import json
import random
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pillql import operators as op  # noqa: E402
from pillql.pipeline import TOPICAL_PATTERN, load_drugs  # noqa: E402
from pillql.queries import QUERIES  # noqa: E402

OUT = ROOT / "data" / "review"
GUIDE = """# 정답 검수 가이드 (팀 내부용)

## 공통
- 판단 근거는 **식약처 라벨 문구(시트에 있는 원문)**만 사용. 개인 지식으로 라벨에 없는 내용을 추가하지 않음
- 확신이 없으면 '모름'으로 두고 메모에 이유를 적기 (억지로 고르지 않기)
- `검수_` 로 시작하는 열만 채우면 됨

## A_symptom.csv (증상 판단)
- `검수_증상적합`: 이 효능 문구의 약을 해당 질의의 증상에 **쓸 수 있으면 예**, 아니면 아니오
- 효능 문구 하나가 여러 제품을 대표함 (`같은 문구 제품 수`)

## B_verdict.csv / B_verdict_blind.csv (판정)
판정 칸이 **라벨별로 두 개**입니다. D11(바르는 약도 먹는 약 라벨의 계열 경고에 해당하나?)이 아직 정해지지 않아서,
두 라벨을 따로 판정해두면 나중에 어느 정책으로 정하든 같은 검수 결과로 정답을 계산할 수 있습니다.
- `검수_외용제라벨_판정`: **외용제 라벨**에 이 복용약(성분·계열)과 함께 쓰는 것에 대한 경고가 있나?
  (경고가 '바르는 약'으로 한정된 경우, 예: "다른 국소 진통소염약물"은 먹는 약에 해당하지 않음)
- `검수_복용약라벨_판정`: **복용약 라벨**의 병용 경고에 이 외용제의 성분이 해당하나? (경로가 달라도 같은 성분·계열이면 해당하는 것으로 판단)
- 각각 **금지** / **상의** / **언급없음** 중 하나. 여러 경고가 걸리면 가장 강한 것 (금지 > 상의)
  - 금지: "함께 사용(복용)하지 마십시오", "~를 사용 중인 환자는 이 약을 사용하지 마십시오"
  - 상의: "의사 또는 약사와 상의하십시오"
- `_근거`: 어떤 경고 문구 때문인지 짧게 (예: "다른 비스테로이드성 소염진통제 금지")
- blind 시트는 시스템 판정이 가려져 있음. **먼저 blind 시트를 하고 나서** B_verdict 를 할 것

## 표본층·가중치 열 (채우지 않음)
시트는 층별로 뽑은 표본입니다 (예: 증상 판단은 '통과'와 '헷갈리기 쉬운 탈락'을 따로 뽑음). `가중치` = 층 크기 ÷ 층 표본 수.
정확도는 `scripts/evaluate.py`가 이 가중치를 반영해 계산하므로, **표본을 단순 합산한 수치를 전체 재현율로 쓰면 안 됩니다.**

## 현재 시스템의 판정 정책 (정답도 같은 기준으로 라벨링. 동의하지 않으면 메모에 적기)
- **D3** 같은 라벨 안에서 같은 약물의 수준이 엇갈리면(예: 한 열은 금지, 다른 열은 상의) **강한 쪽(금지)**
- **D11** 경고가 투여 경로를 한정하지 않으면, 먹는 약·바르는 약처럼 경로가 달라도 같은 성분·같은 계열이면 **해당한다**
  (예: 부루펜 라벨의 "다른 비스테로이드성 소염진통제"에 **바르는 소염진통제도 해당**). 경고가 '전신 작용' 등으로 경로를 한정하면 그에 따름
- 경고가 **특정 성분**(예: "나프록센")을 가리키면 같은 성분만, **계열**(예: "비스테로이드성 소염진통제")을 가리키면 그 계열에 속하면 해당
- **D12** 살리실산메틸·살리실산글리콜 등 살리실산 계열 성분은 **비스테로이드 소염진통제 계열**로 봄
- 제외: 과민증·알레르기 경고, 사람·질환 대상 경고, 음식·술, 이 약 자체의 용량 경고, "함께 사용하라"는 권고
"""


def symptom_sheet(run_dir: Path, n: int, rng: random.Random) -> pd.DataFrame:
    cand = op.keyword_filter(load_drugs(), "usage", TOPICAL_PATTERN)
    cand = cand.assign(text=cand["efficacy"].map(op._norm))
    groups = cand.groupby("text").agg(제품수=("item_seq", "size"), 대표제품=("name", "first")).reset_index()
    rows = []
    for qid, cfg in QUERIES.items():
        f3, f2 = run_dir / qid / "stage3_filtered.csv", run_dir / qid / "stage2_prefilter.csv"
        if not f3.exists():
            continue
        passed = set(pd.read_csv(f3, dtype=str)["efficacy"].map(op._norm))
        sim = {}
        if f2.exists():
            p2 = pd.read_csv(f2, dtype=str).merge(cand[["item_seq", "text"]], on="item_seq")
            sim = p2.groupby("text")["sim"].first().astype(float).to_dict()
        pos = [t for t in groups["text"] if t in passed]
        neg = sorted([t for t in groups["text"] if t not in passed], key=lambda t: -sim.get(t, 0))
        strata = [("통과", pos, n),                                   # 층 이름, 층 전체, 뽑을 수
                  ("탈락-유사도상위", neg[: n * 2], n * 3 // 4),        # 유사도가 높아 헷갈리기 쉬운 탈락 문구
                  ("탈락-나머지", neg[n * 2:], n // 4)]
        for name, pool, k in strata:
            k = min(k, len(pool))
            for t in rng.sample(pool, k):
                g = groups[groups["text"] == t].iloc[0]
                rows.append({"질의": qid, "증상": cfg.symptom, "효능 문구": t, "대표 제품": g["대표제품"],
                             "같은 문구 제품 수": int(g["제품수"]), "시스템_증상판단": "통과" if t in passed else "탈락",
                             "표본층": name, "층 크기": len(pool), "층 표본 수": k, "가중치": round(len(pool) / k, 4),
                             "검수_증상적합": "", "검수_메모": ""})
    df = pd.DataFrame(rows)
    return df.sample(frac=1, random_state=rng.randint(0, 10**6)).sort_values("질의", kind="stable")


def verdict_sheet(run_dir: Path, n: int, rng: random.Random, strict_dir: Path | None = None) -> pd.DataFrame:
    drugs = load_drugs().set_index("item_seq", drop=False)
    rows = []
    for qid, cfg in QUERIES.items():
        f = run_dir / qid / "result.csv"
        if not f.exists():
            continue
        res = pd.read_csv(f, dtype=str).fillna("")
        run = json.loads((run_dir / qid / "run.json").read_text())
        taking = drugs[drugs["name"] == run["taking"]["name"]].iloc[0]
        res["label_key"] = [op.extract_prompt(drugs.loc[s]) + "||" + drugs.loc[s]["ingredient"] for s in res["품목일련번호"]]
        uniq = res.drop_duplicates("label_key")
        strict = {}
        if strict_dir and (strict_dir / qid / "result.csv").exists():
            sr = pd.read_csv(strict_dir / qid / "result.csv", dtype=str).fillna("")
            strict = dict(zip(sr["품목일련번호"], sr["판정"]))
        # 표본층 = (inclusive 판정, strict 판정) 조합 → D11을 어느 쪽으로 정해도 각 판정이 표본에 들어가게
        uniq = uniq.assign(층=[f"inclusive={v} / strict={strict.get(k, '-')}" if strict else f"판정={v}"
                              for v, k in zip(uniq["판정"], uniq["품목일련번호"])])
        per = {v: g for v, g in uniq.groupby("층")}
        quota = {v: max(3, round(n * len(g) / len(uniq))) for v, g in per.items()}      # 층별 비례 + 최소 3개
        for v, g in per.items():
            k = min(quota[v], len(g))
            for _, r in g.sample(k, random_state=rng.randint(0, 10**6)).iterrows():
                d = drugs.loc[r["품목일련번호"]]
                rows.append({
                    "질의": qid, "품목일련번호": r["품목일련번호"], "복용약": taking["name"],
                    "복용약 주성분": taking["ingredient"], "복용약 라벨(주의사항)": op.extract_prompt(taking),
                    "외용제": r["제품명"], "외용제 주성분": r["주성분"], "외용제 라벨(주의사항)": op.extract_prompt(d),
                    "같은 라벨·성분 제품 수": int((res["label_key"] == r["label_key"]).sum()),
                    "표본층": v, "층 크기": len(g), "층 표본 수": k, "가중치": round(len(g) / k, 4),
                    "시스템_판정(D11 inclusive)": r["판정"], "시스템_판정(D11 strict)": strict.get(r["품목일련번호"], ""),
                    "시스템_근거": r["판정 근거(매칭된 경고)"],
                    "검수_외용제라벨_판정": "", "검수_외용제라벨_근거": "",
                    "검수_복용약라벨_판정": "", "검수_복용약라벨_근거": "", "검수_메모": ""})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(ROOT / "data" / "runs" / "final"))
    ap.add_argument("--n-symptom", type=int, default=20, help="질의마다 '통과' 문구 수 (탈락 문구도 비슷한 수)")
    ap.add_argument("--n-verdict", type=int, default=25, help="질의마다 판정 표본 수 (대략)")
    ap.add_argument("--n-blind", type=int, default=8, help="질의마다 blind 표본 수")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--strict-run", help="D11=strict 로 돌린 결과 폴더 (시스템 판정 열 추가용)")
    ap.add_argument("--out", default=str(OUT), help="시트를 저장할 폴더")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    A = symptom_sheet(Path(a.run), a.n_symptom, rng)
    B = verdict_sheet(Path(a.run), a.n_verdict, rng, Path(a.strict_run) if a.strict_run else None)
    blind_idx = [i for q, g in B.groupby("질의") for i in g.sample(min(a.n_blind, len(g)), random_state=a.seed).index]
    Bb = B.loc[blind_idx].drop(columns=[c for c in B.columns if c.startswith("시스템_")])
    A.to_csv(out_dir / "A_symptom.csv", index=False, encoding="utf-8-sig")
    B.to_csv(out_dir / "B_verdict.csv", index=False, encoding="utf-8-sig")
    Bb.to_csv(out_dir / "B_verdict_blind.csv", index=False, encoding="utf-8-sig")
    (out_dir / "GUIDE.md").write_text(GUIDE)
    print(f"A_symptom.csv {len(A)}행: " + str(A.groupby(['질의', '시스템_증상판단']).size().to_dict()))
    print(f"B_verdict.csv {len(B)}행: " + str(B.groupby(['질의', '시스템_판정(D11 inclusive)']).size().to_dict()))
    print(f"B_verdict_blind.csv {len(Bb)}행 → {out_dir}")


if __name__ == "__main__":
    main()
