"""② 임베딩 사전필터의 남길 비율(keep_ratio) 정하기.

임시 정답: 사전필터 없이 외용제 후보 전체를 e4b 로 증상 판단한 결과
           (python3 scripts/run_query.py --no-prefilter --stop-after filter --name baseline_filter)
비교: 남길 비율마다 (a) 임시 정답의 통과 제품을 몇 % 남기는지(재현율), (b) LLM 증상 판단 호출이 몇 번으로 줄어드는지.
주의: 임시 정답은 e4b 판단이라 진짜 정답이 아님. 최종 재현율은 팀원 검수 정답으로 다시 측정할 것.

usage: python3 scripts/calibrate_prefilter.py [--baseline data/runs/baseline_filter]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pillql import operators as op  # noqa: E402
from pillql.embed import OllamaEmbedder  # noqa: E402
from pillql.llm import get_llm  # noqa: E402
from pillql.pipeline import DEFAULT_LLM, TOPICAL_PATTERN, label_style_query, load_drugs  # noqa: E402
from pillql.queries import QUERIES  # noqa: E402

RATIOS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default=str(ROOT / "data" / "runs" / "baseline_filter"))
    a = ap.parse_args()
    cand = op.keyword_filter(load_drugs(), "usage", TOPICAL_PATTERN)
    texts = cand["efficacy"].map(op._norm)
    uniq = sorted(set(texts))
    emb, llm = OllamaEmbedder(), get_llm(DEFAULT_LLM)
    E = emb.embed(uniq)
    print(f"외용제 후보 {len(cand)}행, 서로 다른 효능 문구 {len(uniq)}개")
    summary = []
    for qid, cfg in QUERIES.items():
        f = Path(a.baseline) / qid / "stage3_filtered.csv"
        if not f.exists():
            print(f"\n[{qid}] 임시 정답 없음 ({f})")
            continue
        pos = set(pd.read_csv(f, dtype=str)["item_seq"])
        hyde = label_style_query(cfg.symptom, llm)
        variants = {"원래 증상만": [cfg.symptom], "라벨 형식만": [hyde], "둘 다(z점수 최대)": [cfg.symptom, hyde]}
        print(f"\n[{qid}] {cfg.symptom}\n  라벨 형식 문장: {hyde}\n  임시 정답: 통과 {len(pos)}개 제품 / {len(cand)}개")
        print(f"  {'질의 문장':<14}" + "".join(f"{f'상위{int(r * 100)}%':>12}" for r in RATIOS))
        for name, qs in variants.items():
            S = E @ emb.embed(qs).T
            S = (S - S.mean(axis=0)) / (S.std(axis=0) + 1e-9)          # embed_filter 와 같은 방식
            sim_u = dict(zip(uniq, S.max(axis=1)))
            order = sorted(uniq, key=lambda t: -sim_u[t])
            cells = []
            for r in RATIOS:
                kept = set(order[:int(np.ceil(r * len(uniq)))])
                keep_rows = cand[texts.isin(kept)]
                rec = len(pos & set(keep_rows["item_seq"])) / max(1, len(pos))
                cells.append(f"{rec * 100:5.1f}%/{len(kept):>4}")
                if name.startswith("둘 다"):
                    summary.append({"질의": qid, "남길 비율": r, "LLM 판단할 문구 수": len(kept), "재현율": round(rec, 3)})
            print(f"  {name:<14}" + "".join(f"{c:>12}" for c in cells))
        print("  (각 칸 = 통과 제품 재현율 / LLM 이 판단할 서로 다른 효능 문구 수)")
    if summary:
        out = ROOT / "data" / "runs" / "prefilter_calibration.csv"
        pd.DataFrame(summary).to_csv(out, index=False, encoding="utf-8-sig")
        print(f"\nsaved → {out}")


if __name__ == "__main__":
    main()
