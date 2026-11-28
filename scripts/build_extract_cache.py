"""sem_extract 결과를 미리 계산해 캐시에 저장 (질의와 무관한 materialized view).

대상: 외용제 후보 전체 + Q1~Q3 복용약 라벨.

usage:
    python3 scripts/build_extract_cache.py --pilot 8      # 먼저 8행만: 품질·비용 확인 + 전체 비용 추정
    python3 scripts/build_extract_cache.py                # 전체
    python3 scripts/build_extract_cache.py --llm ollama:gemma4:e4b --workers 1   # 로컬로 (비교용)
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pillql import operators as op  # noqa: E402
from pillql.labels import resolve_level  # noqa: E402
from pillql.llm import get_llm  # noqa: E402
from pillql.pipeline import TOPICAL_PATTERN, find_product, load_drugs  # noqa: E402
from pillql.queries import QUERIES  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", default="claude:claude-opus-5-5")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--pilot", type=int, help="앞의 N행만 (복용약 3개 + 외용제 일부)")
    a = ap.parse_args()

    drugs = load_drugs()
    taking = [find_product(drugs, q.taking_product) for q in QUERIES.values()]
    topical = op.keyword_filter(drugs, "usage", TOPICAL_PATTERN).sample(frac=1, random_state=0)
    import pandas as pd
    rows = pd.concat(taking + [topical]).drop_duplicates("item_seq")
    total = len(rows)
    if a.pilot:
        rows = rows.head(a.pilot)
    print(f"대상 {len(rows)}행 (전체 {total}행: 복용약 {len(taking)} + 외용제 후보 {len(topical)})")

    llm = get_llm(a.llm)
    t0 = time.perf_counter()
    out = op.sem_extract(rows, llm, workers=a.workers, progress=True)
    wall = time.perf_counter() - t0
    s = llm.stats.summary()

    print("\n== 비용 ==")
    print(json.dumps(s, ensure_ascii=False, indent=1))
    print(f"벽시계 {wall:.0f}초")
    if s["calls"]:
        per = s["usd"] / s["calls"]
        remaining = total - len(rows) if a.pilot else 0
        print(f"행당 ${per:.4f} → 전체 {total}행 추정 ${per * total:.2f}"
              + (f" (남은 {remaining}행 ${per * remaining:.2f})" if a.pilot else ""))

    print("\n== 추출 결과 (복용약) ==")
    for _, r in out.head(len(taking)).iterrows():
        print(f"\n[{r['name']}]")
        for it in r["warnings_raw"] or []:
            level, conflict = resolve_level(it["mentions"])
            print(f"  - {it['substance']}: {level}{'  ← 충돌' if conflict else ''}")
            for m in it["mentions"]:
                print(f"      {m['column']} = {m['level']}  「{m['evidence']}」")
    failed = out["warnings_raw"].isna().sum()
    print(f"\n실패 {failed}행" + (" (다시 실행하면 실패한 행만 재시도)" if failed else ""))


if __name__ == "__main__":
    main()
