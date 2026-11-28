"""로컬 모델 '느낌 보기': 외용제 후보 N행에 sem_filter / sem_extract 프롬프트를 돌려 속도·출력 확인.

usage:
    python3 scripts/smoke_test.py --llm ollama:gemma4:e4b -n 20
    python3 scripts/smoke_test.py --llm claude:claude-opus-5-5 -n 20
"""
import argparse
import csv
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pillql.llm import get_llm  # noqa: E402

SYMPTOM = "피부가 붉어지고 가려운 증상(아토피 피부염과 비슷한 발적·가려움)"
TAKING = "아세트아미노펜(타이레놀)"

FILTER_SYS = "너는 의약품 허가 라벨을 읽고 판정하는 도우미다. 라벨에 적힌 내용만 근거로 판단하라."
FILTER_SCHEMA = {"type": "object",
                 "properties": {"applies": {"type": "boolean"}, "reason": {"type": "string"}},
                 "required": ["applies", "reason"]}

EXTRACT_SYS = ("너는 의약품 라벨에서 '함께 쓰면 안 되거나 주의해야 하는 약물/성분/계열'을 추출한다. "
               "라벨에 명시된 것만 추출하고, 수준은 '금지'(함께 사용하지 마십시오 등) 또는 "
               "'상의'(의사·약사와 상의 등)로 구분하라. 음식·술은 제외.")
EXTRACT_SCHEMA = {"type": "object",
                  "properties": {"items": {"type": "array", "items": {
                      "type": "object",
                      "properties": {"substance": {"type": "string"},
                                     "level": {"type": "string", "enum": ["금지", "상의"]}},
                      "required": ["substance", "level"]}}},
                  "required": ["items"]}

TOPICAL = re.compile(r"바르|도포|붙이")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", default="ollama:gemma4:e4b")
    ap.add_argument("-n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rows = list(csv.DictReader(open(Path(__file__).resolve().parents[1] / "data/drugs.csv", encoding="utf-8")))
    cand = [r for r in rows if TOPICAL.search(r["usage"])]
    print(f"전체 {len(rows)}행 → 외용제 키워드 후보 {len(cand)}행")
    random.Random(args.seed).shuffle(cand)
    sample = cand[: args.n]

    llm = get_llm(args.llm)
    out = []
    for i, r in enumerate(sample, 1):
        f = llm.complete_json(
            FILTER_SYS,
            f"사용자 증상: {SYMPTOM}\n\n[제품명] {r['name']}\n[효능] {r['efficacy']}\n\n"
            "이 약의 효능이 사용자 증상에 적용되는가?",
            FILTER_SCHEMA, tag="sem_filter") or {}
        e = llm.complete_json(
            EXTRACT_SYS,
            f"[제품명] {r['name']}\n[반드시 알아야 할 내용] {r['must_know']}\n"
            f"[사용상 주의사항] {r['precautions']}\n[주의해야 할 약/음식] {r['interactions']}",
            EXTRACT_SCHEMA, tag="sem_extract") or {}
        out.append({"item_seq": r["item_seq"], "name": r["name"], "filter": f, "extract": e})
        print(f"[{i:>2}] {r['name'][:28]:<28} applies={f.get('applies')}  "
              f"extract={[(x['substance'], x['level']) for x in e.get('items', [])][:4]}")

    print("\n== cost ==")
    print(json.dumps(llm.stats.summary(), ensure_ascii=False, indent=2))
    per_row = llm.stats.seconds / max(len(sample), 1)
    print(f"행당(2호출) {per_row:.1f}s → 후보 {len(cand)}행 전체 추정 {per_row * len(cand) / 60:.0f}분, "
          f"전체 {len(rows)}행 추정 {per_row * len(rows) / 60:.0f}분")

    dst = Path(__file__).resolve().parents[1] / f"data/smoke_{args.llm.replace(':', '_')}.json"
    dst.write_text(json.dumps({"results": out, "stats": llm.stats.summary()}, ensure_ascii=False, indent=2))
    print(f"saved → {dst}")


if __name__ == "__main__":
    main()
