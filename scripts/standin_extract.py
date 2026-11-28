"""[임시] Claude API 대신 'Claude Code 세션'에서 같은 프롬프트로 sem_extract 결과를 만들어 캐시에 넣는 도구.

최종 테스트 때는 실제 API(`--extract-llm claude:claude-opus-5-5`)로 다시 돌려야 함. 이 결과에는 토큰·비용 기록이 없음.

export: 추출이 필요한 행(질의별 ③ 통과 제품 + 복용약)을 JSONL 로 내보냄. 각 행에 API 에 보낼 것과 똑같은 user 프롬프트 포함
import: 세션에서 만든 결과 JSONL 을 검사(형식, 열 이름, 수준 값, 근거 문장이 원문에 실제로 있는지)한 뒤 캐시에 넣음

usage:
  python3 scripts/standin_extract.py export --runs data/runs/baseline_filter --chunks 5
  python3 scripts/standin_extract.py import data/standin/out_*.jsonl
"""
import argparse
import glob
import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pillql import operators as op  # noqa: E402
from pillql.pipeline import DEFAULT_EXTRACT_LLM, find_product, load_drugs  # noqa: E402
from pillql.queries import QUERIES  # noqa: E402

OUT_DIR = ROOT / "data" / "standin"
CACHE_NAME = f"sem_extract_{op._safe(DEFAULT_EXTRACT_LLM)}"
AGENT_PROMPT = """You are standing in for an API call to claude-opus-5-5 inside a data pipeline. For each drug label the
pipeline would send one request with the SYSTEM prompt below and a USER prompt (the label text), and expect JSON
that matches SCHEMA. The API key is not available yet, so you produce those outputs directly, under the same
conditions.

Input file:  {todo}
  one JSON object per line: {{"item_seq": "...", "prompt": "<the exact USER prompt>"}}
Output file: {out}
  one JSON object per line: {{"item_seq": "<same as input>", "items": [...]}}
  (the object without item_seq must validate against SCHEMA)

Rules
1. Treat every line as an independent request: apply the SYSTEM prompt to that line's USER prompt only. Do not carry
   anything over between lines and do not use knowledge beyond the label text.
2. Follow the SYSTEM prompt exactly (it is written in Korean).
3. "column" must be exactly the bracketed section name where the evidence appears:
   "사용 전 반드시 알아야 할 내용", "사용상 주의사항", or "주의해야 할 약 또는 음식".
4. "level" must be "금지" or "상의".
5. "evidence" must be copied verbatim from the label (one contiguous substring), at most 40 characters.
6. If a label has no qualifying warning about using another drug together, output "items": [].
7. Write one output line for every input line, in the same order, and nothing else. Create the file with the Write tool.
8. When finished, reply with only three numbers: lines processed, lines with at least one item, total items.

SYSTEM prompt (verbatim):
<<<
{system}
>>>

SCHEMA:
{schema}
"""


def key(r):
    return op.extract_key(r)          # 주의사항 문구 기준 (같은 문구의 제품끼리 결과 공유)


def squash(s: str) -> str:
    return re.sub(r"[\s…\.·ㆍ,]", "", str(s))


def export(a):
    drugs = load_drugs().set_index("item_seq", drop=False)
    seqs = []
    for q in sorted(glob.glob(str(Path(a.runs) / "*" / "stage3_filtered.csv"))):
        seqs += pd.read_csv(q, dtype=str)["item_seq"].tolist()
    seqs += [find_product(drugs.reset_index(drop=True), c.taking_product).iloc[0]["item_seq"] for c in QUERIES.values()]
    cache = op.JsonCache(CACHE_NAME)
    uniq = {}                                     # 문구가 같은 제품은 대표 1개만 내보냄
    for s in dict.fromkeys(seqs):
        k = key(drugs.loc[s])
        if k not in cache.data:
            uniq.setdefault(k, drugs.loc[s])
    todo = list(uniq.values())
    print(f"추출이 필요한 제품 {len(dict.fromkeys(seqs))}개 → 서로 다른 주의사항 문구 {len(todo)}개 (캐시에 없는 것)")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "SYSTEM_PROMPT.txt").write_text(op.EXTRACT_SYS)
    (OUT_DIR / "SCHEMA.json").write_text(json.dumps(op.EXTRACT_SCHEMA, ensure_ascii=False, indent=1))
    n = max(1, a.chunks)
    size = -(-len(todo) // n)
    for i in range(n):
        part = todo[i * size:(i + 1) * size]
        if not part:
            continue
        with open(OUT_DIR / f"todo_{a.tag}{i + 1}.jsonl", "w") as f:
            for r in part:
                f.write(json.dumps({"item_seq": r["item_seq"], "prompt": op.extract_prompt(r)}, ensure_ascii=False) + "\n")
        (OUT_DIR / f"agent_prompt_{a.tag}{i + 1}.txt").write_text(AGENT_PROMPT.format(
            todo=OUT_DIR / f"todo_{a.tag}{i + 1}.jsonl", out=OUT_DIR / f"out_{a.tag}{i + 1}.jsonl", system=op.EXTRACT_SYS,
            schema=json.dumps(op.EXTRACT_SCHEMA, ensure_ascii=False)))
    print(f"→ {OUT_DIR}/todo_{a.tag}1..{n}.jsonl, agent_prompt_{a.tag}1..{n}.txt (조각당 약 {size}개)")


def do_import(a):
    drugs = load_drugs().set_index("item_seq", drop=False)
    cols, levels = set(op.EXTRACT_COLS.values()), {"금지", "상의"}
    cache = op.JsonCache(CACHE_NAME)
    st = dict(rows=0, items=0, dropped=0, ev_ok=0, ev_bad=0, bad_rows=0)
    bad_examples = []
    for path in a.files:
        for line in open(path):
            line = line.strip()
            if not line:
                continue
            try:
                o = json.loads(line)
                r = drugs.loc[str(o["item_seq"])]
            except (json.JSONDecodeError, KeyError):
                st["bad_rows"] += 1
                continue
            label = squash(op.extract_prompt(r))
            items = []
            for it in o.get("items", []):
                ms = [m for m in it.get("mentions", [])
                      if m.get("column") in cols and m.get("level") in levels and isinstance(m.get("evidence"), str)]
                if not it.get("substance") or not ms:
                    st["dropped"] += 1
                    continue
                for m in ms:
                    ok = squash(m["evidence"]) in label
                    st["ev_ok" if ok else "ev_bad"] += 1
                    if not ok and len(bad_examples) < 5:
                        bad_examples.append(f"{r['name'][:16]}: 「{m['evidence']}」")
                items.append({"substance": it["substance"], "mentions": ms})
            cache.set(key(r), items)
            st["rows"] += 1
            st["items"] += len(items)
    cache.save()
    print(f"가져온 행 {st['rows']} (잘못된 줄 {st['bad_rows']}), 추출 항목 {st['items']}개 (형식 오류로 버린 항목 {st['dropped']})")
    tot = st["ev_ok"] + st["ev_bad"]
    if tot:
        print(f"근거 문장 검사: 원문에 있음 {st['ev_ok']}/{tot} ({st['ev_ok'] / tot:.1%})")
    for b in bad_examples:
        print("  원문에서 못 찾은 근거 예:", b)
    print(f"캐시: data/cache/{CACHE_NAME}.json (총 {len(cache.data)}행)")


def import_classify(a):
    """세션에서 만든 '성분 → 계열' 분류(JSON: {성분: 계열})를 sem_classify 캐시에 넣음."""
    from pillql.pipeline import CATEGORIES, CLASSIFY_INSTRUCTION, DEFAULT_CLASSIFY_LLM
    m = json.loads(Path(a.file).read_text())
    bad = {k: v for k, v in m.items() if v not in CATEGORIES}
    cache = op.JsonCache(f"sem_classify_{op._safe(DEFAULT_CLASSIFY_LLM)}")
    for k, v in m.items():
        if v in CATEGORIES:
            cache.set(op._key(op.CLASSIFY_VERSION, CLASSIFY_INSTRUCTION, "|".join(CATEGORIES), k), v)
    cache.save()
    print(f"성분 {len(m) - len(bad)}개 분류를 캐시에 넣음 (범주 밖 {len(bad)}개: {list(bad)[:5]})")


def import_route(a):
    """세션에서 만든 '경고 문구 → 해당 가능 계열' 판단(JSON: {경고: [계열...]})을 sem_route 캐시에 넣음."""
    from pillql.pipeline import CATEGORIES, DEFAULT_CLASSIFY_LLM, ROUTE_INSTRUCTION
    m = json.loads(Path(a.file).read_text())
    cache = op.JsonCache(f"sem_route_{op._safe(DEFAULT_CLASSIFY_LLM)}")
    bad = 0
    for k, v in m.items():
        v = [c for c in CATEGORIES if c in v]
        bad += 0 if v == [c for c in CATEGORIES if c in m[k]] else 1
        cache.set(op._key(op.ROUTE_VERSION, ROUTE_INSTRUCTION, "|".join(CATEGORIES), k), v)
    cache.save()
    print(f"경고 문구 {len(m)}개의 해당 계열을 캐시에 넣음")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--runs", required=True)
    e.add_argument("--chunks", type=int, default=5)
    e.add_argument("--tag", default="", help="파일 이름 앞에 붙일 구분자 (여러 번 내보낼 때)")
    i = sub.add_parser("import")
    i.add_argument("files", nargs="+")
    c = sub.add_parser("import-classify")
    c.add_argument("file")
    rt = sub.add_parser("import-route")
    rt.add_argument("file")
    a = ap.parse_args()
    {"export": export, "import": do_import, "import-classify": import_classify, "import-route": import_route}[a.cmd](a)


if __name__ == "__main__":
    main()
