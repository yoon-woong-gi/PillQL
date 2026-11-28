"""LLM-as-a-judge 정답 만들기 (기준: data/review/JUDGE_CRITERIA.md).

판정자는 라벨 원문만 본다 (시스템의 추출·매칭 결과는 주지 않음). 표본이 아니라 전체를 판정.

export-symptom : 외용제 후보 1,089개의 서로 다른 효능 문구 전부 → 질의 Q1~Q4 각각 증상 적합 예/아니오
export-verdict : 판정할 외용제(서로 다른 '주의사항 문구 + 주성분' 조합) → 복용약 3개 각각 라벨별 금지/상의/언급없음
                 대상 = 시스템 결과(--runs)에 있는 제품 + 판정자가 증상에 맞다고 본 제품 (이미 판정한 것은 제외)
import         : 판정 결과 JSONL 검사 후 data/judge/symptom_labels.json, verdict_labels.json 에 합침

usage:
  python3 scripts/judge.py export-symptom --chunks 2
  python3 scripts/judge.py export-verdict --chunks 4 [--runs data/runs/final]
  python3 scripts/judge.py import data/judge/out_*.jsonl
"""
import argparse
import glob
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pillql import operators as op  # noqa: E402
from pillql.pipeline import TOPICAL_PATTERN, find_product, load_drugs  # noqa: E402
from pillql.queries import ALL_QUERIES, QUERIES  # noqa: E402

JD = ROOT / "data" / "judge"
CRITERIA = ROOT / "data" / "review" / "JUDGE_CRITERIA.md"
# 복용약 → 기호 (Q2·Q4 는 같은 복용약)
TAKING = {}
for q in ALL_QUERIES.values():
    TAKING.setdefault(q.taking_product, chr(ord("A") + len(TAKING)))
Q_TAKING = {qid: TAKING[q.taking_product] for qid, q in ALL_QUERIES.items()}
LEVELS = {"금지", "상의", "언급없음"}


def sid(text: str) -> str:
    return "s" + hashlib.sha1(text.encode()).hexdigest()[:10]


def vid(label: str, ing: str) -> str:
    return "v" + hashlib.sha1(f"{label}\x00{ing}".encode()).hexdigest()[:10]


def topical(drugs):
    return op.keyword_filter(drugs, "usage", TOPICAL_PATTERN)


def symptom_key(r) -> str:
    return op._norm(r["efficacy"])


def verdict_key(r) -> str:
    return vid(op.extract_prompt(r), op._norm(r["ingredient"]))


def load_json(name):
    p = JD / name
    return json.loads(p.read_text()) if p.exists() else {}


def write_chunks(items, prefix, chunks, prompt_fn):
    JD.mkdir(parents=True, exist_ok=True)
    n = max(1, -(-len(items) // chunks))
    files = []
    for i in range(0, len(items), n):
        k = i // n + 1
        todo, out = JD / f"todo_{prefix}{k}.jsonl", JD / f"out_{prefix}{k}.jsonl"
        todo.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in items[i:i + n]))
        (JD / f"prompt_{prefix}{k}.txt").write_text(prompt_fn(todo, out))
        files.append(todo)
    print(f"{len(items)}개 → {len(files)}개 파일: " + ", ".join(f.name for f in files))


COMMON = """You are the evaluation judge (LLM-as-a-judge) for a drug-label retrieval system. You produce GROUND-TRUTH labels.
Read the criteria document first and follow it exactly (it is in Korean):
  {criteria}
Judge from the label text given in each input line. You may use general pharmacology knowledge only to decide
which class an ingredient belongs to (e.g. 케토프로펜 is a 비스테로이드성 소염진통제). Never assume warnings that are not written.
Treat every input line independently. Write one output line per input line, same order, using the Write tool.
When finished, reply with only: lines processed, and counts per label value.
Input:  {todo}
Output: {out}
"""


def symptom_prompt(todo, out, qids=None):
    qids = qids or list(QUERIES)
    qs = "\n".join(f"  {qid}: {ALL_QUERIES[qid].symptom}" for qid in qids)
    keys = ", ".join(f'"{q}": "예|아니오"' for q in qids)
    return COMMON.format(criteria=CRITERIA, todo=todo, out=out) + f"""
Task: section 1 (증상 적합) of the criteria. Each input line is {{"id", "efficacy"}} — one distinct efficacy text of a
topical product. For EACH of the following queries decide "예" or "아니오":
{qs}
Output line: {{"id": "<same>", {keys}, "note": "<short Korean reason only for borderline cases, else empty>"}}
"""


def verdict_prompt(drugs):
    def f(todo, out):
        blocks = []
        for prod, sym in TAKING.items():
            t = find_product(drugs, prod).iloc[0]
            blocks.append(f"=== 복용약 {sym}: {t['name']} (성분: {t['ingredient']})\n{op.extract_prompt(t)}")
        return COMMON.format(criteria=CRITERIA, todo=todo, out=out) + f"""
Task: section 2 (병용 경고) of the criteria. There are {len(TAKING)} oral drugs the user may be taking (full warning text below).
Each input line is {{"id", "ingredients", "label"}} — one topical product: its active ingredients and its warning sections.
For EACH oral drug ({", ".join(TAKING.values())}) give two levels, each one of "금지", "상의", "언급없음":
  t = does the TOPICAL label warn about using it together with this oral drug (its ingredient or that ingredient's class)?
  o = does the ORAL drug's label warn about using it together with this topical's ingredients (or their class)?
  Remember: route-limited wording follows its own limit ("다른 외용제" does not cover an oral drug; "전신 작용", "내복약" does not cover a topical).
Output line: {{"id": "<same>", {", ".join(f'"{s}": {{"t": "...", "o": "...", "why": "<short Korean: the warning phrase(s) used, empty if both 언급없음>"}}' for s in TAKING.values())}}}

{chr(10).join(blocks)}
"""
    return f


def export_symptom(a):
    drugs = load_drugs()
    done = load_json("symptom_labels.json")
    qids = a.queries or list(QUERIES)
    texts = sorted({symptom_key(r) for _, r in topical(drugs).iterrows()} - {""})
    items = [{"id": sid(t), "efficacy": t} for t in texts if not all(q in done.get(sid(t), {}) for q in qids)]
    write_chunks(items, a.prefix, a.chunks, lambda todo, out: symptom_prompt(todo, out, qids))


def export_verdict(a):
    drugs = load_drugs()
    cand = topical(drugs)
    sym = load_json("symptom_labels.json")
    done = load_json("verdict_labels.json")
    want = set()
    for run in a.runs:
        for f in glob.glob(f"{run}/Q*/result.csv"):
            want |= set(pd.read_csv(f, dtype=str)["품목일련번호"])
    for _, r in cand.iterrows():        # 판정자가 어떤 질의에서든 증상에 맞다고 본 제품
        s = sym.get(sid(symptom_key(r)), {})
        if any(s.get(q) == "예" for q in ALL_QUERIES):
            want.add(r["item_seq"])
    rows = cand[cand["item_seq"].isin(want)]
    pending = {json.loads(line)["id"] for f in JD.glob("todo_ver*.jsonl") for line in f.read_text().splitlines() if line.strip()}
    items = {}
    for _, r in rows.iterrows():
        k = verdict_key(r)
        if k not in done and k not in pending and k not in items:     # 이미 판정했거나 판정 중인 것은 제외
            items[k] = {"id": k, "ingredients": op._norm(r["ingredient"]), "label": op.extract_prompt(r) or "(주의사항 없음)"}
    write_chunks(list(items.values()), a.prefix, a.chunks, verdict_prompt(drugs))


def do_import(a):
    sym, ver = load_json("symptom_labels.json"), load_json("verdict_labels.json")
    bad = 0
    for f in a.files:
        for line in Path(f).read_text().splitlines():
            if not line.strip():
                continue
            try:
                o = json.loads(line)
            except json.JSONDecodeError:
                bad += 1
                continue
            i = o.get("id", "")
            qs = [q for q in ALL_QUERIES if q in o]
            if i.startswith("s") and qs and all(o[q] in ("예", "아니오") for q in qs):
                # 질의 일부만 판정한 줄(예: 검증용 Q5)도 기존 판정에 합침. Q1~Q4 판정의 메모는 note, 그 밖은 note_<질의>
                d = sym.setdefault(i, {})
                d.update({q: o[q] for q in qs})
                if set(qs) <= set(QUERIES):
                    d["note"] = o.get("note", "")
                else:
                    d.update({f"note_{q}": o.get("note", "") for q in qs if q not in QUERIES})
            elif i.startswith("v") and all(isinstance(o.get(s), dict) and o[s].get("t") in LEVELS and o[s].get("o") in LEVELS
                                             for s in TAKING.values()):
                ver[i] = {s: o[s] for s in TAKING.values()}
            else:
                bad += 1
    JD.mkdir(parents=True, exist_ok=True)
    (JD / "symptom_labels.json").write_text(json.dumps(sym, ensure_ascii=False, indent=1))
    (JD / "verdict_labels.json").write_text(json.dumps(ver, ensure_ascii=False, indent=1))
    print(f"증상 판정 {len(sym)}개, 경고 판정 {len(ver)}개 저장 (형식 오류 {bad}줄)")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("export-symptom")
    s.add_argument("--chunks", type=int, default=2)
    s.add_argument("--queries", nargs="+", help="판정할 질의 (기본 Q1~Q4). 검증용: --queries Q5")
    s.add_argument("--prefix", default="sym")
    v = sp.add_parser("export-verdict")
    v.add_argument("--chunks", type=int, default=4)
    v.add_argument("--runs", nargs="+", default=[str(ROOT / "data" / "runs" / "final")])
    v.add_argument("--prefix", default="ver", help="파일 이름 (예: ver → todo_ver1.jsonl). 두 번째 내보내기는 다른 이름으로")
    i = sp.add_parser("import")
    i.add_argument("files", nargs="+")
    a = ap.parse_args()
    {"export-symptom": export_symptom, "export-verdict": export_verdict, "import": do_import}[a.cmd](a)


if __name__ == "__main__":
    main()
