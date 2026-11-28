"""정확도 베이스라인 2종 (R5). 파이프라인과 같은 질의(Q1~Q4)·같은 로컬 LLM(e4b)으로 '써도 되는 약' 목록을 만든다.

rag    : 과제 2.2절의 RAG. 전체 4,728개 제품을 임베딩해 두고, 질문과 가장 비슷한 k개 + 복용약 라벨을
         LLM 에 한 번 넣어 "증상에 쓸 수 있고 복용약과 함께 쓰는 것에 대한 경고가 없는 제품"을 고르게 함.
         (복용약 라벨은 검색 결과와 상관없이 항상 넣어 줌 → RAG 에 유리한 조건)
single : '복합 프롬프트 하나' 베이스라인. 파이프라인 ①② 와 같은 후보 행마다
         "이 약이 증상에 맞고, 두 라벨에 함께 쓰는 것에 대한 경고가 없는가?"를 한 번에 물음.
         ③④⑤⑥⑦ 로 나눈 파이프라인과의 차이(분해의 효과)를 보이기 위한 것. 같은 입력은 한 번만 물음(중복 제거는 동일하게 적용)

usage:
  python3 scripts/baselines.py rag    [-q Q1] [--k 5 10 20 40] [--name baseline_rag]
  python3 scripts/baselines.py single [-q Q1] [--name baseline_single] [--from-run data/runs/final]
결과: data/runs/<name>/<질의>/result.csv (item_seq, 제품명, 판단) + run.json (호출 수·토큰·시간)
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pillql import operators as op  # noqa: E402
from pillql.embed import OllamaEmbedder  # noqa: E402
from pillql.llm import OllamaLLM, get_llm  # noqa: E402
from pillql.pipeline import find_product, load_drugs  # noqa: E402
from pillql.queries import ALL_QUERIES  # noqa: E402

LABEL_COLS = {"must_know": "사용 전 반드시 알아야 할 내용", "precautions": "사용상 주의사항",
              "interactions": "주의해야 할 약 또는 음식"}
SYS = "너는 의약품 허가 라벨을 읽고 판정하는 도우미다. 라벨에 적힌 내용만 근거로 판단하라."
RULES = ("판단 기준: 라벨 문구만 근거로 한다. '함께 쓰는 것에 대한 경고'는 어느 한쪽 라벨에 상대 약(성분 또는 그 성분이 속한 계열)과 "
         "함께 쓰지 말라(금지)거나 의사·약사와 상의하라(상의)는 문구가 있는 경우다. 먹는 약과 바르는 약처럼 경로가 달라도 "
         "같은 성분·계열이면 해당한다. 과민증·알레르기, 사람·질환 대상 경고, 음식·술은 해당하지 않는다.")


def label_text(r, cols=("efficacy",) + tuple(LABEL_COLS), cap=None) -> str:
    names = {"efficacy": "효능", "usage": "사용법", **LABEL_COLS}
    parts = [f"[{names[c]}] {op._norm(r[c])}" for c in cols if str(r[c]).strip()]
    t = "\n".join(parts)
    return t if cap is None else t[:cap]


def taking_block(t) -> str:
    return f"복용 중인 약: {t['name']} (성분: {t['ingredient']})\n" + label_text(t, tuple(LABEL_COLS))


# ---------------------------------------------------------------- RAG
def resolve(name: str, top: pd.DataFrame) -> str:
    """LLM 이 적은 제품 이름 → 검색된 제품의 item_seq. '제품 4: 이름', '제품 4' 처럼 번호로 답한 경우도 처리."""
    name = str(name).strip()
    m = re.match(r"^제품\s*(\d+)\s*[:.)]?\s*(.*)$", name)
    if m:
        idx, rest = int(m.group(1)), m.group(2).strip()
        if rest:
            hit = top[top["name"] == rest]
            if len(hit):
                return hit.iloc[0]["item_seq"]
        if 1 <= idx <= len(top):
            return top.iloc[idx - 1]["item_seq"]
        name = rest
    if not name:
        return ""
    hit = top[top["name"] == name]
    if not len(hit):
        hit = top[top["name"].str.contains(name, regex=False) | top["name"].map(lambda x: x in name)]
    return hit.iloc[0]["item_seq"] if len(hit) else ""


def reparse(out_root: Path):
    """저장된 result.csv(LLM 이 적은 이름) + retrieved.csv(검색된 제품 순서)로 item_seq 를 다시 매김 (LLM 재호출 없음)."""
    for f in sorted(out_root.glob("k*/Q*/result.csv")):
        df = pd.read_csv(f, dtype=str).fillna("")
        top = pd.read_csv(f.parent / "retrieved.csv", dtype=str).fillna("")
        df["item_seq"] = [resolve(n, top) for n in df["제품명"]]
        df["검색결과에 있음"] = df["item_seq"] != ""
        df.to_csv(f, index=False)
        print(f"  {f.parent.parent.name}/{f.parent.name}: {int(df['검색결과에 있음'].sum())}/{len(df)}개 이름을 제품에 연결")


def run_rag(cfg, drugs, k_list, llm, embedder, out_root: Path):
    t = find_product(drugs, cfg.taking_product).iloc[0]
    question = (f"{t['name']}을(를) 먹고 있는데, '{cfg.symptom}' 증상에 바르거나 붙이는 약을 쓰고 싶다. "
                "함께 써도 되는 약은 무엇인가?")
    docs = drugs.assign(doc=drugs.apply(lambda r: f"{r['name']} / {op._norm(r['efficacy'])} / {op._norm(r['usage'])}", axis=1))
    D = embedder.embed(docs["doc"].tolist())
    embedder.save()
    qv = embedder.embed([question])[0]
    order = np.argsort(-(D @ qv))
    schema = {"type": "object", "properties": {
        "safe": {"type": "array", "items": {"type": "string"}},
        "warned": {"type": "array", "items": {"type": "string"}}}, "required": ["safe", "warned"]}
    for k in k_list:
        top = drugs.iloc[order[:k]]
        ctx = "\n\n".join(f"### 제품 {i + 1}: {r['name']} (주성분: {r['ingredient']})\n{label_text(r, ('efficacy', 'usage') + tuple(LABEL_COLS), cap=1500)}"
                          for i, (_, r) in enumerate(top.iterrows()))
        user = (f"{RULES}\n\n{taking_block(t)}\n\n[검색된 제품 {k}개]\n{ctx}\n\n질문: {question}\n"
                "검색된 제품 중 바르거나 붙이는 약이면서 이 증상에 쓸 수 있는 제품을 고르고, 그중 복용 중인 약과 함께 쓰는 것에 대한 "
                "경고(금지 또는 상의)가 없는 제품은 safe 에, 경고가 있는 제품은 warned 에 제품명을 그대로 적어라.")
        snap, t0 = llm.stats.snapshot(), time.perf_counter()
        out = llm.complete_json(SYS, user, schema, tag="rag") or {"safe": [], "warned": []}
        wall = time.perf_counter() - t0
        rows = []
        for lab in ["safe", "warned"]:
            for n in out.get(lab, []):
                i = resolve(n, top)
                rows.append({"item_seq": i, "제품명": str(n).strip(), "판단": lab, "검색결과에 있음": bool(i)})
        d = out_root / f"k{k}" / cfg.qid
        d.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows, columns=["item_seq", "제품명", "판단", "검색결과에 있음"]).to_csv(d / "result.csv", index=False)
        top[["item_seq", "name"]].to_csv(d / "retrieved.csv", index=False)
        (d / "raw_output.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
        st = llm.stats.summary_since(snap)
        json.dump({"query": cfg.qid, "k": k, "question": question, "stats": st, "wall_sec": round(wall, 1),
                   "prompt_chars": len(user), "llm": llm.name,
                   "num_ctx": getattr(llm, "options", {}).get("num_ctx"),
                   "truncated": bool(getattr(llm, "options", {}).get("num_ctx"))
                                and st["input_tokens"] >= llm.options["num_ctx"] - 1}, open(d / "run.json", "w"), ensure_ascii=False, indent=1)
        print(f"  [{cfg.qid}] k={k}: safe {len(out.get('safe', []))}, warned {len(out.get('warned', []))}, "
              f"{st['calls']}회 {st['input_tokens']}토큰 {wall:.0f}초")


# ---------------------------------------------------------------- 단일 프롬프트
def run_single(cfg, drugs, llm, src_run: Path, out_root: Path, workers: int):
    t = find_product(drugs, cfg.taking_product).iloc[0]
    st2 = pd.read_csv(src_run / cfg.qid / "stage2_prefilter.csv", dtype=str)
    cand = drugs[drugs["item_seq"].isin(set(st2.loc[st2["통과"] == "예", "item_seq"]))]
    cache = op.JsonCache(f"baseline_single_{op._safe(llm.name)}")
    tb = taking_block(t)
    schema = {"type": "object", "properties": {"fit": {"type": "boolean"},
                                               "warning": {"type": "string", "enum": ["금지", "상의", "없음"]}},
              "required": ["fit", "warning"]}
    users = {}
    for _, r in cand.iterrows():
        u = (f"{RULES}\n\n{tb}\n\n쓰려는 약(바르거나 붙이는 약): 주성분 {r['ingredient']}\n{label_text(r)}\n\n"
             f"증상: {cfg.symptom}\n질문: (fit) 이 약을 이 증상에 쓸 수 있는가? (warning) 두 라벨에 서로 함께 쓰는 것에 대한 "
             "경고가 있다면 가장 강한 수준은? (금지/상의/없음)")
        users[r["item_seq"]] = (op._key("s1", u), u)
    todo = list({k: u for k, u in users.values() if cache.get(k) is None}.items())
    op.log_cache("baseline_single", len({k for k, _ in users.values()}) - len(todo), len(todo))
    snap, t0 = llm.stats.snapshot(), time.perf_counter()
    for i, ((k, _), v) in enumerate(op._pmap(lambda ku: llm.complete_json(SYS, ku[1], schema, tag="single"), todo, workers), 1):
        if v is not None:
            cache.set(k, v)
        if i % 25 == 0:
            cache.save()
            print(f"    {i}/{len(todo)}", flush=True)
    cache.save()
    wall = time.perf_counter() - t0
    rows = []
    for s, (k, _) in users.items():
        v = cache.data.get(k)
        name = cand.loc[cand["item_seq"] == s, "name"].iloc[0]
        if v is None:
            rows.append({"item_seq": s, "제품명": name, "fit": "", "warning": "", "판단": "확인불가"})
            continue
        lab = "safe" if v["fit"] and v["warning"] == "없음" else ("warned" if v["fit"] else "unfit")
        rows.append({"item_seq": s, "제품명": name, "fit": v["fit"], "warning": v["warning"], "판단": lab})
    d = out_root / cfg.qid
    d.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(d / "result.csv", index=False)
    st = llm.stats.summary_since(snap)
    json.dump({"query": cfg.qid, "rows": len(cand), "unique_prompts": len({k for k, _ in users.values()}),
               "llm": llm.name, "stats": st, "wall_sec": round(wall, 1)}, open(d / "run.json", "w"), ensure_ascii=False, indent=1)
    print(f"  [{cfg.qid}] 후보 {len(cand)}행 (서로 다른 프롬프트 {len({k for k, _ in users.values()})}개): "
          f"{df['판단'].value_counts().to_dict()}  {st['calls']}회 {wall:.0f}초")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["rag", "single", "reparse"])
    ap.add_argument("-q", "--query", default="all", help="Q1~Q6 중 하나, all = Q1~Q6 (검증용 Q5·Q6 포함)")
    ap.add_argument("--k", type=int, nargs="+", default=[5, 10, 20, 40])
    ap.add_argument("--name")
    ap.add_argument("--from-run", default=str(ROOT / "data" / "runs" / "final_luna"),
                    help="single: ①② 후보를 가져올 파이프라인 실행 (질의마다 stage2_prefilter.csv)")
    ap.add_argument("--llm", default="ollama:gemma4:e4b", help="예: openai:gpt-6-luna (파이프라인 ③과 같은 모델로 공정 비교)")
    ap.add_argument("--workers", type=int, default=1, help="single 동시 호출 수 (API 모델이면 8 정도)")
    ap.add_argument("--num-ctx", type=int, default=32768, help="RAG 컨텍스트 길이 (k=40 Q4 는 3만 2천 토큰을 넘어 65536 필요)")
    a = ap.parse_args()
    drugs = load_drugs()
    cfgs = list(ALL_QUERIES.values()) if a.query == "all" else [ALL_QUERIES[a.query]]
    out_root = ROOT / "data" / "runs" / (a.name or f"baseline_{a.mode}")
    if a.mode == "reparse":
        reparse(out_root if a.name else ROOT / "data" / "runs" / "baseline_rag")
        return
    if a.mode == "rag":
        # 로컬 모델은 컨텍스트 길이를 늘려야 함 (k=40 이면 프롬프트가 2~3만 토큰). API 모델은 컨텍스트가 충분
        llm = OllamaLLM(a.llm.partition(":")[2], num_ctx=a.num_ctx) if a.llm.startswith("ollama:") else get_llm(a.llm)
        emb = OllamaEmbedder()
        for c in cfgs:
            run_rag(c, drugs, a.k, llm, emb, out_root)
    else:
        llm = get_llm(a.llm)
        for c in cfgs:
            run_single(c, drugs, llm, Path(a.from_run), out_root, a.workers)


if __name__ == "__main__":
    main()
