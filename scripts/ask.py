"""자연어 질문 한 문장 → (복용약, 증상) 추출 → 파이프라인 실행 → 결과 요약.

usage:
    python3 scripts/ask.py "타이레놀 먹는 중인데 피부가 빨갛고 가려워요. 같이 발라도 되는 연고 있을까요?"
    python3 scripts/ask.py                 # 질문을 입력받음
    python3 scripts/ask.py --yes "..."     # 복용약 후보가 여러 개여도 묻지 않고 1순위 선택
그 밖의 옵션은 run_query.py 와 같음 (--scheme, --no-prefilter, --extract-llm 등)

결과는 data/runs/ask/<시각>/ 에 run_query.py 와 같은 형식으로 저장됨.
"""
import re
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from pillql.labels import get_scheme  # noqa: E402
from pillql.llm import get_llm  # noqa: E402
from pillql.pipeline import QueryConfig, load_drugs, run  # noqa: E402
from run_query import apply_overrides, build_args, fallback_llm, print_stages, resolve_filter_llm, save  # noqa: E402

PARSE_SYS = "너는 의약품 질문에서 정보를 뽑는 도우미다. 질문에 적힌 내용만 쓰고 추측하지 마라."
PARSE_PROMPT = """다음 질문에서 아래 항목을 뽑아라.
- taking: 질문한 사람이 지금 먹고(복용하고) 있는 약 이름들. 질문에 나온 표현 그대로. 없으면 빈 목록
- symptom: 바르거나 붙이는 약을 쓰려는 증상을 짧은 문장으로 (예: '피부가 붉어지고 가려운 증상')
- topical: 바르거나 붙이는 약(외용제)을 찾는 질문이면 true
- want: 질문한 사람이 쓰려고 하는 외용제 종류나 이름 (예: '스테로이드제', '파스'). 없으면 빈 문자열

질문: {q}"""
PARSE_SCHEMA = {"type": "object",
                "properties": {"taking": {"type": "array", "items": {"type": "string"}},
                               "symptom": {"type": "string"}, "topical": {"type": "boolean"},
                               "want": {"type": "string"}},
                "required": ["taking", "symptom", "topical", "want"]}
DISCLAIMER = ("※ 식약처 e약은요 라벨 문구를 기준으로 찾은 정보 검색 결과이며, 의학적 판단이 아닙니다. "
              "사용 전 약사와 상의하세요.")


def product_candidates(drugs, mention: str):
    """질문 속 약 이름 → DB 제품 후보 (제품명 포함 → 없으면 성분명 일치). 정렬: 이름이 그 말로 시작 > 단일 성분 > 짧은 이름."""
    m = re.sub(r"\s+", "", mention)
    names = drugs["name"].str.replace(r"\s+", "", regex=True)
    hit, how = drugs[names.str.contains(re.escape(m))], "제품명"
    if hit.empty:
        ings = drugs["ingredient"].str.replace(" ", "", regex=False).str.split(",")
        hit, how = drugs[ings.map(lambda xs: m in xs)], "성분명"
    if hit.empty:
        return hit, how
    hit = hit.assign(_s=(~names[hit.index].str.startswith(m)).astype(int),
                     _n=hit["ingredient"].str.count(",") + 1, _l=hit["name"].str.len())
    return hit.sort_values(["_s", "_n", "_l"]), how


def choose(hit, mention, how, auto: bool):
    if len(hit) == 1 or auto or not sys.stdin.isatty():
        return hit.iloc[0]
    print(f"\n'{mention}'에 해당하는 제품이 {len(hit)}개 있습니다 ({how} 기준):")
    for i, (_, r) in enumerate(hit.head(10).iterrows(), 1):
        print(f"  {i}. {r['name']}  (성분: {r['ingredient']})")
    sel = input("번호를 고르세요 [1]: ").strip() or "1"
    return hit.iloc[int(sel) - 1] if sel.isdigit() and 1 <= int(sel) <= min(10, len(hit)) else hit.iloc[0]


def wanted_rows(view, want: str):
    """질문에 나온 '쓰려는 약 종류'(예: 스테로이드제, 파스)에 해당하는 제품: 계열 이름이나 제품명에 포함되면 해당."""
    w = re.sub(r"(제|류|약)$", "", want.strip())
    if not w:
        return None, None
    # 계열 이름이 그 말로 '시작'하는지로 비교 ('스테로이드'가 '비스테로이드 소염진통제'에 걸리지 않게)
    has_cat = lambda cats: any(c.strip().startswith(w) for c in str(cats).split(","))
    by_cat = view[view["전체 계열"].fillna("").map(has_cat)]
    by_name = view[view["제품명"].str.contains(w, regex=False)]
    rows = pd.concat([by_cat, by_name]).drop_duplicates("품목일련번호")
    return w, rows


def summarize(view, stages, want: str = ""):
    groups = {"언급없음": [], "경고없음": [], "상의": [], "경고있음": [], "금지": [], "확인불가": []}
    for _, r in view.iterrows():
        groups.setdefault(r["판정"], []).append(r)
    n_in = stages[0]["rows_out"]
    n_pre = stages[1]["rows_out"]
    n_ok = stages[2]["rows_out"]
    print(f"\n[결과] 외용제 {n_in:,}개 → 사전필터 {n_pre:,}개 → 증상에 쓸 수 있는 제품 {n_ok}개")
    w, rows = wanted_rows(view, want)
    if w:
        if rows is not None and len(rows):
            vc = rows["판정"].value_counts().to_dict()
            print(f"  ▶ 질문하신 '{want}'에 해당하는 제품 {len(rows)}개: "
                  + ", ".join(f"{k} {v}개" for k, v in vc.items()))
            for _, r in rows.head(5).iterrows():
                print(f"     - {r['제품명']} → {r['판정']}")
        else:
            print(f"  ▶ 질문하신 '{want}'에 해당하는 제품은 증상에 맞는 제품 중에 없습니다.")
    safe = groups["언급없음"] + groups["경고없음"]
    if safe:
        by = {}
        for r in safe:
            by.setdefault(r["대표 계열"], []).append(r["제품명"])
        print(f"  ✔ 라벨상 함께 쓰는 것에 대한 경고 없음: {len(safe)}개")
        for c, ns in sorted(by.items(), key=lambda kv: -len(kv[1])):
            print(f"     - {c} {len(ns)}개: " + ", ".join(ns[:3]) + (" …" if len(ns) > 3 else ""))
    for lab, mark, text in [("상의", "△", "의사·약사와 상의 필요"), ("경고있음", "△", "경고 있음"),
                            ("금지", "✖", "함께 사용 금지"), ("확인불가", "?", "확인불가(추출 결과 없음)")]:
        rows = groups.get(lab, [])
        if rows:
            print(f"  {mark} {text}: {len(rows)}개")
            for r in rows[:5]:
                why = str(r["판정 근거(매칭된 경고)"] or "")
                print(f"     - {r['제품명']}" + (f"  ← {why[:80]}" if why and why != "nan" else ""))
            if len(rows) > 5:
                print(f"     … 외 {len(rows) - 5}개")
    print("\n" + DISCLAIMER)


def main():
    argv = sys.argv[1:]
    auto = "--yes" in argv
    argv = [x for x in argv if x != "--yes"]
    question = next((x for x in argv if not x.startswith("-") and len(x) > 8), None)
    rest = [x for x in argv if x != question]
    ap, a = build_args(rest)
    if not a.extract_fallback:
        a.extract_fallback = a.llm      # 데모: 임시 추출 결과에 없는 새 제품은 로컬 모델로 대신 추출
    if not question:
        question = input("질문을 입력하세요: ").strip()

    llm = get_llm(a.llm)
    xllm = llm if a.extract_llm == a.llm else get_llm(a.extract_llm)
    cllm = xllm if a.classify_llm == a.extract_llm else (llm if a.classify_llm == a.llm else get_llm(a.classify_llm))
    parsed = llm.complete_json(PARSE_SYS, PARSE_PROMPT.format(q=question), PARSE_SCHEMA, tag="parse") or {}
    print(f"[질문] {question}\n[해석] {parsed}")
    if not parsed.get("taking") or not parsed.get("symptom"):
        sys.exit("복용 중인 약이나 증상을 찾지 못했습니다. 예) '타이레놀 먹는 중인데 모기 물린 데가 가려워요'처럼 물어봐 주세요.")
    if not parsed.get("topical", True):
        print("  (이 시스템은 바르거나 붙이는 외용제만 찾습니다. 외용제 기준으로 진행합니다.)")
    if len(parsed["taking"]) > 1:
        print(f"  (복용약이 여러 개입니다. 현재 버전은 첫 번째('{parsed['taking'][0]}')만 반영합니다.)")

    drugs = load_drugs()
    mention = parsed["taking"][0]
    hit, how = product_candidates(drugs, mention)
    if hit.empty:
        sys.exit(f"'{mention}'에 해당하는 제품을 데이터에서 찾지 못했습니다.")
    prod = choose(hit, mention, how, auto)
    others = [n for n in hit["name"].head(4) if n != prod["name"]]
    print(f"[복용약] {prod['name']} (성분: {prod['ingredient']}) — '{mention}' {how} 일치 {len(hit)}개 중 선택"
          + (f" / 다른 후보: {', '.join(others)}" if others else ""))

    cfg = apply_overrides(QueryConfig(qid="ask", title=question[:60], symptom=parsed["symptom"],
                                      taking_product=prod["name"]), a)
    fllm, fworkers = resolve_filter_llm(a, llm)
    res = run(cfg, llm, get_scheme(a.scheme, consult_as_warning=not a.consult_safe), extract_llm=xllm,
              workers=a.workers, classify_llm=cllm, filter_llm=fllm, filter_workers=fworkers,
              extract_fallback=fallback_llm(a, llm))
    stages = res["stages"]
    out = ROOT / "data" / "runs" / "ask" / time.strftime("%Y%m%d-%H%M%S")
    view, _ = save(res, out)
    summarize(view, stages, parsed.get("want", ""))
    print_stages(stages)
    print(f"\n자세한 결과: {out}")


if __name__ == "__main__":
    main()
