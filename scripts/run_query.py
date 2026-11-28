"""질의 실행.

usage:
    python3 scripts/run_query.py                         # Q1~Q3 전부
    python3 scripts/run_query.py -q Q2                    # 하나만
    python3 scripts/run_query.py --taking "타이레놀정500밀리그람" --symptom "벌레 물려서 가려움"   # 새 질의
    python3 scripts/run_query.py --scheme binary [--consult-safe]   # 이진 라벨
    python3 scripts/run_query.py --extract-llm claude:claude-opus-5-5   # 추출을 실제 Claude API 로
    python3 scripts/run_query.py --no-prefilter           # 임베딩 사전필터 끄기 (최적화 전 비교용)
    python3 scripts/run_query.py --no-blocking            # 역방향 매칭에서 계열 blocking 끄기 (비교용)
    python3 scripts/run_query.py --stop-after filter      # ③ 증상 판단까지만
    python3 scripts/run_query.py --legacy-filter          # 구버전 외용제 필터(393행) (비교용)

결과: data/runs/<실행이름>/<질의>/
  result.csv(판정표) counts.csv(계열별 집계) crosstab.csv(계열×판정) conflicts.csv(라벨 내부 충돌)
  stage*_*.csv(단계별 중간 표) table.json(근거 원문 포함 전체) run.json(단계별 비용)
  → 표 요약 보기: python3 scripts/show_tables.py data/runs/<실행이름>/<질의>
"""
import argparse
import json
import sys
from dataclasses import replace

import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pillql.labels import get_scheme  # noqa: E402
from pillql.llm import get_llm, has_api_key  # noqa: E402
from pillql.pipeline import (DEFAULT_CLASSIFY_LLM, DEFAULT_EXTRACT_LLM, DEFAULT_FILTER_LLM, DEFAULT_LLM,  # noqa: E402
                             LEGACY_TOPICAL_PATTERN, QueryConfig, run)
from pillql.queries import ALL_QUERIES, QUERIES  # noqa: E402


def fmt_matched(ms):
    return " | ".join(f"{m['substance']}({m['level']}{', 충돌' if m['conflict'] else ''}, {m['direction']})"
                      for m in ms)


def _dump(res, out: Path):
    (out / "run.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str))


def save(res, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    for name, df in res.pop("stage_tables").items():
        df.to_csv(out / f"stage{name}.csv", index=False, encoding="utf-8-sig")
    if "filtered" in res:                                   # --stop-after filter
        res.pop("filtered"), res.pop("taking")
        _dump(res, out)
        return None, None
    t = res.pop("table")
    view = t.assign(
        category_all=t["category_all"].map(", ".join),
        matched_text=t["matched"].map(fmt_matched),
        verdict_conflict=t["verdict_conflict"].map({True: "예", False: ""}),
        extract_source=t.get("extract_source", pd.Series(index=t.index, dtype=object)),
    )[["item_seq", "name", "ingredient", "category", "category_all", "verdict", "verdict_conflict", "matched_text",
       "extract_source"]]
    view.columns = ["품목일련번호", "제품명", "주성분", "대표 계열", "전체 계열", "판정", "충돌 포함", "판정 근거(매칭된 경고)",
                    "추출 출처"]
    order = {"금지": 0, "경고있음": 0, "상의": 1, "확인불가": 2, "언급없음": 3, "경고없음": 3}
    view = view.sort_values(["판정", "대표 계열"], key=lambda s: s.map(order) if s.name == "판정" else s)
    view.to_csv(out / "result.csv", index=False, encoding="utf-8-sig")
    t[["item_seq", "name", "ingredient", "category", "category_all", "verdict", "verdict_conflict", "matched",
       "warnings"]].to_json(out / "table.json", orient="records", force_ascii=False, indent=1)
    res.pop("counts").rename(columns={"category": "대표 계열", "count": "제품 수"}).to_csv(
        out / "counts.csv", index=False, encoding="utf-8-sig")
    res.pop("crosstab").to_csv(out / "crosstab.csv", encoding="utf-8-sig")
    conf = res.pop("conflicts")
    conf.to_csv(out / "conflicts.csv", index=False, encoding="utf-8-sig")
    _dump(res, out)
    return view, conf


def print_stages(stages):
    print(f"\n  {'stage':<18}{'in':>6}{'out':>6}{'calls':>7}{'in_tok':>9}{'out_tok':>9}{'usd':>8}{'wall_s':>8}")
    for s in stages:
        print(f"  {s['stage']:<18}{s['rows_in']:>6}{s['rows_out']:>6}{s['calls']:>7}{s['in_tok']:>9}"
              f"{s['out_tok']:>9}{s['usd']:>8.3f}{s['wall_sec']:>8}")


def build_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("-q", "--query", default="all", help="Q1/Q2/Q3/all (--taking/--symptom 을 주면 무시)")
    ap.add_argument("--taking", help="새 질의: 복용 중인 약 제품명 (앞부분 일치)")
    ap.add_argument("--symptom", help="새 질의: 증상 (자연어)")
    ap.add_argument("--llm", default=DEFAULT_LLM, help="질의마다 도는 연산자용")
    ap.add_argument("--filter-llm", default=DEFAULT_FILTER_LLM,
                    help="③ 증상 판단 LLM (기본 openai:gpt-6-luna, 키가 없으면 --llm 으로). e4b 로 돌리려면 --filter-llm ollama:gemma4:e4b")
    ap.add_argument("--filter-workers", type=int, default=8, help="③ 동시 호출 수 (API 모델일 때만 적용)")
    ap.add_argument("--extract-llm", default=DEFAULT_EXTRACT_LLM, help="sem_extract 용 (캐시)")
    ap.add_argument("--classify-llm", default=DEFAULT_CLASSIFY_LLM, help="sem_classify 용 (없는 성분은 --llm 이 대신)")
    ap.add_argument("--extract-fallback", help="추출 결과가 없는 제품을 대신 추출할 LLM (예: ollama:gemma4:e4b)")
    ap.add_argument("--scheme", default="three_level", choices=["three_level", "binary"])
    ap.add_argument("--consult-safe", action="store_true", help="binary 에서 '상의'를 경고없음으로 처리")
    ap.add_argument("--legacy-filter", action="store_true", help="구버전 외용제 필터 (비교용)")
    ap.add_argument("--no-prefilter", action="store_true", help="② 임베딩 사전필터 끄기")
    ap.add_argument("--keep-ratio", type=float, help="② 사전필터에서 남길 비율 (서로 다른 효능 문구 기준)")
    ap.add_argument("--no-hyde", action="store_true", help="② 라벨 형식 질의 문장 쓰지 않기")
    ap.add_argument("--no-blocking", action="store_true", help="⑥ 역방향 매칭 blocking 끄기")
    ap.add_argument("--route-policy", choices=["inclusive", "strict"], default="inclusive",
                    help="D11: inclusive=바르는 약도 먹는 약 라벨의 계열 경고에 해당 / strict=경로가 다르면 해당 안 함")
    ap.add_argument("--filter-batch", type=int, default=1)
    ap.add_argument("--filter-prompt", choices=["basic", "persona", "persona2", "list"], help="③ 증상 판단 조건 문장 (pipeline.FILTER_PROMPTS)")
    ap.add_argument("--filter-exclude", action="store_true", help="③b 원인 한정 약(감염 등) 제외 단계 추가")
    ap.add_argument("--join-batch", type=int, default=1)
    ap.add_argument("--stop-after", choices=["filter"])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=1, help="질의용 LLM 동시 호출 수")
    ap.add_argument("--name", default="latest", help="결과 폴더 이름 (data/runs/<name>)")
    return ap, ap.parse_args(argv)


def resolve_filter_llm(a, llm):
    """③ 증상 판단 LLM 과 동시 호출 수. API 키가 없으면 경고하고 질의용 LLM(로컬)으로."""
    spec = a.filter_llm or a.llm
    if spec == a.llm:
        return None, a.workers
    if not has_api_key(spec):
        print(f"  ⚠ {spec} 를 쓸 API 키가 없어서 ③ 증상 판단을 {a.llm} 로 실행합니다 (.env 에 키를 넣으면 기본 설정으로 실행)")
        return None, a.workers
    return get_llm(spec), (a.workers if spec.startswith("ollama:") else a.filter_workers)


def fallback_llm(a, llm):
    if not a.extract_fallback:
        return None
    return llm if a.extract_fallback == a.llm else get_llm(a.extract_fallback)


def apply_overrides(cfg: QueryConfig, a) -> QueryConfig:
    kw = dict(limit=a.limit, filter_batch=a.filter_batch, join_batch=a.join_batch, route_policy=a.route_policy,
              prefilter=not a.no_prefilter, hyde=not a.no_hyde, join_blocking=not a.no_blocking)
    if a.keep_ratio is not None:
        kw["keep_ratio"] = a.keep_ratio
    if a.filter_prompt:
        kw["filter_prompt"] = a.filter_prompt
    if a.filter_exclude:
        kw["filter_exclude"] = True
    if a.legacy_filter:
        kw["topical_pattern"] = LEGACY_TOPICAL_PATTERN
    return replace(cfg, **kw)


def main():
    ap, a = build_args()
    llm = get_llm(a.llm)
    xllm = llm if a.extract_llm == a.llm else get_llm(a.extract_llm)
    cllm = xllm if a.classify_llm == a.extract_llm else (llm if a.classify_llm == a.llm else get_llm(a.classify_llm))
    scheme = get_scheme(a.scheme, consult_as_warning=not a.consult_safe)
    if a.taking or a.symptom:
        if not (a.taking and a.symptom):
            ap.error("새 질의는 --taking 과 --symptom 을 함께 주세요")
        cfgs = [QueryConfig(qid="custom", title="사용자 입력 질의", symptom=a.symptom, taking_product=a.taking)]
    else:
        cfgs = list(QUERIES.values()) if a.query == "all" else [ALL_QUERIES[a.query]]   # Q5(검증용)는 -q Q5 로만

    for cfg in cfgs:
        cfg = apply_overrides(cfg, a)
        print(f"\n{'=' * 70}\n[{cfg.qid}] {cfg.title}\n  증상: {cfg.symptom}\n  복용약: {cfg.taking_product}")
        fllm, fworkers = resolve_filter_llm(a, llm)
        res = run(cfg, llm, scheme, extract_llm=xllm, workers=a.workers, stop_after=a.stop_after, classify_llm=cllm,
                  filter_llm=fllm, filter_workers=fworkers,
                  extract_fallback=fallback_llm(a, llm))
        stages = res["stages"]
        taking = res.get("taking")
        view, conf = save(res, ROOT / "data" / "runs" / a.name / cfg.qid)
        print_stages(stages)
        if view is None:
            continue
        print(f"  복용약 라벨의 병용 경고 {len(taking['warnings'])}개: "
              + ", ".join(f"{w['substance']}({w['level']}{'*' if w['conflict'] else ''})" for w in taking["warnings"]))
        print(f"\n  판정 분포: {view['판정'].value_counts().to_dict()}")
        print(f"  라벨 내부 충돌: {len(conf)}건 (판정에 영향: {(conf['판정에 영향'] != '아니오').sum() if len(conf) else 0}건)")
        print("  경고 없음 제품의 계열별 집계: "
              + ", ".join(f"{c}={n}" for c, n in view[view['판정'].isin(['언급없음', '경고없음'])]['대표 계열']
                          .value_counts().items()))
    print(f"\n결과 폴더: {ROOT / 'data' / 'runs' / a.name}")


if __name__ == "__main__":
    main()
