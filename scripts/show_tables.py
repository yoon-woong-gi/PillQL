"""한 질의 실행 결과를 마크다운 문서로 정리 (발표 자료의 '실행 예시'용).

구성 (두괄식)
  1. 한눈에 보기 : 질문 → 입력 테이블 → 출력 테이블 → 답
  2. 단계별 흐름 : 단계마다 입력·출력 행 수와 'LLM 이 무엇을 몇 개 판단했는지'(단위 포함, 캐시 재사용/새로 판단)
  3. 단계별 상세 : 각 단계의 중간 표
  4. 실행 설정·비용

usage:
    python3 scripts/show_tables.py data/runs/<실행이름>/<질의>  [-n 10] [-o 파일.md]
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SAFE = {"언급없음", "경고없음"}
WARN_ORDER = ["금지", "경고있음", "상의", "확인불가"]
# 캐시 기록(연산자별) → 표에 쓸 판단 단위
UNIT = {"hyde": "라벨식 질의 문장", "sem_filter": "효능 문구", "sem_extract": "외용제 주의사항 문구",
        "sem_extract_taking": "복용약 주의사항 문구", "sem_classify": "성분",
        "sem_route": "복용약 경고 문구 (해당 계열)", "sem_join_fwd": "정방향 쌍 (복용약 성분 × 외용제 경고)",
        "sem_join_rev": "역방향 쌍 (복용약 경고 × 외용제 성분)", "sem_join": "판정할 쌍",
        "sem_filter_exclude": "③b 원인 한정 검사 효능 문구"}
# 연산자별 기록이 없는 예전 실행용 (단계 → 단위)
OLD_UNIT = {"②": "라벨식 질의 문장", "③": "효능 문구", "④": "주의사항 문구", "⑤": "성분", "⑥": "경고 문구·쌍"}


def cut(v, n=28):
    s = "" if v is None or (isinstance(v, float) and pd.isna(v)) else str(v).replace("\n", " ").replace("|", "/")
    return s if len(s) <= n else s[: n - 1] + "…"


def md(df: pd.DataFrame, n: int, width: int = 28, note: str = "") -> str:
    if df is None or df.empty:
        return "_(없음)_\n"
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(cut(v, width) for v in row) + " |" for row in df.head(n).itertuples(index=False)]
    if len(df) > n:
        lines.append("| " + " | ".join(["…"] * len(df.columns)) + " |")
    tail = f"_총 {len(df):,}행" + (f" 중 {n}행 표시" if len(df) > n else "") + (f". {note}" if note else "") + "_"
    return "\n".join(lines) + "\n\n" + tail + "\n"


def judged(s: dict) -> str:
    """단계 기록 → 'LLM 판단 단위: 효능 문구 331개 (캐시 재사용 331 · 새로 판단 0)'."""
    if not s:
        return "-"
    if "cache" in s:
        if not s["cache"]:
            return "-"
        return "<br>".join(f"{UNIT.get(k, k)} {v['reused'] + v['asked']:,}개 (재사용 {v['reused']:,} · 새로 {v['asked']:,})"
                           for k, v in s["cache"].items())
    if "cache_reused" in s:
        n = s["cache_reused"] + s["llm_asked"]
        return f"{OLD_UNIT.get(s['stage'][0], '항목')} {n:,}개 (재사용 {s['cache_reused']:,} · 새로 {s['llm_asked']:,})" if n else "-"
    return "(이 실행에는 기록 없음)" if s["stage"][0] in OLD_UNIT else "-"


def mname(spec) -> str:
    """모델 이름 표시. 'cached:...' 는 API 대신 세션에서 만든 임시 결과(캐시 전용)."""
    spec = str(spec or "-")
    if spec.startswith("cached:"):
        return "임시 결과 (캐시 전용, API 대신 세션에서 생성)"
    return spec.replace(" (없으면 ", " (캐시에 없으면 ")


def reason_text(m: dict) -> str:
    """table.json 의 매칭된 경고 1개 → '「근거 원문」 (외용제 라벨, 금지)'."""
    ev = (m.get("mentions") or [{}])[0].get("evidence", "")
    side = "외용제 라벨" if str(m.get("direction", "")).startswith("정방향") else "복용약 라벨"
    return f"「{ev or m.get('substance', '')}」 ({side}, {m.get('level', '')})"


def ing_summary(rows: pd.DataFrame, k: int = 3) -> str:
    """주성분 조합별 제품 수. 성분이 많은 복합제는 앞의 2개만 쓰고 '외 N종'."""
    def short(i):
        xs = [x for x in i.split(",") if x]
        return "+".join(xs[:2]) + (f" 외 {len(xs) - 2}종" if len(xs) > 2 else "")
    c = Counter(rows["주성분"].str.replace(" ", "", regex=False))
    parts = [f"{short(i)} {n}개" for i, n in c.most_common(k)]
    return ", ".join(parts) + (" 등" if len(c) > k else "")


def cat_ingredients(rows: pd.DataFrame, cat: str, icat: dict, k: int = 3) -> str:
    """이 계열로 분류된 이유가 된 성분 (제품 성분 중 계열이 cat 인 것) 별 제품 수. 예: '살리실산메틸 10개, 살리실산글리콜 2개'."""
    c = Counter()
    for ing in rows["주성분"]:
        for x in {i.strip() for i in ing.split(",") if i.strip() and icat.get(i.strip()) == cat}:
            c[x] += 1
    if not c:
        return ing_summary(rows, k)
    return ", ".join(f"{i} {n}개" for i, n in c.most_common(k)) + (" 등" if len(c) > k else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("-n", type=int, default=10)
    ap.add_argument("-o", "--out")
    a = ap.parse_args()
    d = Path(a.run_dir)
    run = json.loads((d / "run.json").read_text())
    cfg, st = run["config"], {s["stage"][0]: s for s in run["stages"]}

    def rd(f):
        try:
            return pd.read_csv(d / f, dtype=str, encoding="utf-8-sig").fillna("")
        except (FileNotFoundError, pd.errors.EmptyDataError):    # 0행 결과(예: 충돌 없음)는 빈 파일로 저장됨
            return pd.DataFrame()

    drugs = pd.read_csv(ROOT / "data" / "drugs.csv", dtype=str).fillna("")
    ren = {"item_seq": "품목일련번호", "name": "제품명", "usage": "사용법", "efficacy": "효능", "sim": "유사도"}
    taking = run.get("taking") or {}
    tname = taking.get("name", cfg["taking_product"])
    res = rd("result.csv")
    table = json.loads((d / "table.json").read_text()) if (d / "table.json").exists() else []
    matched = {str(r["item_seq"]): r.get("matched") or [] for r in table}
    scheme = run.get("scheme", {}).get("name", "three_level")
    ic = rd("stage5_ingredient_categories.csv")
    icat = dict(zip(ic["성분"], ic["계열"])) if not ic.empty else {}

    out = [f"# [{cfg['qid']}] {cfg['title']}\n"]

    # ------------------------------------------------------------ 1. 한눈에 보기
    out.append("## 1. 한눈에 보기\n")
    out.append(f"### 질문\n> **\"{tname}을(를) 먹고 있는데, '{cfg['symptom']}' 증상에 바르거나 붙이는(뿌리는) 약 중 "
               f"같이 써도 되는 약은?\"**\n")
    out.append("시스템에 들어가는 값: 복용약 제품명(`taking_product`) + 증상 문장(`symptom`). "
               "자연어 질문 한 문장으로 넣으려면 `scripts/ask.py`.\n")

    out.append("### 입력 테이블\n")
    out.append(f"식약처 e약은요 의약품 표 **{len(drugs):,}행 × 13열** (제품마다 효능·사용법·주의사항 등이 자연어 문장). "
               "아래는 이 질의와 관련된 행 일부 (복용약 + 결과에 나온 외용제):\n")
    sample_ids = [drugs.loc[drugs["name"] == tname, "item_seq"].head(1).tolist()]
    if not res.empty:
        safe_ids = res.loc[res["판정"].isin(SAFE), "품목일련번호"].head(2).tolist()
        warn_ids = res.loc[~res["판정"].isin(SAFE), "품목일련번호"].head(2).tolist()
        sample_ids.append(safe_ids + warn_ids)
    ids = [i for g in sample_ids for i in g]
    samp = drugs.set_index("item_seq").loc[[i for i in ids if i in set(drugs["item_seq"])]].reset_index()
    samp = samp.assign(주의사항=(samp["must_know"] + " " + samp["precautions"] + " " + samp["interactions"]).str.strip())
    out.append(md(samp[["name", "ingredient", "efficacy", "usage", "주의사항"]].rename(
        columns={"name": "제품명", "ingredient": "주성분", "efficacy": "효능", "usage": "사용법"}), 6, 30,
        note="나머지 열: 업체명, 품목일련번호, 부작용, 보관법, 공개일자, 수정일자 등"))

    out.append("\n### 출력 테이블\n")
    if res.empty:
        out.append("_(결과 없음 — ③까지만 실행한 경우)_\n")
    else:
        view = res.assign(근거=[" / ".join(reason_text(m) for m in matched.get(i, [])) for i in res["품목일련번호"]])
        order = {"언급없음": 0, "경고없음": 0, "상의": 2, "금지": 3, "경고있음": 3, "확인불가": 1}
        view = view.assign(_o=view["판정"].map(order).fillna(9)).sort_values(["_o", "대표 계열", "제품명"])
        view = view[["제품명", "주성분", "대표 계열", "판정", "근거"]]
        out.append(f"증상에 맞는 외용제 **{len(view)}개**와 각각의 판정 (써도 되는 약 먼저). 전체는 `result.csv`.\n")
        out.append(md(view, 20 if len(view) <= 20 else a.n + 5, 34))

    out.append("\n### 답\n")
    if not res.empty:
        safe = res[res["판정"].isin(SAFE)]
        warned = res[~res["판정"].isin(SAFE)]
        short = tname.split("(")[0]
        out.append(f"- '{cfg['symptom']}'에 쓸 수 있는 외용제는 **{len(res)}개**입니다.")
        if len(safe):
            out.append(f"- 그중 **{len(safe)}개**는 두 라벨(외용제·복용약) 어디에도 함께 쓰는 것에 대한 경고가 **없습니다** → 써도 되는 약 (계열별):")
            for cat, g in sorted(safe.groupby("대표 계열"), key=lambda kv: -len(kv[1])):
                ex = ", ".join(g["제품명"].head(3)) + (" 등" if len(g) > 3 else "")
                out.append(f"  - **{cat} {len(g)}개** — 이 계열로 분류된 성분: {cat_ingredients(g, cat, icat)} / 예: {ex}")
        else:
            out.append(f"- 그중 두 라벨 어디에도 경고가 없는 약은 **없습니다** → {short} 복용 중에는 라벨 기준으로 권할 수 있는 외용제가 없음.")
        for lab in WARN_ORDER:
            g = warned[warned["판정"] == lab]
            if g.empty:
                continue
            what = {"금지": "함께 쓰지 말라는 경고", "경고있음": "경고", "상의": "의사·약사와 상의하라는 경고",
                    "확인불가": "판단 실패(추출·매칭 결과 없음)"}[lab]
            out.append(f"- **{lab} {len(g)}개** ({what}):")
            reasons = Counter()
            for i in g["품목일련번호"]:
                for r in {reason_text(m) for m in matched.get(i, [])}:
                    reasons[r] += 1
            if len(g) <= 5:
                for _, r in g.iterrows():
                    rs = " / ".join(reason_text(m) for m in matched.get(r["품목일련번호"], []))
                    out.append(f"  - {r['제품명']}" + (f" ← {rs}" if rs else ""))
            else:
                for r, n in reasons.most_common(3):
                    out.append(f"  - {n}개: {r}")
        if scheme == "three_level":
            out.append("- 대상 사용자(지금 약사·의사와 상담할 수 없는 사람) 기준으로 **'상의'도 피해야 할 약**으로 봅니다 (D1).")
        out.append("- ※ 식약처 라벨 문구를 기준으로 찾은 **정보 검색 결과**이며 의학적 판단이 아닙니다.\n")

    # ------------------------------------------------------------ 2. 단계별 흐름
    out.append("## 2. 단계별 흐름 요약\n")
    out.append("각 단계는 앞 단계의 **출력 테이블을 입력**으로 받습니다. 'LLM 판단 단위'는 LLM 이 실제로 판단한 대상과 개수입니다 "
               "(같은 내용은 한 번만 판단하므로 행 수와 다를 수 있음). '재사용'은 이전 실행에서 같은 질문을 이미 판단해 캐시에서 가져온 것, "
               "'새로'는 이번에 LLM 을 호출한 것.\n")
    s2, s3, s4, s5, s6 = (dict(st.get(k) or {}) for k in "②③④⑤⑥")
    # 예전 실행 기록에 없는 값은 저장된 중간 표에서 계산
    ex = rd("stage4_extracted.csv")
    if not ex.empty:
        real = ex[~ex["약물"].isin(["(병용 경고 없음)", "(추출 결과 없음)"])]
        is_take = real["제품명"].str.startswith("[복용약]")
        s4.setdefault("warnings_topical", int((~is_take).sum()))
        s4.setdefault("warnings_taking", int(is_take.sum()))
        s4.setdefault("products_with_warnings", int(real.loc[~is_take, "제품명"].nunique()))
    if not ic.empty:
        s5.setdefault("ingredients_topical", len(ic))
        s5.setdefault("ingredients_taking", len(set(taking.get("ingredients", [])) - set(ic["성분"])))
    jp = rd("stage6_join_pairs.csv")
    if not jp.empty:
        s6.setdefault("matched_fwd", int(jp["방향"].str.startswith("정방향").sum()))
        s6.setdefault("matched_rev", int(jp["방향"].str.startswith("역방향").sum()))
    else:
        s6.setdefault("matched_fwd", 0), s6.setdefault("matched_rev", 0)
    n_take = s4.get("taking_label_rows", 1)
    rows_in4 = s4.get("rows_in", 0) - (0 if "taking_label_rows" in s4 else 1)       # 예전 기록은 복용약 1행 포함
    n_safe = int(res["판정"].isin(SAFE).sum()) if not res.empty else 0
    filter_llm = run.get("filter_llm") or run["llm"]
    model = {"①": "-", "②": "bge-m3 (임베딩)" + (f" + {run['llm']} (질의 문장 생성)" if s2.get("queries") else ""),
             "③": f"{filter_llm} (조건 문장: {cfg.get('filter_prompt', 'basic')})",
             "④": mname(run.get("extract_llm")), "⑤": mname(run.get("classify_llm")),
             "⑥": f"{run['llm']} (쌍 판정) + 경고별 해당 계열은 ⑤와 같은 LLM", "⑦": "-", "⑧": "-"}
    flow = [
        ("①", "keyword_filter", "일반", "사용법 열에 바르다·붙이다 등 외용 표현이 있는 행만", f"의약품 {st['①']['rows_in']:,}행",
         f"외용제 후보 {st['①']['rows_out']:,}행"),
        ("②", "embed_filter", "일반·임베딩", "효능 문구와 증상의 임베딩 유사도 상위만 (값싼 사전필터)",
         f"{s2.get('rows_in', 0):,}행 (서로 다른 효능 문구 {s2.get('unique_texts_in', '?')}개)",
         f"{s2.get('rows_out', 0):,}행 (효능 문구 {s2.get('unique_texts_out', '?')}개)"),
        ("③", "sem_filter", "semantic", "효능이 증상에 쓰일 수 있나 (예/아니오)",
         f"{s3.get('rows_in', 0):,}행 (효능 문구 {s2.get('unique_texts_out', '?')}개)", f"증상에 맞는 외용제 {s3.get('rows_out', 0):,}행"),
        ("④", "sem_extract", "semantic, **새 연산자**", "주의사항 3개 열 → 병용 경고 목록 (약물·수준·근거)",
         f"외용제 {rows_in4:,}행 + 복용약 라벨 {n_take}행",
         f"같은 행 + 경고 목록 (외용제 경고 {s4.get('warnings_topical', '?')}개, 복용약 경고 {s4.get('warnings_taking', '?')}개)"),
        ("⑤", "sem_classify", "semantic", "성분 → 계열 9개 중 하나, 제품 대표 계열은 우선순위로",
         f"외용제 {s5.get('rows_in', 0):,}행 (성분 {s5.get('ingredients_topical', '?')}종) + 복용약 성분 {s5.get('ingredients_taking', '?')}종",
         f"외용제 {s5.get('rows_out', 0):,}행 + 대표 계열"),
        ("⑥", "sem_route + sem_join", "semantic, **새 연산자**", "복용약 ↔ 외용제 경고를 양방향으로 매칭",
         f"외용제 {s6.get('rows_in', 0):,}행 + ④⑤ 결과", f"외용제 {s6.get('rows_out', 0):,}행 + 매칭된 경고 "
         f"(정방향 {s6.get('matched_fwd', '?')}쌍, 역방향 {s6.get('matched_rev', '?')}쌍)"),
        ("⑦", "verdict", "일반", "매칭된 경고 수준 → 금지/상의/언급없음/확인불가", f"{st['⑦']['rows_in']:,}행", f"{st['⑦']['rows_out']:,}행 + 판정"),
        ("⑧", "group_count", "일반", "'언급없음'(써도 되는 약)만 계열별로 셈", f"{st['⑧']['rows_in']:,}행",
         f"계열 {st['⑧']['rows_out']}행 (써도 되는 약 {n_safe}개)"),
    ]
    tbl = pd.DataFrame([{"단계": k, "연산자": f"{op} ({kind})", "하는 일": what, "모델": model[k], "입력": i, "출력": o,
                         "LLM 판단 단위": judged(st.get(k)), "LLM 호출": f"{st[k]['calls']}회" if k in st else "-",
                         "시간": f"{st[k]['wall_sec']}초" if k in st else "-"} for k, op, kind, what, i, o in flow])
    out.append(md(tbl, 20, 200))

    # ------------------------------------------------------------ 3. 단계별 상세
    out.append("\n## 3. 단계별 상세\n")

    def sec(title, key, explain=""):
        s = st.get(key)
        info = f" — 입력 {s['rows_in']:,}행 → 출력 {s['rows_out']:,}행, LLM 호출 {s['calls']}회, {s['wall_sec']}초" if s else ""
        out.append(f"\n### {title}{info}\n")
        j = judged(s)
        if j not in ("-",):
            out.append(f"> LLM 판단 단위: {j.replace('<br>', ' / ')}\n")
        if explain:
            out.append(explain + "\n")
        return s

    sec("① keyword_filter: 사용법으로 외용제 후보 추리기 (일반 연산자)", "①")
    out.append(md(rd("stage1_candidates.csv").rename(columns=ren), a.n))
    sec("② embed_filter: 증상과 효능의 임베딩 유사도로 상위만 남기기 (일반 연산자, 임베딩)", "②",
        (f"비교에 쓴 질의 문장: " + " / ".join(f"「{q}」" for q in s2["queries"]) + "  \n"
         f"(두 번째 문장은 증상을 라벨 형식으로 바꾼 것(HyDE)이고, 이 문장을 만드는 데 LLM 을 씀)  \n"
         f"서로 다른 효능 문구 {s2.get('unique_texts_in')}개 → 상위 {s2.get('unique_texts_out')}개") if s2.get("queries") else "")
    out.append(md(rd("stage2_prefilter.csv").rename(columns=ren), a.n))
    u = s2.get("unique_texts_out")
    sec("③ sem_filter: 효능이 증상에 맞는가 (semantic)", "③",
        f"입력 {s3.get('rows_in', 0):,}행의 효능 문구 중 서로 다른 것은 **{u}개** (제네릭처럼 같은 문구를 쓰는 제품이 많음). "
        f"LLM 은 문구마다 한 번 판단하고 그 결과를 같은 문구의 제품 모두에 적용 → {u}번 판단으로 {s3.get('rows_in', 0):,}행 전부를 판정. "
        f"통과한 제품의 서로 다른 효능 문구는 {s3.get('unique_texts', '?')}개." if u else "")
    out.append(md(rd("stage3_filtered.csv").rename(columns=ren), a.n, 40))
    sec("④ sem_extract: 주의사항 → 병용 경고 약물·수준·근거 (semantic, 새 연산자)", "④",
        f"입력은 ③을 통과한 **외용제 {rows_in4:,}행 + 복용약 라벨 {n_take}행** (복용약 라벨의 경고는 ⑥ 역방향 매칭에 씀). "
        f"같은 주의사항 문구는 한 번만 추출. 아래 표는 **경고 1개당 1행**이라 행 수가 제품 수와 다름 "
        f"(경고가 없는 제품은 '(병용 경고 없음)' 1행). 경고가 있는 외용제: {s4.get('products_with_warnings', '?')}개.")
    out.append(md(rd("stage4_extracted.csv"), a.n, 40))
    sec("⑤ sem_classify: 성분 → 계열 (semantic) + 제품 대표 계열 (일반, 우선순위 D4)", "⑤",
        f"판단 단위는 제품이 아니라 **성분**: 외용제 {s5.get('rows_in', 0)}개 제품의 주성분을 모으면 서로 다른 성분 "
        f"{s5.get('ingredients_topical', '?')}종, 여기에 복용약 성분 {s5.get('ingredients_taking', '?')}종(⑥ 매칭에 씀)을 더해 분류. "
        "제품의 대표 계열은 그 제품 성분들의 계열 중 우선순위가 가장 높은 것. 아래 표는 외용제 성분만.")
    out.append(md(rd("stage5_ingredient_categories.csv"), a.n))
    sec("⑥ sem_join: 복용약 ↔ 외용제 의미 매칭 (semantic, 새 연산자)", "⑥",
        "- **정방향**: 외용제 라벨의 경고 약물(④) 중 복용약 성분에 해당하는 것이 있나\n"
        "- **역방향**: 복용약 라벨의 경고 약물(④) 중 외용제 성분(⑤)에 해당하는 것이 있나. 경고마다 해당할 수 있는 계열을 먼저 고르고"
        "(sem_route) 그 계열의 성분만 비교해서 판정할 쌍을 줄임\n"
        "- 특정 성분을 가리키는 경고(예: '나프록센')는 LLM 대신 규칙으로 같은 성분인지 비교")
    out.append("특정 성분을 가리키는 경고 (규칙으로 비교):\n\n" + md(rd("stage6_specific_rule.csv"), a.n, 36))
    out.append("\n역방향: 경고마다 해당할 수 있는 계열 (sem_route):\n\n" + md(rd("stage6_route.csv"), a.n, 36))
    out.append("\n판정한 쌍의 수:\n\n" + md(rd("stage6_join_size.csv"), a.n))
    out.append("\n매칭된 쌍:\n\n" + md(rd("stage6_join_pairs.csv"), a.n, 40))
    sec("⑦ verdict: 제품별 판정 (일반)", "⑦", "매칭된 경고가 없으면 '언급없음', 있으면 가장 강한 수준(금지 > 상의). "
        "매칭 판정에 실패한 쌍이 있으면 '확인불가'.")
    if not res.empty:
        out.append(md(res[["제품명", "주성분", "대표 계열", "판정", "충돌 포함", "판정 근거(매칭된 경고)"]], a.n, 30))
    sec("⑧ group_count: '써도 되는 약'의 계열별 집계 (일반) = 질의의 최종 답", "⑧")
    if not res.empty:
        safe = res[res["판정"].isin(SAFE)]
        agg = [{"대표 계열": c, "써도 되는 약 수": len(g), "이 계열로 분류된 성분": cat_ingredients(g, c, icat, 4),
                "제품": ", ".join(g["제품명"].head(4)) + (" 등" if len(g) > 4 else "")}
               for c, g in sorted(safe.groupby("대표 계열"), key=lambda kv: -len(kv[1]))]
        out.append(md(pd.DataFrame(agg), 20, 60, note=f"합계 {len(safe)}개" if len(safe) else ""))
    out.append("\n계열 × 판정 교차표 (증상에 맞는 제품 전체):\n\n" + md(rd("crosstab.csv"), 20))
    conf = rd("conflicts.csv")
    out.append(f"\n### 라벨 내부 충돌 (D3): {len(conf)}건\n\n" + md(conf, a.n, 40))

    # ------------------------------------------------------------ 4. 설정·비용
    tot = run["stages"]
    out.append("\n## 4. 실행 설정과 비용\n")
    out.append("| 단계 | 모델 | 언제 도나 |\n|---|---|---|")
    out.append(f"| ③ 증상 판단 | `{filter_llm}` (조건 문장: `{cfg.get('filter_prompt', 'basic')}`) | 질의마다 |")
    out.append(f"| ② 질의 문장 생성, ⑥ 매칭 | `{run['llm']}` | 질의마다 |")
    out.append(f"| ④ 경고 추출 | {mname(run.get('extract_llm'))} | 제품마다 1번 (캐시) |")
    out.append(f"| ⑤ 성분 분류 | {mname(run.get('classify_llm'))} | 성분마다 1번 (캐시) |\n")
    pol = cfg.get("route_policy", "inclusive")
    out.append(f"- 판정 체계: `{scheme}`" + (" (라벨별 금지/상의/언급없음, 최종 답은 '언급없음'만 — D1)" if scheme == "three_level" else ""))
    out.append(f"- D11: `{pol}`" + (" (먹는 약 라벨의 경고가 바르는 약에도 해당)" if pol == "inclusive"
                                    else " (먹는 약 라벨의 경고는 바르는 약에 적용하지 않음)"))
    out.append(f"- LLM 호출 {sum(s['calls'] for s in tot)}회, 입력 {sum(s['in_tok'] for s in tot):,}토큰, "
               f"출력 {sum(s['out_tok'] for s in tot):,}토큰, ${sum(s['usd'] for s in tot):.3f}, {sum(s['wall_sec'] for s in tot):.0f}초")
    reused = sum(s.get("cache_reused", 0) for s in tot)
    if reused:
        first = ("③ 약 331회 — gpt-6-luna 기준 약 45초·약 $0.02 (`data/runs/v11_luna_persona2/` 기록)" if filter_llm.startswith("openai:")
                 else "③ 약 331회 — e4b 기준 약 6.4분 (`data/runs/v6_cold_prefilter80/` 기록)")
        out.append(f"- 캐시 재사용 {reused:,}건은 호출 0회로 집계됨 (이전 실행에서 같은 판단을 이미 해둠). "
                   f"**같은 설정으로 처음 실행할 때의 질의당 비용**: {first} + ⑥ 매칭 수십 회(로컬, 무료)\n")
    text = "\n".join(out) + "\n"
    if a.out:
        Path(a.out).write_text(text)
        print(f"saved → {a.out}")
    else:
        print(text)


if __name__ == "__main__":
    main()
