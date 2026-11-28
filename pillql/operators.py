"""연산자 모음. 모든 연산자는 표(DataFrame) 또는 값 목록을 받아 표/값을 돌려준다.

결정적:  keyword_filter, group_count
semantic: sem_filter, sem_extract(새), sem_join(새), sem_classify

- semantic 연산자는 JsonCache 로 결과를 메모이즈 (키에 프롬프트 버전 포함, 파일은 모델별)
- LLM 호출 실패(None)는 캐시하지 않음 → 다음 실행에서 자동 재시도
- workers>1 이면 스레드로 동시 호출 (Claude 는 효과 큼, Ollama 는 서버 설정에 따라 다름)
"""
from __future__ import annotations

import hashlib
import os
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .llm import BaseLLM

# PILLQL_CACHE_DIR 로 캐시 폴더를 바꿀 수 있음 (질의당 비용을 빈 캐시에서 측정할 때)
CACHE_DIR = Path(os.environ.get("PILLQL_CACHE_DIR") or Path(__file__).resolve().parents[1] / "data" / "cache")
SYS_LABEL = "너는 의약품 허가 라벨을 읽고 판정하는 도우미다. 라벨에 적힌 내용만 근거로 판단하라."


# ---------------------------------------------------------------- 공통 도구
# 캐시 재사용 기록 ('서로 다른 항목' 단위). 파이프라인이 단계 전후로 차이를 재서
# 'LLM 호출 0회'가 원래 LLM 이 필요 없는 단계인지, 이전 실행 결과를 캐시에서 가져온 것인지 구분해서 보여줌.
# 연산자(또는 용도)별로 따로 셈 → 표에서 "무엇을 몇 개 판단했는지"(효능 문구·주의사항·성분·쌍)를 단위와 함께 보여줌
CACHE_LOG: dict[str, dict[str, int]] = {}
_cache_lock = threading.Lock()


def log_cache(name: str, reused: int, asked: int):
    """name = 연산자/용도 이름, reused = 캐시에 있던 서로 다른 항목 수, asked = 캐시에 없어서 LLM 에 새로 물은 서로 다른 항목 수."""
    with _cache_lock:
        d = CACHE_LOG.setdefault(name, {"reused": 0, "asked": 0})
        d["reused"] += reused
        d["asked"] += asked


def cache_snapshot() -> dict[str, dict[str, int]]:
    with _cache_lock:
        return {k: dict(v) for k, v in CACHE_LOG.items()}


def cache_delta(before: dict, after: dict) -> dict[str, dict[str, int]]:
    out = {}
    for k, v in after.items():
        b = before.get(k, {"reused": 0, "asked": 0})
        d = {"reused": v["reused"] - b["reused"], "asked": v["asked"] - b["asked"]}
        if d["reused"] or d["asked"]:
            out[k] = d
    return out


class JsonCache:
    def __init__(self, name: str):
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        self.path = CACHE_DIR / f"{name}.json"
        self.data = self._load()
        self.new: dict = {}
        self.hits = self.misses = 0

    def _load(self) -> dict:
        return json.loads(self.path.read_text()) if self.path.exists() else {}

    def get(self, key):
        if key in self.data:
            self.hits += 1
            return self.data[key]
        self.misses += 1
        return None

    def set(self, key, value):
        self.data[key] = value
        self.new[key] = value

    def save(self):
        """새 항목이 있을 때만, 디스크의 최신 내용과 합쳐서 저장 (다른 실행이 쓴 항목을 덮어쓰지 않게)."""
        if not self.new:
            return
        merged = {**self._load(), **self.new}
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(merged, ensure_ascii=False, indent=1))
        tmp.replace(self.path)
        self.data, self.new = merged, {}


def _key(*parts) -> str:
    return hashlib.sha1("\x1f".join(map(str, parts)).encode()).hexdigest()[:20]


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", name)


def _chunks(seq, n):
    seq = list(seq)
    return [seq[i:i + n] for i in range(0, len(seq), n)]


def _pmap(fn, items, workers: int = 1):
    """순서를 유지하며 (item, fn(item)) 를 하나씩 내놓음."""
    items = list(items)
    if workers <= 1:
        for it in items:
            yield it, fn(it)
        return
    with ThreadPoolExecutor(max_workers=workers) as ex:
        yield from zip(items, ex.map(fn, items))


# ---------------------------------------------------------------- 결정적 연산자
def keyword_filter(df: pd.DataFrame, col: str, pattern: str) -> pd.DataFrame:
    return df[df[col].fillna("").str.contains(pattern, regex=True)].copy()


def group_count(df: pd.DataFrame, by: str) -> pd.DataFrame:
    return df.groupby(by).size().rename("count").reset_index().sort_values("count", ascending=False)


# ---------------------------------------------------------------- embed_filter (값싼 사전필터)
def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", str(s)).strip()


def embed_filter(df: pd.DataFrame, embedder, queries: list[str], text_col: str, keep_ratio: float,
                 min_keep: int = 0, out_col: str = "sim") -> tuple[pd.DataFrame, pd.DataFrame]:
    """값싼 사전필터 (LLM 호출 없음): 질의 문장(들)과 행 텍스트의 임베딩 코사인 유사도로 상위만 남긴다.

    - 질의 문장이 여러 개면(예: 원래 증상 문장 + 라벨 형식으로 바꾼 문장) 문장별 유사도를 표준화(z점수)한 뒤 최댓값을 씀.
      그냥 최댓값을 쓰면 라벨 형식 문장은 유사도가 전반적으로 높아서 항상 그쪽만 반영됐음 (HANDOFF 5장)
    - 같은 텍스트는 하나로 보고 '서로 다른 텍스트' 기준 상위 keep_ratio 비율을 남김 (최소 min_keep 개).
      질의마다 유사도 수준이 달라 고정 기준값은 맞지 않았음 (HANDOFF 5장)
    반환: (통과한 행, 전체 행 + 점수)
    """
    texts = df[text_col].map(_norm)
    uniq = sorted(set(texts))
    if not uniq:
        return df.copy(), df.assign(**{out_col: []})
    S = embedder.embed(uniq) @ embedder.embed(list(queries)).T          # (문구 수, 질의 문장 수)
    if S.shape[0] > 1:
        S = (S - S.mean(axis=0)) / (S.std(axis=0) + 1e-9)
    sim_u = dict(zip(uniq, S.max(axis=1).round(4)))
    n_keep = min(len(uniq), max(min_keep, int(np.ceil(keep_ratio * len(uniq)))))
    kept = set(sorted(uniq, key=lambda t: -sim_u[t])[:n_keep])
    scored = df.assign(**{out_col: texts.map(sim_u)}).sort_values(out_col, ascending=False)
    return scored[texts.loc[scored.index].isin(kept)].copy(), scored


# ---------------------------------------------------------------- sem_filter
FILTER_VERSION = "f1"


def sem_filter(df: pd.DataFrame, llm: BaseLLM, condition: str, text_cols: dict[str, str],
               batch_size: int = 1, workers: int = 1, out_col: str = "sem_pass", log_as: str = "sem_filter") -> pd.DataFrame:
    """자연어 조건을 만족하는 행만 남긴다. text_cols: {열이름: 표시이름}."""
    cache = JsonCache(f"sem_filter_{_safe(llm.name)}")
    fmt = lambda r: " ".join(f"[{lab}] {_norm(r[c])}" for c, lab in text_cols.items())
    rows = [r for _, r in df.iterrows()]
    keys = [_key(FILTER_VERSION, condition, fmt(r)) for r in rows]
    result = {k: cache.get(k) for k in keys}
    # 같은 텍스트(같은 키)는 한 번만 판단 → 제네릭처럼 효능 문구가 같은 제품은 LLM 호출 1회로 처리
    todo = list({k: r for k, r in zip(keys, rows) if result[k] is None}.items())
    log_cache(log_as, len(set(keys)) - len(todo), len(todo))

    one_schema = {"type": "object", "properties": {"pass": {"type": "boolean"}}, "required": ["pass"]}
    batch_schema = {"type": "object", "properties": {"results": {"type": "array", "items": {
        "type": "object", "properties": {"id": {"type": "integer"}, "pass": {"type": "boolean"}},
        "required": ["id", "pass"]}}}, "required": ["results"]}

    def work(chunk):
        if len(chunk) == 1 and batch_size == 1:
            out = llm.complete_json(SYS_LABEL, f"조건: {condition}\n\n{fmt(chunk[0][1])}\n\n이 약이 조건을 만족하는가?",
                                    one_schema, tag="sem_filter")
            return None if out is None else [bool(out.get("pass", False))]
        body = "\n".join(f"{i}. {fmt(r)}" for i, (_, r) in enumerate(chunk))
        out = llm.complete_json(SYS_LABEL, f"조건: {condition}\n\n{body}\n\n각 번호의 약이 조건을 만족하는지 판정하라.",
                                batch_schema, tag="sem_filter")
        if out is None:
            return None
        got = {x.get("id"): bool(x.get("pass")) for x in out.get("results", [])}
        return [got.get(i, False) for i in range(len(chunk))]

    for chunk, vals in _pmap(work, _chunks(todo, batch_size), workers):
        for (k, _), v in zip(chunk, vals or [None] * len(chunk)):
            result[k] = v
            if v is not None:
                cache.set(k, v)
    cache.save()

    df = df.copy()
    df[out_col] = [result[k] for k in keys]
    out = df[df[out_col] == True].copy()  # noqa: E712
    # 판단 실패(None)는 '탈락'과 구분해서 attrs 에 남김 → 파이프라인이 따로 보고. 캐시에 안 남으므로 재실행 시 재시도
    out.attrs["failed"] = df[df[out_col].isna()][["item_seq", "name"]].to_dict("records")
    return out


# ---------------------------------------------------------------- sem_extract (새 연산자)
EXTRACT_VERSION = "e5"
EXTRACT_COLS = {"must_know": "사용 전 반드시 알아야 할 내용", "precautions": "사용상 주의사항",
                "interactions": "주의해야 할 약 또는 음식"}
EXTRACT_SYS = """너는 의약품 허가 라벨에서 '이 약을 다른 약과 함께(병용) 사용하는 것'에 대한 경고를 추출한다.

[추출 대상]
- 이 약과 함께 사용하면 안 되거나 주의가 필요한 다른 약물, 성분, 약물 계열.
- '~약을 복용(사용) 중인 환자는 이 약을 사용하지 마십시오'처럼 다른 약을 쓰는 사람을 대상으로 한 경고도 병용 경고이므로 그 약을 추출한다.

[추출하지 않는 것]
- 사람(임부, 수유부, 소아, 고령자, 음주자 등)과 질환·체질(알레르기 체질, 간장애, 천식 등) 자체.
- 과민증·알레르기 경고. 예) '○○ 성분에 과민증이 있는 사람은 사용하지 마십시오'는 그 성분에 대한 알레르기 경고이지 병용 경고가 아니다.
- 음식, 술, 담배, 카페인 음료, 화장품.
- 특정 대상이 '이 약 또는 다른 약'을 쓸 때의 경고처럼, 그 약을 이 약과 함께 쓰는 상황이 아닌 경고.
- 이 약 자체의 용량·용법·사용 기간에 대한 경고.

[수준]
- 금지: '함께 사용(복용)하지 마십시오', '~를 사용 중인 환자는 이 약을 사용하지 마십시오' 등
- 상의: '의사 또는 약사와 상의하십시오' 등

[출력 규칙]
- substance: 라벨 표현을 짧게 그대로 쓴다. 여러 개가 나열되면 하나씩 분리한다. 예) '아스피린, 와파린' → 두 항목
- 같은 약물이 여러 곳에 나오면 한 항목으로 묶고, 나온 곳마다 mentions 에 열 이름(column), 수준(level), 근거 원문(evidence, 40자 이내)을 적는다.
- 해당 내용이 없으면 빈 목록을 반환한다."""
EXTRACT_SCHEMA = {"type": "object", "properties": {"items": {"type": "array", "items": {
    "type": "object",
    "properties": {
        "substance": {"type": "string"},
        "mentions": {"type": "array", "items": {
            "type": "object",
            "properties": {"column": {"type": "string", "enum": list(EXTRACT_COLS.values())},
                           "level": {"type": "string", "enum": ["금지", "상의"]},
                           "evidence": {"type": "string"}},
            "required": ["column", "level", "evidence"]}}},
    "required": ["substance", "mentions"]}}}, "required": ["items"]}


def extract_prompt(r) -> str:
    """주의사항 세 열만 넣음 (제품명은 결과에 영향이 없어 뺌 → 문구가 같은 제네릭끼리 결과 공유)."""
    return "\n".join(f"[{lab}] {_norm(r[c])}" for c, lab in EXTRACT_COLS.items() if str(r[c]).strip())


def extract_key(r) -> str:
    return _key(EXTRACT_VERSION, extract_prompt(r))


def sem_extract(df: pd.DataFrame, llm: BaseLLM, workers: int = 1, out_col: str = "warnings_raw",
                progress: bool = False, fallback: BaseLLM | None = None, log_as: str = "sem_extract") -> pd.DataFrame:
    """라벨 텍스트 → [{substance, mentions:[{column, level, evidence}]}].

    질의와 무관하므로 결과 캐시가 곧 materialized view. 키 = (프롬프트 버전, 주의사항 문구).
    같은 문구는 한 번만 추출 (외용제 후보 1,089행 중 서로 다른 문구 699개).
    """
    cache = JsonCache(f"sem_extract_{_safe(llm.name)}")
    rows = [r for _, r in df.iterrows()]
    keys = [extract_key(r) for r in rows]
    result = {k: cache.get(k) for k in keys}
    todo = list({k: r for k, r in zip(keys, rows) if result[k] is None}.items())
    # fallback 이 있으면 캐시에 없는 항목은 fallback 쪽 호출에서 기록 (두 번 세지 않게)
    log_cache(log_as, len(set(keys)) - len(todo), len(todo) if fallback is None or fallback is llm else 0)

    def work(kr):
        out = llm.complete_json(EXTRACT_SYS, extract_prompt(kr[1]), EXTRACT_SCHEMA, tag="sem_extract")
        if out is None:
            return None
        return [x for x in out.get("items", []) if x.get("substance") and x.get("mentions")]

    for i, ((k, _), v) in enumerate(_pmap(work, todo, workers), 1):
        result[k] = v
        if v is not None:
            cache.set(k, v)
        if i % 20 == 0:
            cache.save()
            if progress:
                print(f"  sem_extract {i}/{len(todo)}  {llm.stats.summary()}", flush=True)
    cache.save()
    df = df.copy()
    df[out_col] = [result[k] for k in keys]          # 실패한 행은 None
    df["extract_source"] = [llm.name if result[k] is not None else None for k in keys]
    if fallback is not None and fallback is not llm and df[out_col].isna().any():
        # 예: 캐시 전용(임시 결과)에 없는 새 제품 → 대체 LLM 으로 추출 (출처는 extract_source 열에 남음)
        miss = df[df[out_col].isna()]
        fb = sem_extract(miss, fallback, workers=workers, out_col=out_col, progress=progress, log_as=log_as)
        vals, srcs = dict(zip(miss.index, fb[out_col])), dict(zip(miss.index, fb["extract_source"]))
        df[out_col] = [vals.get(i, v) if v is None else v for i, v in zip(df.index, df[out_col])]
        df["extract_source"] = [srcs.get(i, s) if s is None else s for i, s in zip(df.index, df["extract_source"])]
    return df


# ---------------------------------------------------------------- sem_join (새 연산자)
JOIN_VERSION = "j5"


def sem_join(left: list[str], right: list[str], llm: BaseLLM, relation: str,
             batch_size: int = 1, workers: int = 1, pairs: list[tuple[str, str]] | None = None,
             log_as: str = "sem_join") -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """left × right 중 relation 을 만족하는 (l, r) 쌍. 반환: (매칭된 쌍, 판정에 실패한 쌍).

    판정 실패(LLM 호출 실패·형식 오류)는 '매칭 안 됨'과 구분해서 돌려줌 → 파이프라인이 '확인불가'로 처리.

    batch_size=1 (기본): 쌍마다 예/아니오로 판정. 호출은 많지만 작은 모델도 정확함.
    batch_size>1       : B 후보를 묶어 번호를 고르게 함. 호출은 적지만 e4b 는 번호를 엉뚱하게 고르는
                         오류가 많았음 (2026-11-27 Q1 실측: 히드로코르티손 ↔ 플루클록사실린 등 오매칭 다수).
    pairs              : 판정할 쌍을 직접 지정 (blocking 으로 후보 쌍을 줄였을 때). 항상 쌍별 판정.
    """
    cache = JsonCache(f"sem_join_{_safe(llm.name)}")
    if pairs is not None:
        batch_size = 1
        tasks = [(l, [r]) for l, r in sorted(set(pairs))]
    else:
        tasks = [(l, chunk) for l in sorted(set(left)) for chunk in _chunks(sorted(set(right)), batch_size)]
    mode = "pair" if batch_size == 1 else f"batch{batch_size}"
    schema_pair = {"type": "object", "properties": {"match": {"type": "boolean"}}, "required": ["match"]}
    schema_batch = {"type": "object", "properties": {"matches": {"type": "array", "items": {"type": "integer"}}},
                    "required": ["matches"]}
    got = {}
    todo = []
    for l, chunk in tasks:
        k = _key(JOIN_VERSION, mode, relation, l, *chunk)
        v = cache.get(k)
        (got.__setitem__((l, tuple(chunk)), v) if v is not None else todo.append((k, l, chunk)))
    log_cache(log_as, len(tasks) - len(todo), len(todo))

    def work(t):
        _, l, chunk = t
        if mode == "pair":
            out = llm.complete_json(
                SYS_LABEL, f"관계: {relation}\n\n[A] {l}\n[B] {chunk[0]}\n\nA와 B가 위 관계를 만족하는가?",
                schema_pair, tag="sem_join")
            return None if out is None else ([0] if out.get("match") else [])
        body = "\n".join(f"{i}. {r}" for i, r in enumerate(chunk))
        out = llm.complete_json(
            SYS_LABEL,
            f"관계: {relation}\n\n[A] {l}\n\n[B 후보]\n{body}\n\nA와 위 관계를 만족하는 B 후보의 번호를 모두 골라라. 없으면 빈 목록.",
            schema_batch, tag="sem_join")
        if out is None:
            return None
        return sorted({i for i in out.get("matches", []) if isinstance(i, int) and 0 <= i < len(chunk)})

    failed = []
    for (k, l, chunk), v in _pmap(work, todo, workers):
        if v is None:
            failed += [(l, r) for r in chunk]
            continue
        cache.set(k, v)
        got[(l, tuple(chunk))] = v
    cache.save()
    return [(l, chunk[i]) for (l, chunk), idx in got.items() for i in idx], failed


# ---------------------------------------------------------------- sem_route (다중 범주 분류, blocking 용)
ROUTE_VERSION = "r1"


def sem_route(values: list[str], llm: BaseLLM, categories: list[str], instruction: str,
              workers: int = 1, fallback: BaseLLM | None = None, log: bool = True) -> dict[str, list[str]]:
    """값 → 해당할 수 있는 범주 목록(0개 이상). 값마다 1회 호출. 실패하면 모든 범주(= 후보를 줄이지 않음).

    fallback: llm 이 답하지 못한 값(예: 캐시 전용 LLM 에 없는 경고 문구)을 대신 판단할 LLM.
    """
    if fallback is not None and fallback is not llm:
        ck = lambda v: _key(ROUTE_VERSION, instruction, "|".join(categories), v)
        have = JsonCache(f"sem_route_{_safe(llm.name)}").data
        known = [v for v in set(values) if ck(v) in have]
        res = {v: have[ck(v)] for v in known}
        log_cache("sem_route", len(known), 0)
        res.update(sem_route([v for v in set(values) if v not in res], fallback, categories, instruction, workers))
        return res
    cache = JsonCache(f"sem_route_{_safe(llm.name)}")
    cats = list(categories)
    ck = lambda v: _key(ROUTE_VERSION, instruction, "|".join(cats), v)
    res, todo = {}, []
    for v in sorted(set(values)):
        c = cache.get(ck(v))
        (res.__setitem__(v, c) if c is not None else todo.append(v))
    if log:
        log_cache("sem_route", len(res), len(todo))
    schema = {"type": "object", "properties": {"categories": {"type": "array", "items": {"type": "string", "enum": cats}}},
              "required": ["categories"]}

    def work(v):
        out = llm.complete_json(SYS_LABEL, f"{instruction}\n범주: {', '.join(cats)}\n\n[대상] {v}", schema,
                                tag="sem_route")
        return None if out is None else [c for c in cats if c in set(out.get("categories", []))]

    for v, got in _pmap(work, todo, workers):
        if got is None:
            res[v] = cats
        else:
            res[v] = got
            cache.set(ck(v), got)
    cache.save()
    return res


# ---------------------------------------------------------------- sem_classify
CLASSIFY_VERSION = "c2"
UNCLASSIFIED = "미분류"      # 분류 실패 표시. '기타'로 두면 blocking 에서 비교가 빠져 '언급없음'이 될 수 있었음 (외부 리뷰)


def sem_classify(values: list[str], llm: BaseLLM, categories: list[str], instruction: str,
                 batch_size: int = 10, workers: int = 1, fallback: BaseLLM | None = None,
                 log: bool = True) -> dict[str, str]:
    """값 → 주어진 범주 중 하나 (마지막 범주는 '기타'로 쓰는 것을 전제).

    fallback: llm 이 답하지 못한 값(예: 캐시 전용 LLM 에 없는 성분)을 대신 분류할 LLM.
    """
    if fallback is not None and fallback is not llm:
        first = sem_classify(values, llm, categories, instruction, batch_size, workers, log=False)
        cache = JsonCache(f"sem_classify_{_safe(llm.name)}")
        ck = lambda v: _key(CLASSIFY_VERSION, instruction, "|".join(categories), v)
        missing = [v for v in set(values) if ck(v) not in cache.data]
        log_cache("sem_classify", len(set(values)) - len(missing), 0)   # 없는 성분은 fallback 호출에서 기록
        if missing:
            first.update(sem_classify(missing, fallback, categories, instruction, batch_size, workers))
        return first
    cache = JsonCache(f"sem_classify_{_safe(llm.name)}")
    cats = list(categories)
    ck = lambda v: _key(CLASSIFY_VERSION, instruction, "|".join(cats), v)
    res, todo = {}, []
    for v in sorted(set(values)):
        c = cache.get(ck(v))
        (res.__setitem__(v, c) if c is not None else todo.append(v))
    if log:
        log_cache("sem_classify", len(res), len(todo))
    schema = {"type": "object", "properties": {"results": {"type": "array", "items": {
        "type": "object", "properties": {"id": {"type": "integer"}, "category": {"type": "string", "enum": cats}},
        "required": ["id", "category"]}}}, "required": ["results"]}

    def work(chunk):
        body = "\n".join(f"{i}. {v}" for i, v in enumerate(chunk))
        out = llm.complete_json(SYS_LABEL, f"{instruction}\n범주: {', '.join(cats)}\n\n{body}", schema,
                                tag="sem_classify")
        if out is None:
            return None
        return {x.get("id"): x.get("category") for x in out.get("results", [])}

    for chunk, got in _pmap(work, _chunks(todo, batch_size), workers):
        for i, v in enumerate(chunk):
            c = (got or {}).get(i)
            if c in cats:
                res[v] = c
                cache.set(ck(v), c)
            else:
                res[v] = UNCLASSIFIED                 # 실패·범주 밖 → '미분류' (캐시 안 함, 다음 실행에서 재시도)
    cache.save()
    return res
