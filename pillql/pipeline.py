"""대표 질의 파이프라인 (8단계).

  ① keyword_filter  사용법의 외용 표현(활용형 포함) → 외용제 후보                  (결정적)
  ② embed_filter    증상 문장 ↔ 제품 효능의 임베딩 유사도로 명백히 무관한 제품 제외   (값싼 사전필터, LLM 없음)
  ③ sem_filter      효능이 사용자 증상에 적용되는가                              (semantic)
  ④ sem_extract     후보 + 복용약 라벨 → 병용 경고 약물 + 언급별 수준·근거 (캐시)   (semantic, 새 연산자)
     resolve        언급별 수준 → 약물별 수준 (D3: 보수적으로 강한 쪽 + 충돌 표시)   (결정적)
  ⑤ sem_classify    외용제 성분 → 계열 (D5). 제품 대표 계열은 우선순위로 (D4)       (semantic + 결정적)
  ⑥ sem_join        정방향: 복용약 성분 ↔ 외용제 라벨의 경고 약물 표현 (모든 쌍)     (semantic, 새 연산자)
                    역방향: 복용약 라벨의 경고 ↔ 외용제 성분. sem_route 로 경고마다 해당 가능한 계열을
                            고른 뒤 그 계열의 성분하고만 비교 (blocking: 판정할 쌍을 줄이는 최적화)
  ⑦ verdict         라벨 체계(D1: 3단계/이진)로 판정                             (결정적)
  ⑧ group_count     '경고 없음' 제품을 대표 계열별 집계                           (결정적)
"""
from __future__ import annotations

import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pandas as pd

from . import operators as op
from .labels import LabelScheme, resolve_level
from .llm import BaseLLM

DATA = Path(__file__).resolve().parents[1] / "data" / "drugs.csv"

# ① 외용제 판별: 사용법 열의 동사 활용형 + '환부'. 한국어는 활용하면 글자가 바뀌어서('바르다' → 바릅니다/발라/바른)
#    어간만 찾으면 크게 놓침 (구버전 '바르|도포|붙이' = 393행 → 이 패턴 = 1,089행).
TOPICAL_PATTERN = (r"바르|바른|바릅|바를|발라|발랐|붙이|붙인|붙입|붙일|붙여|부착|도포|산포|"
                   r"뿌리|뿌린|뿌립|뿌릴|뿌려|문지르|문지른|문지릅|문지를|문질러|환부")
LEGACY_TOPICAL_PATTERN = r"바르|도포|붙이"           # 비교 실험용 (구버전)

# ④ 추출 LLM 기본값. 지금은 API 대신 Claude Code 세션에서 같은 프롬프트로 만든 '임시 추출 결과'(캐시 전용).
#    최종 테스트 때 "claude:claude-opus-5-5" (실제 API)로 바꿀 것.
DEFAULT_EXTRACT_LLM = "cached:claude-opus-5-5-session"
# ⑤ 성분 → 계열 분류도 질의와 무관 → 1회 계산(큰 모델)으로. 없는 성분은 질의용 LLM(e4b)이 대신 분류.
#    e4b 는 케토프로펜·록소프로펜·인도메타신을 '기타'로, 살리실산메틸을 '피부보호'로 분류하는 등 약물 계열 지식이 약했음
DEFAULT_CLASSIFY_LLM = "cached:claude-opus-5-5-session"
DEFAULT_LLM = "ollama:gemma4:e4b"
# ③ 증상 판단 LLM 기본값 (D13 모델 확정, 2026-11-28): OpenAI gpt-6-luna.
#    검증 질의 Q5 에서 e4b F1 0.640 vs luna 0.991, 질의당 약 $0.02·50초 (동시 8개 호출).
#    OPENAI_API_KEY 가 없으면 run_query·ask 가 경고 후 질의용 LLM(e4b)으로 실행.
DEFAULT_FILTER_LLM = "openai:gpt-6-luna"

# ② 임베딩 사전필터: 서로 다른 효능 문구 중 유사도 상위 KEEP_RATIO 만 남김 (최소 MIN_KEEP 개).
#    scripts/calibrate_prefilter.py 로 정함. Q1·Q2 로 정한 0.4 는 검증용으로 남겨 둔 Q3 에서 재현율 46% 로 실패
#    (일반인 표현 '부기·멍' ↔ 라벨 용어 '종창·타박'을 임베딩이 잘 못 이음) → 세 질의 모두 100% 인 0.8 로 보수적으로 설정.
#    0.8 은 Q3 를 본 뒤 정한 값이라 새 질의에서도 100% 라는 보장은 없음 (근거는 HANDOFF.md 5장)
KEEP_RATIO = 0.8
MIN_KEEP = 20
HYDE_SYS = "너는 식약처 의약품 허가 라벨 문구를 잘 아는 도우미다."
HYDE_PROMPT = ("다음 증상에 쓰는 피부 외용제(바르거나 붙이는 약)의 효능을 식약처 라벨 형식으로 한 문장으로 써라.\n"
               "형식: '이 약은 ○○, ○○, ○○에 사용합니다.' 증상과 관련된 질환명·증상명을 5~8개 나열하고, "
               "제품명이나 성분명은 쓰지 마라.\n\n증상: {symptom}")

# ③ 증상 판단 조건 (sem_filter 의 자연어 조건). 같은 효능 문구라도 조건이 바뀌면 다시 판단함 (캐시 키에 조건 포함)
#   basic   : 처음 버전. "이 증상에 쓰일 수 있나"만 물음
#   persona : 대상 사용자 기준(data/review/JUDGE_CRITERIA.md 1장)의 일반 규칙을 조건에 명시 (2026-11-28 실험).
#             특정 제품이나 오류 사례 문구는 넣지 않음 (정답에 맞춘 과적합을 피하려고)
FILTER_PROMPTS = {
    "basic": "이 약의 효능이 다음 증상에 사용될 수 있다: {symptom}",
    "persona": ("약사·의사와 상담할 수 없는 일반인이 효능 문구만 보고 다음 증상에 스스로 써도 되는 약이다: {symptom}\n"
                "판단 기준:\n"
                "- 효능에 나열된 항목 중 하나라도 이 증상이나 같은 뜻의 표현이면 만족 (가벼운 증상 표현도 포함)\n"
                "- 효능이 세균·진균·바이러스 감염 등 특정 원인으로 생긴 경우에만 쓰도록 한정되어 있으면 만족하지 않음 "
                "(일반인은 원인을 진단할 수 없음)\n"
                "- 증상이 비슷해도 다른 원인(예: 벌레 물림, 화상)에 따른 것으로만 적혀 있으면 만족하지 않음\n"
                "- 눈, 코, 질, 항문, 두피 전용 등 증상 부위와 다른 곳에 쓰는 약이면 만족하지 않음\n"
                "- 소독이나 상처 치료만 하는 약이면 만족하지 않음"),
    # persona2 : persona 수정본 (2026-11-28). 검증 질의 Q5(화상)에서 persona 의 규칙이 잘못 작동한 것을 반영:
    #   특정 질의에 맞춘 예시(벌레 물림·화상, 코 등)를 빼고 기준 문서(JUDGE_CRITERIA 1장)를 그대로 일반 규칙으로 씀.
    #   특히 '소독·상처 관리만 하는 약'은 효능에 해당 증상 자체가 없을 때만 제외 (persona 는 이 조건이 빠졌었음)
    "persona2": ("약사·의사와 상담할 수 없는 일반인이 효능 문구만 보고 다음 증상에 스스로 써도 되는 약이다: {symptom}\n"
                 "판단 기준:\n"
                 "- 효능에 나열된 항목 중 하나라도 이 증상이나 같은 뜻의 표현이면 만족 (가벼운 증상 표현도 포함)\n"
                 "- 단, 그 항목이 특정 원인으로 생긴 경우로만 한정되어 있으면 사용자가 말한 증상의 원인과 같을 때만 만족. "
                 "세균·진균·바이러스 감염처럼 일반인이 스스로 진단할 수 없는 원인으로 한정되어 있으면 만족하지 않음\n"
                 "- 이 증상이 생긴 부위와 다른 신체 부위에만 쓰는 약이면 만족하지 않음\n"
                 "- 효능에 이 증상 자체는 없고 다른 증상이나 소독·상처 관리만 적혀 있으면 만족하지 않음"),
    # list : basic + 긍정 규칙 한 줄만 (persona 는 규칙이 많아 e4b 가 제외 규칙을 과하게 적용 → 하나씩 시험)
    "list": ("이 약의 효능이 다음 증상에 사용될 수 있다: {symptom}\n"
             "(효능에 나열된 항목 중 하나라도 이 증상이나 같은 뜻의 표현이면 만족. 가벼운 증상 표현도 포함)"),
}
# ③b 제외 단계 (선택): ③을 통과한 효능 문구에만 따로 물어서, 원인을 진단해야 쓰는 약을 뺌 (JUDGE_CRITERIA 1장 기준 1)
#     규칙을 한 프롬프트에 모으지 않고 질문 하나로 분리 (작은 모델은 질문 하나에 판단 하나가 정확)
EXCLUDE_CONDITION = ("이 약의 효능은 세균·진균(곰팡이)·바이러스 감염, 옴·이 등 특정 원인으로 생긴 경우에만 쓰도록 "
                     "한정되어 있다 (원인을 모르는 일반인이 증상만 보고 고를 수 없는 약)")

# ⑤ D5 성분 계열 범주 + D4 복합제 우선순위 (앞에 있을수록 우선). 근거는 HANDOFF.md 4장.
CATEGORIES = ["스테로이드", "항생제", "항진균제", "비스테로이드 소염진통제", "헤파린류", "항히스타민제",
              "국소마취·진양·청량제", "피부보호·보습제", "기타"]
CATEGORY_DESC = (
    "범주 설명: 스테로이드=부신피질호르몬(히드로코르티손, 프레드니솔론, 베타메타손 등) / "
    "항생제=세균 감염 치료(후시드산, 무피로신, 겐타마이신, 네오마이신 등) / 항진균제=무좀 등 진균 치료 / "
    "비스테로이드 소염진통제=디클로페낙, 케토프로펜, 피록시캄, 살리실산메틸 등 / "
    "헤파린류=헤파린, 헤파리노이드 등 혈액순환 개선·멍 치료 / 항히스타민제=디펜히드라민, 클로르페니라민 등 / "
    "국소마취·진양·청량제=리도카인, 디부카인, 크로타미톤, 멘톨, 캄파 등 / "
    "피부보호·보습제=산화아연, 덱스판테놀, 알란토인, 우레아 등 / 기타=위에 해당하지 않음(생약, 소독제, 비타민 등)."
)
CLASSIFY_INSTRUCTION = ("다음은 피부에 바르거나 붙이는 외용제의 주성분이다. 각 성분을 아래 범주 중 하나로 분류하라.\n"
                        + CATEGORY_DESC)
ROUTE_INSTRUCTION = ("다음 [대상]은 먹는 약의 라벨이 '함께 쓰지 말라'거나 '주의하라'고 한 약물·성분·계열이다. "
                     "피부에 바르거나 붙이는 외용제의 성분 중 [대상]에 해당할 수 있는 성분이 속한 계열을 아래 범주에서 "
                     "모두 골라라. 조금이라도 해당할 가능성이 있으면 포함하고, 외용제 성분이 해당할 수 없으면 빈 목록을 "
                     "반환하라. 경고가 특정 약 이름(예: 와파린, 디곡신)이면 그 약이 든 외용제 계열만 고른다.\n"
                     "참고: 헤파린류는 항응고 작용이 있는 성분이고, 비스테로이드 소염진통제에는 살리실산 계열(살리실산메틸 등)도 "
                     "포함된다.\n" + CATEGORY_DESC)
# ⑥ 매칭 관계 판단 기준.
#  - 경고가 특정 성분을 가리키면 같은 성분일 때만, 계열을 가리키면 그 계열에 속할 때만 해당 (외부 리뷰 지적:
#    '나프록센' 경고에 디클로페낙이 매칭되는 과매칭이 있었음)
#  - D11(보수적, 팀 검토 필요): 경고가 투여 경로를 한정하지 않으면 먹는 약·바르는 약이라도 위 기준을 그대로 적용.
#    경고가 '전신 작용' 등으로 경로를 한정하면 그에 따름.
_ROUTE_POLICY = (
    " 판단 기준: (1) 경고가 특정 성분을 가리키면(예: '나프록센', '와파린') 같은 성분일 때만 해당한다. 염·에스테르처럼 "
    "같은 성분의 다른 형태는 같은 성분으로 본다. (2) 경고가 약물 계열을 가리키면(예: '비스테로이드성 소염진통제', "
    "'항응고제') 그 계열에 속할 때 해당한다. 괄호 안의 예시('와파린 등')는 계열을 설명하는 예시일 뿐이다. "
    "(3) 경고가 투여 경로를 한정하지 않았다면 먹는 약과 바르는 약처럼 경로가 달라도 위 기준을 그대로 적용한다. "
    "경고가 '전신 작용' 등으로 경로를 한정했다면 그에 따른다.")
REL_FWD = ("A(사용자가 복용 중인 먹는 약의 성분)를 복용하는 것이, B(외용제 라벨이 함께 쓰지 말라고 하거나 "
           "주의하라고 한 약물·성분·계열)를 함께 쓰는 것에 해당한다." + _ROUTE_POLICY)
# D11 대안(strict): 먹는 약 라벨의 병용 경고는 먹는 약끼리를 전제로 본다 → 역방향 매칭은 하지 않음.
#   외용제 라벨의 경고(정방향)는 적용하되, 경고가 바르는 약으로 한정되면 먹는 약은 해당하지 않음.
_ROUTE_POLICY_STRICT = (
    " 판단 기준: (1) 경고가 특정 성분을 가리키면(예: '나프록센', '와파린') 같은 성분일 때만 해당한다. 염·에스테르처럼 "
    "같은 성분의 다른 형태는 같은 성분으로 본다. (2) 경고가 약물 계열을 가리키면 그 계열에 속할 때 해당한다. 괄호 안의 "
    "예시는 계열을 설명하는 예시일 뿐이다. (3) 경고가 바르는 약(국소 적용 약물)으로 한정되어 있으면(예: '다른 국소 "
    "진통소염약물') 먹는 약은 해당하지 않는다. 경고가 경로를 한정하지 않았거나 먹는 약을 언급하면 해당한다.")
REL_FWD_STRICT = ("A(사용자가 복용 중인 먹는 약의 성분)를 복용하는 것이, B(외용제 라벨이 함께 쓰지 말라고 하거나 "
                  "주의하라고 한 약물·성분·계열)를 함께 쓰는 것에 해당한다." + _ROUTE_POLICY_STRICT)
ROUTE_POLICIES = ("inclusive", "strict")
REL_REV = ("B(피부에 바르거나 붙이는 외용제의 성분)를 쓰는 것이, A(복용 중인 약의 라벨이 함께 쓰지 말라고 하거나 "
           "주의하라고 한 약물·성분·계열)를 함께 쓰는 것에 해당한다." + _ROUTE_POLICY)


@dataclass
class QueryConfig:
    qid: str = "Q1"
    title: str = ""
    symptom: str = "피부가 붉어지고 가려운 증상(아토피 피부염과 비슷한 발적·가려움)"
    taking_product: str = "타이레놀정500밀리그람"       # 복용 중인 약 (제품명 앞부분 일치)
    topical_pattern: str = TOPICAL_PATTERN
    categories: list[str] = field(default_factory=lambda: list(CATEGORIES))
    prefilter: bool = True                               # ② 임베딩 사전필터 사용
    keep_ratio: float = KEEP_RATIO
    min_keep: int = MIN_KEEP
    hyde: bool = True                                    # ② 증상을 라벨 형식 문장으로도 바꿔서 함께 비교
    filter_batch: int = 1
    filter_prompt: str = "persona2"                      # ③ 조건 문장 (FILTER_PROMPTS). D13 (2026-11-28): persona2 = 대상 사용자 기준을 일반 규칙으로
    filter_exclude: bool = False                         # ③b 원인 한정 약 제외 단계 (통과한 문구에만 추가 질문)
    join_batch: int = 1                                  # 1 = 쌍별 예/아니오 (e4b 는 묶음 방식 오류가 큼)
    join_blocking: bool = True                           # ⑥ 역방향 매칭에서 계열로 후보 쌍 줄이기
    route_policy: str = "inclusive"                      # D11: inclusive(바르는 약도 해당, 현재) | strict(아래 설명)
    limit: int | None = None                             # 개발용: 후보 행 수 제한


def load_drugs() -> pd.DataFrame:
    return pd.read_csv(DATA, dtype=str).fillna("")


def split_ingredients(s: str) -> list[str]:
    return [x.strip() for x in s.split(",") if x.strip()]


# ⑥ 특정 성분 경고는 규칙으로: 경고 문구가 데이터에 실제로 있는 성분 이름 하나를 가리키면(예: '나프록센', '저용량 아스피린')
#    같은 성분(염·에스테르 등 형태 차이 무시)인지 문자열로 비교. 계열 경고(예: '비스테로이드성 소염진통제')만 LLM 이 판단.
#    이유: e4b 가 '특정 성분이면 같은 성분만'이라는 지시를 따르지 못해 '이부프로펜' 경고에 소염진통제 전부를 매칭했음 (외부 리뷰)
_SALT = r"(나트륨|칼륨|칼슘|마그네슘|염산염|황산염|말레산염|타르타르산염|수화물|디에틸아민|디에틸암모늄|에폴아민|이칼륨|아세테이트|" \
        r"발레레이트|프로피오네이트|발레로아세테이트|\(.*?\))"
_VOCAB: set[str] = set()


def ingredient_base(x: str) -> str:
    """염·에스테르·수화물 이름과 광학이성질체 접두어(l-, dl- 등)를 뗀 기본 성분 이름."""
    return re.sub(r"^(dl|DL|d|D|l|L|ㅣ)-", "", re.sub(_SALT, "", re.sub(r"\s+", "", x)))


def specific_ingredient(expr: str, drugs: pd.DataFrame) -> str | None:
    """경고 문구가 특정 성분 하나를 가리키면 그 성분의 기본 이름, 아니면 None."""
    if not _VOCAB:
        _VOCAB.update(b for s in drugs["ingredient"] for i in split_ingredients(s) if len(b := ingredient_base(i)) >= 3)
    e = re.sub(r"\(.*?\)", "", expr).strip()
    e = re.sub(r"^(다른|고용량의?|저용량의?|일부)\s*", "", e)
    e = re.sub(r"(을|를)?\s*포함하는.*$|\s*제제$|\s*등$", "", e).strip()
    b = ingredient_base(e)
    return b if b in _VOCAB else None


def same_ingredient(ing: str, base: str) -> bool:
    """기본 이름이 정확히 같을 때만 같은 성분. 부분 문자열로 비교하면 '슈도에페드린'과 '에페드린'을 같다고 봤음 (외부 리뷰)."""
    return ingredient_base(ing) == base


def find_product(drugs: pd.DataFrame, prefix: str) -> pd.DataFrame:
    hit = drugs[drugs["name"].str.startswith(prefix)]
    if hit.empty:
        raise ValueError(f"제품을 찾을 수 없음: {prefix}")
    return hit.head(1)


def label_style_query(symptom: str, llm: BaseLLM) -> str | None:
    """증상 → 라벨 형식 효능 문장 (HyDE: 찾을 문서처럼 질의를 다시 써서 임베딩 검색). 결과는 캐시."""
    cache = op.JsonCache(f"hyde_{op._safe(llm.name)}")
    k = op._key("h1", symptom)
    v = cache.get(k)
    op.log_cache("hyde", int(v is not None), int(v is None))
    if v is None:
        out = llm.complete_json(HYDE_SYS, HYDE_PROMPT.format(symptom=symptom),
                                {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
                                tag="hyde")
        v = (out or {}).get("text")
        if v:
            cache.set(k, v)
            cache.save()
    return v


def resolve_warnings(raw: list[dict] | None) -> list[dict] | None:
    """언급(mention)별 수준 → 약물별 수준 + 충돌 여부 (D3)."""
    if raw is None:
        return None
    out = []
    for it in raw:
        level, conflict = resolve_level(it.get("mentions", []))
        if level:
            out.append({"substance": it["substance"], "level": level, "conflict": conflict,
                        "mentions": it["mentions"]})
    return out


def _mention_summary(mentions: list[dict]) -> str:
    return " / ".join(f"{m['column']}={m['level']}" for m in mentions)


def run(cfg: QueryConfig, llm: BaseLLM, scheme: LabelScheme, extract_llm: BaseLLM | None = None,
        workers: int = 1, extract_workers: int = 4, embedder=None, stop_after: str | None = None,
        classify_llm: BaseLLM | None = None, extract_fallback: BaseLLM | None = None,
        route_llm: BaseLLM | None = None, filter_llm: BaseLLM | None = None,
        filter_workers: int | None = None) -> dict:
    """stop_after='filter' 이면 ③ 증상 판단까지만 하고 통과한 제품 표를 돌려줌 (추출 대상 목록 뽑기 등).

    extract_fallback: extract_llm 에 결과가 없는 제품(예: 캐시 전용 임시 결과에 없는 새 제품)을 대신 추출할 LLM.
    filter_llm: ③ 증상 판단에만 쓸 LLM (없으면 llm). filter_workers: ③ 동시 호출 수 (API 모델이면 크게, 없으면 workers).
    """
    extract_llm = extract_llm or llm
    classify_llm = classify_llm or llm
    route_llm = route_llm or classify_llm          # 경고 문구 → 해당 계열도 질의와 무관 → 1회 계산 쪽과 같은 LLM
    filter_llm = filter_llm or llm
    llms = list({id(m): m for m in [llm, filter_llm, extract_llm, classify_llm, route_llm]
                 + ([extract_fallback] if extract_fallback else [])}.values())
    start_snaps = {m.name: m.stats.snapshot() for m in llms}
    stages: list[dict] = []
    t_prev = [time.perf_counter()]
    snap_prev = [[m.stats.snapshot() for m in llms]]
    cache_prev = [op.cache_snapshot()]

    def stage(name, n_in, n_out, **extra):
        now = [m.stats.snapshot() for m in llms]
        d = [sum(c[i] - p[i] for c, p in zip(now, snap_prev[0])) for i in range(5)]
        t = time.perf_counter()
        c_now = op.cache_snapshot()
        cd = op.cache_delta(cache_prev[0], c_now)
        stages.append({"stage": name, "rows_in": n_in, "rows_out": n_out, "calls": d[0], "in_tok": d[1],
                       "out_tok": d[2], "usd": round(d[4], 4), "wall_sec": round(t - t_prev[0], 1),
                       # 서로 다른 항목(문구·라벨·성분·쌍) 단위: 캐시에서 가져온 수 / LLM 에 새로 물은 수 (연산자별은 cache)
                       "cache_reused": sum(v["reused"] for v in cd.values()),
                       "llm_asked": sum(v["asked"] for v in cd.values()), "cache": cd, **extra})
        snap_prev[0], t_prev[0], cache_prev[0] = now, t, c_now

    drugs = load_drugs()
    taking = find_product(drugs, cfg.taking_product)
    taking_ings = split_ingredients(taking.iloc[0]["ingredient"])
    tables: dict[str, pd.DataFrame] = {}

    # ① 외용제 후보 (값싼 결정적 사전필터)
    cand = op.keyword_filter(drugs, "usage", cfg.topical_pattern)
    cand = cand[cand["item_seq"] != taking.iloc[0]["item_seq"]]
    if cfg.limit:
        cand = cand.sample(n=min(cfg.limit, len(cand)), random_state=0)
    tables["1_candidates"] = cand[["item_seq", "name", "usage"]].copy()
    stage("① keyword_filter", len(drugs), len(cand))

    # ② 임베딩 사전필터 (LLM 없음)
    n, u_in = len(cand), int(cand["efficacy"].map(op._norm).nunique())
    queries = [cfg.symptom]
    if cfg.prefilter:
        from .embed import OllamaEmbedder
        embedder = embedder or OllamaEmbedder()
        if cfg.hyde:
            h = label_style_query(cfg.symptom, llm)
            queries += [h] if h else []
        cand, scored = op.embed_filter(cand, embedder, queries, "efficacy", cfg.keep_ratio, cfg.min_keep)
        tables["2_prefilter"] = scored[["item_seq", "name", "sim"]].assign(
            통과=scored["item_seq"].isin(set(cand["item_seq"])).map({True: "예", False: ""}))
    stage("② embed_filter", n, len(cand), queries=queries if cfg.prefilter else None, unique_texts_in=u_in,
          unique_texts_out=int(cand["efficacy"].map(op._norm).nunique()))

    # ③ 증상 적합성 (효능 문구 기준. 같은 문구는 한 번만 판단)
    n = len(cand)
    if cfg.filter_prompt not in FILTER_PROMPTS:
        raise ValueError(f"filter_prompt 는 {list(FILTER_PROMPTS)} 중 하나")
    fw = filter_workers or workers
    cand = op.sem_filter(cand, filter_llm, FILTER_PROMPTS[cfg.filter_prompt].format(symptom=cfg.symptom),
                         {"efficacy": "효능"}, batch_size=cfg.filter_batch, workers=fw)
    filter_failed = cand.attrs.get("failed", [])
    n_excluded, n_exclude_texts = 0, 0
    if cfg.filter_exclude and len(cand):
        ex = op.sem_filter(cand, filter_llm, EXCLUDE_CONDITION, {"efficacy": "효능"}, batch_size=cfg.filter_batch,
                           workers=fw, log_as="sem_filter_exclude")
        ex_ids = set(ex["item_seq"])          # 판단 실패한 문구는 빼지 않음 (놓침보다 남기는 쪽)
        tables["3b_excluded"] = cand.loc[cand["item_seq"].isin(ex_ids), ["item_seq", "name", "efficacy"]].copy()
        n_excluded, n_exclude_texts = len(ex_ids), int(ex["efficacy"].map(op._norm).nunique())
        cand = cand[~cand["item_seq"].isin(ex_ids)]
    tables["3_filtered"] = cand[["item_seq", "name", "efficacy"] + (["sim"] if "sim" in cand else [])].copy()
    if filter_failed:
        tables["3_failed"] = pd.DataFrame(filter_failed)
        print(f"  ⚠ 증상 판단 실패 {len(filter_failed)}개 제품 (결과에서 빠짐, 다시 실행하면 재시도): stage3_failed.csv")
    stage("③ sem_filter", n, len(cand), unique_texts=int(cand["efficacy"].map(op._norm).nunique()) if len(cand) else 0,
          excluded_products=n_excluded, excluded_texts=n_exclude_texts,
          failed=len(filter_failed))
    if stop_after == "filter":
        for s in stages:
            s.setdefault("note", "")
        return {"config": asdict(cfg), "llm": llm.name, "filter_llm": filter_llm.name, "filtered": cand, "taking": taking,
                "stage_tables": tables, "stages": stages, "stats": {llm.name: llm.stats.summary()}}

    # ④ 병용 경고 추출 (질의와 무관 → 캐시) + D3 수준 결정
    cand = op.sem_extract(cand, extract_llm, workers=extract_workers, fallback=extract_fallback)
    taking = op.sem_extract(taking, extract_llm, workers=1, fallback=extract_fallback, log_as="sem_extract_taking")
    cand["warnings"] = cand["warnings_raw"].map(resolve_warnings)
    taking_warns = resolve_warnings(taking.iloc[0]["warnings_raw"])
    if taking_warns is None:
        raise RuntimeError(f"복용약 라벨 추출 결과가 없음: {taking.iloc[0]['name']} "
                           f"(추출 LLM: {extract_llm.name}. 캐시 전용이면 먼저 추출 결과를 넣어야 함)")
    ext_rows = []
    for nm, ws in [(f"[복용약] {taking.iloc[0]['name']}", taking_warns)] + list(zip(cand["name"], cand["warnings"])):
        if ws is None:
            ext_rows.append({"제품명": nm, "약물": "(추출 결과 없음)", "수준": "", "충돌": "", "근거": ""})
        elif not ws:
            ext_rows.append({"제품명": nm, "약물": "(병용 경고 없음)", "수준": "", "충돌": "", "근거": ""})
        for w in ws or []:
            ext_rows.append({"제품명": nm, "약물": w["substance"], "수준": w["level"], "충돌": "예" if w["conflict"] else "",
                             "근거": " / ".join(f"{m['column']}={m['level']}「{m['evidence']}」" for m in w["mentions"])})
    tables["4_extracted"] = pd.DataFrame(ext_rows)
    n_fb = int((cand["extract_source"] == extract_fallback.name).sum()) if extract_fallback is not None else 0
    n_fail = int(cand["warnings_raw"].isna().sum())
    if n_fb:
        print(f"  ※ 추출 결과가 없던 {n_fb}개 제품은 {extract_fallback.name} 로 대신 추출함 (결과표 '추출 출처' 열)")
    if n_fail:
        print(f"  ⚠ 추출 결과가 없는 {n_fail}개 제품은 '확인불가' (새 제품이면 --extract-fallback 사용)")
    # 입력·출력 행 = 외용제(③ 통과) 행. 복용약 라벨 1행도 함께 추출하므로 따로 기록 (표에서 "외용제 N행 + 복용약 1행")
    stage("④ sem_extract", len(cand), len(cand), taking_label_rows=1, fallback_rows=n_fb, failed=n_fail,
          warnings_topical=int(sum(len(w or []) for w in cand["warnings"])), warnings_taking=len(taking_warns),
          products_with_warnings=int(sum(1 for w in cand["warnings"] if w)))

    # ⑤ 성분 계열 (성분 단위 분류 → D4 우선순위로 제품 대표 계열)
    cand_ings = sorted({i for s in cand["ingredient"] for i in split_ingredients(s)})
    cmap_all = op.sem_classify(cand_ings + taking_ings, classify_llm, cfg.categories, CLASSIFY_INSTRUCTION,
                               workers=workers, fallback=llm)
    cmap = {i: cmap_all[i] for i in cand_ings}
    pri = {c: i for i, c in enumerate(cfg.categories)}
    all_cats = [sorted({cmap.get(i, op.UNCLASSIFIED) for i in split_ingredients(s)}, key=lambda c: pri.get(c, len(pri)))
                for s in cand["ingredient"]]
    cand = cand.assign(category_all=all_cats, category=[c[0] if c else op.UNCLASSIFIED for c in all_cats])
    n_uncls = sum(1 for v in cmap.values() if v == op.UNCLASSIFIED)
    if n_uncls:
        print(f"  ⚠ 성분 {n_uncls}개 분류 실패('미분류') → 매칭 후보 줄이기에서 빼지 않고 모든 관련 경고와 비교")
    tables["5_ingredient_categories"] = pd.DataFrame(
        sorted(cmap.items(), key=lambda kv: (pri.get(kv[1], 99), kv[0])), columns=["성분", "계열"])
    stage("⑤ sem_classify", len(cand), len(cand), ingredients_topical=len(cand_ings),
          ingredients_taking=len(set(taking_ings) - set(cand_ings)))

    # ⑥ 양방향 의미 매칭. 성분에는 ⑤의 계열을 붙여서 줌 → 작은 모델이 약물 계열 지식 없이도 판단 가능
    tag = lambda i: f"{i} (계열: {cmap_all.get(i, op.UNCLASSIFIED)})"
    untag = {tag(i): i for i in cand_ings + taking_ings}
    ok = cand[cand["warnings"].notna()]
    cand_subs = sorted({w["substance"] for ws in ok["warnings"] for w in ws})
    tw = {w["substance"]: w for w in taking_warns}
    # 특정 성분 경고 → 규칙 (같은 성분인지 문자열 비교). 계열 경고 → LLM
    spec = {x: specific_ingredient(x, drugs) for x in set(cand_subs) | set(tw)}
    fwd_rule = [(i, b) for i in taking_ings for b in cand_subs if spec[b] and same_ingredient(i, spec[b])]
    rev_rule = [(a, i) for a in tw if spec[a] for i in cand_ings if same_ingredient(i, spec[a])]
    llm_subs = [b for b in cand_subs if not spec[b]]
    llm_warns = [a for a in tw if not spec[a]]
    tables["6_specific_rule"] = pd.DataFrame(
        [{"경고 문구": x, "출처": "복용약 라벨" if x in tw else "외용제 라벨", "가리키는 성분": spec[x]}
         for x in sorted(spec) if spec[x]], columns=["경고 문구", "출처", "가리키는 성분"])

    if cfg.route_policy not in ROUTE_POLICIES:
        raise ValueError(f"route_policy 는 {ROUTE_POLICIES} 중 하나")
    strict = cfg.route_policy == "strict"
    fwd, fwd_fail = op.sem_join([tag(i) for i in taking_ings], llm_subs, llm, REL_FWD_STRICT if strict else REL_FWD,
                                cfg.join_batch, workers, log_as="sem_join_fwd")
    full_pairs = len(tw) * len(cand_ings)
    if strict:
        # D11=strict: 먹는 약 라벨의 병용 경고는 바르는 약에 적용하지 않음 → 역방향 매칭 없음
        rev, rev_fail, rev_rule, rev_checked = [], [], [], 0
        tables["6_route"] = pd.DataFrame([{"복용약 라벨의 경고": a, "해당 가능 계열": "(D11=strict: 역방향 매칭 안 함)",
                                           "비교할 성분 수": 0} for a in tw])
    elif cfg.join_blocking:
        route = op.sem_route(llm_warns, route_llm, cfg.categories, ROUTE_INSTRUCTION, workers=workers, fallback=llm)
        keep = lambda a, b: (cmap.get(b) in route.get(a, [])) or (cmap.get(b) == op.UNCLASSIFIED and route.get(a))
        pairs = [(a, tag(b)) for a in llm_warns for b in cand_ings if keep(a, b)]
        rev, rev_fail = op.sem_join([], [], llm, REL_REV, workers=workers, pairs=pairs, log_as="sem_join_rev")
        tables["6_route"] = pd.DataFrame(
            [{"복용약 라벨의 경고": a, "해당 가능 계열": ", ".join(route.get(a, [])) or "(없음)",
              "비교할 성분 수": sum(1 for x, _ in pairs if x == a)} for a in llm_warns]
            + [{"복용약 라벨의 경고": a, "해당 가능 계열": f"(특정 성분 '{spec[a]}' → 규칙으로 비교)",
                "비교할 성분 수": len(cand_ings)} for a in tw if spec[a]])
        rev_checked = len(set(pairs))
    else:
        rev, rev_fail = op.sem_join(llm_warns, [tag(b) for b in cand_ings], llm, REL_REV, cfg.join_batch, workers,
                                    log_as="sem_join_rev")
        rev_checked = len(llm_warns) * len(cand_ings)
    fwd = [(untag.get(a, a), b) for a, b in fwd] + fwd_rule
    rev = [(a, untag.get(b, b)) for a, b in rev] + rev_rule
    fwd_subs = {b for _, b in fwd}
    # 판정에 실패한 쌍 → 해당 제품은 (이미 '금지'가 아니면) '확인불가'로 처리하기 위해 기록
    fail_subs = {b for _, b in fwd_fail}                       # 정방향: 외용제 라벨의 경고 표현
    fail_ings = {untag.get(b, b) for _, b in rev_fail}         # 역방향: 외용제 성분
    if fwd_fail or rev_fail:
        tables["6_failed_pairs"] = pd.DataFrame(
            [{"방향": "정방향", "A": untag.get(a, a), "B": b} for a, b in fwd_fail]
            + [{"방향": "역방향", "A": a, "B": untag.get(b, b)} for a, b in rev_fail])
        print(f"  ⚠ 매칭 판정 실패 {len(fwd_fail) + len(rev_fail)}쌍 → 관련 제품은 '확인불가' (다시 실행하면 재시도)")
    rev_map: dict[str, list[str]] = {}
    for a, b in rev:
        rev_map.setdefault(b, []).append(a)
    tables["6_join_size"] = pd.DataFrame([
        {"방향": "정방향", "A 개수": len(set(taking_ings)), "B 개수": len(cand_subs),
         "전체 쌍": len(set(taking_ings)) * len(cand_subs), "LLM이 판정한 쌍": len(set(taking_ings)) * len(llm_subs),
         "규칙으로 판정한 쌍": len(set(taking_ings)) * (len(cand_subs) - len(llm_subs)), "매칭된 쌍": len(fwd)},
        {"방향": "역방향", "A 개수": len(tw), "B 개수": len(cand_ings), "전체 쌍": full_pairs,
         "LLM이 판정한 쌍": rev_checked, "규칙으로 판정한 쌍": 0 if strict else (len(tw) - len(llm_warns)) * len(cand_ings),
         "매칭된 쌍": len(rev)}])
    tables["6_join_pairs"] = pd.DataFrame(
        [{"방향": "정방향 (A=복용약 성분, B=외용제 라벨의 경고 약물)", "A": a, "B": b} for a, b in fwd]
        + [{"방향": "역방향 (A=복용약 라벨의 경고 약물, B=외용제 성분)", "A": a, "B": b} for a, b in rev],
        columns=["방향", "A", "B"])
    stage("⑥ sem_join", len(cand), len(cand), pairs_full=len(cand_subs) * len(set(taking_ings)) + full_pairs,
          pairs_checked=len(llm_subs) * len(set(taking_ings)) + rev_checked, failed=len(fwd_fail) + len(rev_fail),
          rule_warnings=sum(1 for x in spec.values() if x), taking_warnings=len(tw), topical_warning_kinds=len(cand_subs),
          matched_fwd=len(fwd), matched_rev=len(rev))

    # ⑦ 판정 + 충돌 표시
    matched_col, verdict_col, conflict_col = [], [], []
    for _, r in cand.iterrows():
        if r["warnings"] is None:
            matched_col.append([]), verdict_col.append("확인불가"), conflict_col.append(False)
            continue
        m = [{"substance": w["substance"], "level": w["level"], "conflict": w["conflict"],
              "direction": "정방향(외용제 라벨)", "mentions": w["mentions"]}
             for w in r["warnings"] if w["substance"] in fwd_subs]
        for ing in split_ingredients(r["ingredient"]):
            for a in rev_map.get(ing, []):
                m.append({"substance": a, "level": tw[a]["level"], "conflict": tw[a]["conflict"],
                          "direction": f"역방향(복용약 라벨, 성분 {ing})", "mentions": tw[a]["mentions"]})
        matched_col.append(m)
        v = scheme.verdict([x["level"] for x in m])
        uncertain = (any(w["substance"] in fail_subs for w in r["warnings"])
                     or any(i in fail_ings for i in split_ingredients(r["ingredient"])))
        if uncertain and "금지" not in [x["level"] for x in m]:
            v = "확인불가"          # 판정 실패한 쌍이 있어서 더 강한 경고를 놓쳤을 수 있음 ('언급없음'으로 두지 않음)
        verdict_col.append(v)
        conflict_col.append(any(x["conflict"] for x in m))
    cand = cand.assign(matched=matched_col, verdict=verdict_col, verdict_conflict=conflict_col)

    conflicts = []
    for w in taking_warns:
        if w["conflict"]:
            hit = [r["name"] for _, r in cand.iterrows()
                   if any(x["substance"] == w["substance"] and x["direction"].startswith("역방향") for x in r["matched"])]
            conflicts.append({"구분": "복용약 라벨", "제품명": taking.iloc[0]["name"], "약물": w["substance"],
                              "적용 수준(보수적)": w["level"], "열별 수준": _mention_summary(w["mentions"]),
                              "근거": " / ".join(m["evidence"] for m in w["mentions"]),
                              "판정에 영향": f"예 ({len(hit)}개 제품)" if hit else "아니오"})
    for _, r in cand.iterrows():
        for w in r["warnings"] or []:
            if w["conflict"]:
                used = any(x["substance"] == w["substance"] and x["direction"].startswith("정방향") for x in r["matched"])
                conflicts.append({"구분": "외용제 라벨", "제품명": r["name"], "약물": w["substance"],
                                  "적용 수준(보수적)": w["level"], "열별 수준": _mention_summary(w["mentions"]),
                                  "근거": " / ".join(m["evidence"] for m in w["mentions"]),
                                  "판정에 영향": "예" if used else "아니오"})
    stage("⑦ verdict", len(cand), len(cand))

    # ⑧ 집계
    safe = cand[cand["verdict"] == scheme.safe_label]
    counts = op.group_count(safe, "category") if len(safe) else pd.DataFrame(columns=["category", "count"])
    crosstab = pd.crosstab(cand["category"], cand["verdict"]) if len(cand) else pd.DataFrame()
    stage("⑧ group_count", len(cand), len(counts))

    stats = {m.name: m.stats.summary_since(start_snaps[m.name]) for m in llms}   # 이 질의에서 쓴 만큼만
    return {"config": asdict(cfg), "scheme": asdict(scheme), "llm": llm.name, "filter_llm": filter_llm.name,
            "extract_llm": extract_llm.name,
            "classify_llm": f"{classify_llm.name} (없으면 {llm.name})",
            "taking": {"name": taking.iloc[0]["name"], "ingredients": taking_ings, "warnings": taking_warns},
            "table": cand, "counts": counts, "crosstab": crosstab, "conflicts": pd.DataFrame(conflicts),
            "ingredient_categories": cmap, "stage_tables": tables, "stages": stages, "stats": stats}
