"""LLM 호출 실패가 결과를 조용히 바꾸지 않는지 확인 (Ollama·API 없이 가짜 LLM 으로 실행).

python3 tests/test_failure_handling.py
"""
import os
import sys
import tempfile
from pathlib import Path

os.environ["PILLQL_CACHE_DIR"] = tempfile.mkdtemp()          # 실제 캐시를 건드리지 않음
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pillql import operators as op  # noqa: E402
from pillql.labels import get_scheme  # noqa: E402
from pillql.llm import BaseLLM  # noqa: E402
from pillql.pipeline import QueryConfig, run  # noqa: E402


class FakeLLM(BaseLLM):
    def __init__(self, fail_tags=(), fail_every=0, name="fake:test"):
        super().__init__()
        self.name, self.fail_tags, self.fail_every, self.n = name, set(fail_tags), fail_every, 0

    def complete_json(self, system, user, schema, tag=""):
        self.n += 1
        if tag in self.fail_tags or (self.fail_every and self.n % self.fail_every == 0):
            self.stats.error()
            return None
        self.stats.record(1, 1, 0.0, tag)
        return {"sem_filter": {"pass": True},
                "sem_extract": {"items": [{"substance": "와파린", "mentions": [
                    {"column": "주의해야 할 약 또는 음식", "level": "상의", "evidence": "와파린"}]}]},
                "sem_classify": {"results": [{"id": i, "category": "기타"} for i in range(10)]},
                "sem_route": {"categories": ["기타"]},
                "sem_join": {"match": False}}.get(tag, {})


def check(name, cond):
    print(("  ✔ " if cond else "  ✘ ") + name)
    return cond


def main():
    ok = True
    cfg = QueryConfig(qid="T", limit=12, prefilter=False)

    print("1) 매칭 판정이 전부 실패하는 경우")
    res = run(cfg, FakeLLM(fail_tags={"sem_join"}), get_scheme())
    v = res["table"]["verdict"].value_counts().to_dict()
    ok &= check(f"'언급없음'이 하나도 없어야 함 → 판정 분포 {v}", "언급없음" not in v)
    ok &= check("모두 '확인불가'", set(v) == {"확인불가"})
    ok &= check("단계 기록에 실패 수가 남음", res["stages"][5]["failed"] > 0)

    print("2) 매칭 판정이 모두 성공(매칭 없음)하는 경우")
    res = run(cfg, FakeLLM(), get_scheme())
    v = res["table"]["verdict"].value_counts().to_dict()
    ok &= check(f"모두 '언급없음' → {v}", set(v) == {"언급없음"})

    print("3) 증상 판단이 실패하는 경우")
    llm = FakeLLM(fail_tags={"sem_filter"})
    df = op.keyword_filter(__import__("pillql.pipeline", fromlist=["load_drugs"]).load_drugs(), "usage", "바르").head(5)
    out = op.sem_filter(df, llm, "조건", {"efficacy": "효능"})
    ok &= check(f"실패한 행이 '탈락'과 구분돼 기록됨 (attrs['failed'] {len(out.attrs['failed'])}개)",
                len(out) == 0 and len(out.attrs["failed"]) == len(df.drop_duplicates("efficacy")) or len(out.attrs["failed"]) > 0)

    print("4) 한 실행에서 질의를 여러 개 돌려도 질의별 통계가 섞이지 않음")
    llm = FakeLLM(name="fake:stats")
    r1 = run(QueryConfig(qid="A", limit=12, prefilter=False, symptom="증상 A"), llm, get_scheme())
    r2 = run(QueryConfig(qid="B", limit=12, prefilter=False, symptom="증상 B"), llm, get_scheme())
    for r in (r1, r2):
        st, tot = r["stats"]["fake:stats"]["calls"], sum(x["calls"] for x in r["stages"])
        ok &= check(f"[{r['config']['qid']}] 저장된 통계 {st}회 == 단계별 호출 합계 {tot}회", st == tot and tot > 0)
    print("5) 대체 모델 없이 외용제 추출이 실패해도 중단되지 않음 (2차 리뷰)")
    class ExtractOnlyTaking(FakeLLM):           # 복용약 라벨(아세트아미노펜 언급)만 추출 성공, 외용제는 실패
        def complete_json(self, system, user, schema, tag=""):
            if tag == "sem_extract" and "아세트아미노펜" not in user:
                self.stats.error()
                return None
            return super().complete_json(system, user, schema, tag)
    try:
        r = run(cfg, ExtractOnlyTaking(name="fake:ext"), get_scheme())
        v = r["table"]["verdict"].value_counts().to_dict()
        ok &= check(f"중단 없이 끝나고 추출 실패 제품은 '확인불가' → {v}", set(v) == {"확인불가"})
    except Exception as e:
        ok &= check(f"중단됨: {type(e).__name__}: {e}", False)

    print("6) 성분 분류가 실패해도 blocking 에서 비교가 빠지지 않음 (2차 리뷰)")
    class ClassFail(FakeLLM):                   # 복용약 라벨에만 계열 경고, 분류는 실패, 비교하면 매칭됨
        def complete_json(self, system, user, schema, tag=""):
            if tag == "sem_extract":
                self.stats.record(1, 1, 0.0, tag)
                return {"items": [{"substance": "비스테로이드성 소염진통제", "mentions": [
                    {"column": "주의해야 할 약 또는 음식", "level": "금지", "evidence": "x"}]}]} if "메토트렉세이트" in user \
                    else {"items": []}
            if tag == "sem_route":
                self.stats.record(1, 1, 0.0, tag)
                return {"categories": ["비스테로이드 소염진통제"]}
            if tag == "sem_join":
                self.stats.record(1, 1, 0.0, tag)
                return {"match": True}
            return super().complete_json(system, user, schema, tag)
    bcfg = QueryConfig(qid="T", limit=12, prefilter=False, taking_product="부루펜정200밀리그램")
    r = run(bcfg, ClassFail(fail_tags={"sem_classify"}, name="fake:cls"), get_scheme())
    v = r["table"]["verdict"].value_counts().to_dict()
    ok &= check(f"분류 실패 성분도 비교됨 → '언급없음' 없이 금지 {v}", "언급없음" not in v)
    ok &= check("대표 계열이 '기타'가 아니라 '미분류'", set(r["table"]["category"]) == {op.UNCLASSIFIED})

    print("7) 특정 성분은 정확히 같을 때만 (2차 리뷰)")
    from pillql.pipeline import same_ingredient, ingredient_base
    ok &= check("슈도에페드린염산염 ≠ 에페드린", not same_ingredient("슈도에페드린염산염", ingredient_base("에페드린")))
    ok &= check("디클로페낙나트륨 = 디클로페낙", same_ingredient("디클로페낙나트륨", ingredient_base("디클로페낙")))

    print("8) D11=strict 이면 먹는 약 라벨의 경고(역방향)를 외용제에 적용하지 않음")
    r = run(QueryConfig(qid="T", limit=12, prefilter=False, taking_product="부루펜정200밀리그램", route_policy="strict"),
            ClassFail(name="fake:strict"), get_scheme())
    v = r["table"]["verdict"].value_counts().to_dict()
    ok &= check(f"역방향 경고만 있으면 strict 에서는 '언급없음' → {v}", set(v) == {"언급없음"})

    print("\n전체:", "통과" if ok else "실패")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
