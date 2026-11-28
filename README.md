# PillQL

식약처 **e약은요** 의약품 정보(4,728건)에 semantic operator 파이프라인을 적용해,
"특정 약을 복용 중인 사람이 특정 증상에 쓸 수 있는 외용제를 **모두** 찾고, 그중 **병용 경고가 없는** 제품을 성분 계열별로 집계"하는 질의를 처리합니다. (BKMS1 과제3)

> 결과는 **라벨 문구를 기준으로 찾은 정보 검색 결과**이며 의학적 판단이 아닙니다.

---

## 1. 파이프라인

| 단계 | 연산자 | 종류 | 하는 일 |
|---|---|---|---|
| ① | keyword_filter | 결정적 | 사용법 열의 외용 표현(활용형 포함)으로 외용제 후보 추리기 |
| ② | embed_filter | 임베딩 (LLM 아님) | 증상 문장과 효능 문구의 유사도로 명백히 무관한 제품 제외 |
| ③ | sem_filter | semantic | 효능이 증상에 맞는가 (같은 효능 문구는 한 번만 판단) |
| ④ | **sem_extract** (새 연산자) | semantic | 주의사항 → 병용 경고 약물 + 열별 수준(금지/상의)·근거 원문. 질의와 무관하므로 **1회 계산 후 캐시** |
| ⑤ | sem_classify | semantic | 외용제 성분 → 계열. 질의와 무관하므로 **1회 계산 후 캐시**. 제품 대표 계열은 우선순위 규칙으로 |
| ⑥ | **sem_join** (새 연산자), sem_route | semantic | 복용약 ↔ 외용제 양방향 의미 매칭 (계열로 후보 쌍을 줄인 뒤 쌍별 예/아니오 판정) |
| ⑦ | verdict | 결정적 | 판정 (금지 / 상의 / 언급없음 / 확인불가) |
| ⑧ | group_count | 결정적 | "경고 없음" 제품을 계열별로 집계 |

LLM 호출이 실패하면 결과를 조용히 바꾸지 않고, 해당 제품을 **확인불가**로 표시하거나 실패 목록(`stage3_failed.csv`, `stage6_failed_pairs.csv`)에 남깁니다. 실패는 캐시하지 않으므로 다시 실행하면 재시도합니다.

---

## 2. 환경 설정

1. Python 3.11 이상
   ```bash
   pip install -r requirements.txt
   ```
2. [Ollama](https://ollama.com) 설치 후 로컬 모델 받기
   ```bash
   ollama pull gemma4:e4b     # 질의마다 도는 판단용 LLM
   ollama pull bge-m3         # ② 임베딩 사전필터용
   ```
3. API 키: 프로젝트 폴더에 `.env` 파일을 만들고 입력 (git에 올라가지 않음)
   ```
   OPENAI_API_KEY=sk-...          # ③ 증상 판단 기본 모델(gpt-6-luna). 없으면 로컬 e4b로 실행
   ANTHROPIC_API_KEY=sk-ant-...   # (선택) Claude 모델을 쓸 때만
   ```
   `pip install -r requirements.txt` 에 openai·anthropic SDK가 포함됨
4. 데이터 변환 (xlsx → csv)
   ```bash
   python3 scripts/xlsx_to_csv.py e약은요정보검색.xlsx data/drugs.csv
   ```

---

## 3. 실행

```bash
# 평가용 질의 Q1~Q3 + 발표 설명용 Q4 (pillql/queries.py)
python3 scripts/run_query.py

# 하나만 / 새 질의
python3 scripts/run_query.py -q Q2
python3 scripts/run_query.py --taking "타이레놀정500밀리그람" --symptom "벌레 물려서 가려움"

# 자연어 질문 한 문장
python3 scripts/ask.py "타이레놀 먹는 중인데 피부가 빨갛고 가려워요. 스테로이드 연고 발라도 되나요?"

# 결과 문서: 질문 → 입력 테이블 → 출력 테이블 → 답, 그다음 단계별 흐름·중간 표 / 실행끼리 비교
python3 scripts/show_tables.py data/runs/final/Q1 -o data/runs/final/Q1_tables.md
python3 scripts/compare_runs.py 기준=data/runs/baseline_filter 최적화=data/runs/final
```

주요 옵션 (`run_query.py`, `ask.py` 공통)

| 옵션 | 뜻 |
|---|---|
| `--filter-prompt persona2\|basic\|persona\|list` | ③ 조건 문장. 기본 `persona2`(대상 사용자 기준 규칙), `basic`은 "이 증상에 쓰일 수 있나"만 |
| `--scheme binary [--consult-safe]` | 판정을 이진(경고있음/경고없음)으로. `--consult-safe`면 "상의"를 경고없음으로 |
| `--no-prefilter`, `--keep-ratio 0.8` | ② 임베딩 사전필터 끄기 / 남길 비율 |
| `--no-blocking` | ⑥ 역방향 매칭에서 계열로 후보 쌍 줄이기 끄기 |
| `--route-policy inclusive\|strict` | D11 정책. inclusive(기본) = 바르는 약도 먹는 약 라벨의 계열 경고에 해당 / strict = 먹는 약 라벨의 병용 경고는 바르는 약에 적용하지 않음 |
| `--legacy-filter` | 구버전 외용제 필터(비교 실험용) |
| `--stop-after filter` | ③까지만 실행 |
| `--name 이름` | 결과 폴더 `data/runs/이름/` |

---

## 4. LLM 설정과 캐시 (중요)

| 단계 | 옵션 | 기본값 |
|---|---|---|
| ③ 증상 판단 (질의마다) | `--filter-llm`, `--filter-workers` | `openai:gpt-6-luna`, 동시 8개 (질의당 약 \$0.02. `.env`에 `OPENAI_API_KEY`가 없으면 경고 후 `--llm`으로 실행) |
| ②⑥ (질의마다) | `--llm` | `ollama:gemma4:e4b` |
| ④ 추출 (1회 계산) | `--extract-llm` | `cached:claude-opus-5-5-session` |
| ⑤ 성분 계열 (1회 계산) | `--classify-llm` | `cached:claude-opus-5-5-session` (없는 성분은 `--llm`이 대신) |

- `cached:...`는 **캐시 전용**입니다. API 키가 준비되기 전, Claude Code 세션에서 API와 같은 프롬프트로 만든 **임시 결과**가 `data/cache/`에 들어 있을 때만 동작합니다. 토큰·비용 기록이 없으므로 최종 평가 수치는 실제 API로 다시 측정해야 합니다.
- **캐시가 없는 환경이거나, 임시 결과에 없는 새 제품·새 복용약을 다룰 때:**
  ```bash
  # (a) 전부 로컬 모델로
  python3 scripts/run_query.py --extract-llm ollama:gemma4:e4b --classify-llm ollama:gemma4:e4b
  # (b) 실제 Claude API로 (.env 필요, 유료)
  python3 scripts/run_query.py --extract-llm claude:claude-opus-5-5 --classify-llm claude:claude-opus-5-5
  # (c) 임시 결과를 쓰되, 없는 제품만 로컬 모델로 대신 추출
  python3 scripts/run_query.py --extract-fallback ollama:gemma4:e4b
  ```
  `ask.py`는 기본으로 (c)처럼 동작하고, 대신 추출한 제품은 결과표의 `추출 출처` 열에 표시됩니다.
- 1회 계산을 미리 해두기 (Claude API): `python3 scripts/build_extract_cache.py --pilot 8` 로 비용을 확인한 뒤 `python3 scripts/build_extract_cache.py`
- 캐시 폴더는 `PILLQL_CACHE_DIR` 환경변수로 바꿀 수 있습니다. 질의당 비용을 빈 캐시에서 재려면:
  ```bash
  python3 scripts/cold_cache.py seed                                  # 1회 계산 결과만 담은 빈 캐시 준비
  PILLQL_CACHE_DIR=data/cache_cold python3 scripts/run_query.py -q Q1 --name cold_q1
  ```

---

## 5. 결과 파일 (`data/runs/<실행이름>/<질의>/`)

| 파일 | 내용 |
|---|---|
| `result.csv` | 제품별 판정표: 주성분, 대표/전체 계열, 판정, 충돌 여부, 판정 근거, 추출 출처 |
| `counts.csv` | "경고 없음" 제품의 계열별 개수 (질의의 최종 답) |
| `crosstab.csv` | 계열 × 판정 |
| `conflicts.csv` | 같은 라벨 안에서 수준이 엇갈린 경우 (보수적으로 강한 쪽 적용) |
| `stage*_*.csv` | 단계별 중간 표 (실패 목록 포함) |
| `table.json` | 근거 원문까지 포함한 전체 결과 |
| `run.json` | 설정, 단계별 호출 수·토큰·시간·비용, 이 질의에서 쓴 LLM 통계 |

---

## 6. 폴더 구조

```
pillql/          llm.py(LLM 연결·비용 기록) embed.py(임베딩) operators.py(연산자·캐시)
                 pipeline.py(8단계 파이프라인) labels.py(판정 체계) queries.py(평가 질의)
scripts/         run_query.py ask.py show_tables.py compare_runs.py calibrate_prefilter.py
                 build_extract_cache.py standin_extract.py cold_cache.py xlsx_to_csv.py
                 make_review_sheet.py evaluate.py
tests/           test_failure_handling.py (가짜 LLM 으로 실패 처리·질의별 통계·성분 비교·D11 옵션 확인, Ollama·API 불필요)
data/            drugs.csv, cache/(LLM 결과 캐시), runs/(실행 결과), standin/(임시 추출 작업 파일)
HANDOFF.md       팀 내부 인수인계 노트 (결정 사항, 실험 기록, 발표용 표현 가이드)
```

## 7. 베이스라인

```bash
python3 scripts/baselines.py rag    --llm openai:gpt-6-luna --name baseline_rag_luna          # RAG (k=5,10,20,40)
python3 scripts/baselines.py single --llm openai:gpt-6-luna --workers 8 --name baseline_single_luna  # 행마다 한 프롬프트
python3 scripts/judge_eval.py 파이프라인=data/runs/final_luna 단일=data/runs/baseline_single_luna RAG=data/runs/baseline_rag_luna
```

## 7-1. 정답 평가

```bash
python3 scripts/make_review_sheet.py --run data/runs/final --strict-run data/runs/final_d11_strict   # 검수 시트 + GUIDE.md
# (팀원이 data/review/*.csv 의 '검수_' 열을 채운 뒤)
python3 scripts/evaluate.py          # 표본층 가중치를 반영한 정밀도·재현율·판정 정확도 → data/review/eval_report.md
```

## 8. 테스트

```bash
python3 tests/test_failure_handling.py
```
