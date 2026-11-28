너는 의약품 라벨 검색 시스템 평가에서 **두 번째 판정자**다. 이미 다른 모델(Claude)이 같은 항목을 판정해 두었고, 두 판정자의 일치율을 재서 정답의 신뢰도를 확인하려 한다. 그래서 **다른 판정 결과를 절대 보지 않고, 같은 기준으로 독립적으로** 판정해야 한다.

작업 폴더: `/Users/yoon/snu/BKMS1/PillQL`

## 읽어도 되는 파일 (이것만)
1. `data/review/JUDGE_CRITERIA.md` — 판정 기준. 가장 먼저 끝까지 읽기
2. `data/judge/xcheck/prompt_sym.txt`, `prompt_ver1.txt`, `prompt_ver2.txt` — 작업 지시 (영어. 입력·출력 파일 경로와 출력 형식이 적혀 있음)
3. `data/judge/xcheck/todo_sym.jsonl`, `todo_ver1.jsonl`, `todo_ver2.jsonl` — 판정할 입력
4. 네가 만드는 출력 파일

## 절대 읽지 말 것 (정답이나 시스템 결과가 들어 있어 판정이 오염됨)
- `data/judge/` 바로 아래의 모든 파일 (`*.json`, `out_*.jsonl`, `todo_*.jsonl`, `eval_report.md` 등) — `data/judge/xcheck/` 안의 위 파일만 예외
- `data/runs/`, `data/review/*.csv`, `data/cache/`, `data/standin/`, `HANDOFF.md`
- `data/judge/xcheck/disagreements.csv`, `agreement_report.md` (아직 없지만 생겨도 보지 말 것)
- `scripts/xcheck.py`의 `export`, `agree` 명령은 실행하지 말 것 (정답 파일을 읽음)

## 할 일
1. `JUDGE_CRITERIA.md`를 읽는다.
2. `prompt_sym.txt` → `prompt_ver1.txt` → `prompt_ver2.txt` 순서로 지시를 그대로 따른다.
   - 지시에 "Write tool"이라고 적혀 있어도 도구 이름은 신경 쓰지 말고 평소 방식대로 파일을 쓰면 된다.
   - 출력은 입력 한 줄당 한 줄, **같은 순서**, 각 줄은 올바른 JSON. 출력 파일 경로는 각 지시 파일에 적혀 있다 (`data/judge/xcheck/out_sym.jsonl`, `out_ver1.jsonl`, `out_ver2.jsonl`).
3. **판정은 반드시 네가 직접 문장을 읽고 한다.** 키워드·정규식 같은 규칙으로 자동 판정하는 스크립트를 만들지 말 것. 스크립트는 파일을 나눠 쓰거나 합치는 용도로만 쓴다. 입력이 길면 여러 번에 나눠 처리해도 되지만, 최종 출력 파일에는 모든 줄이 순서대로 있어야 한다.
4. 각 줄은 서로 독립적으로 판단한다. 기준이 애매한 경우는 기준 문서의 대상 사용자(지금 약사·의사와 상담할 수 없는 일반인) 관점으로 판단하고, 출력 형식에 있는 `note`/`why` 칸에 짧은 한국어 이유를 남긴다.
5. `data/judge/xcheck/judge_model.txt`에 네가 실행 중인 모델 이름과 버전을 한 줄로 적는다 (모르면 "Codex, 모델 버전 모름").
6. `python3 scripts/xcheck.py check`를 실행해서 "전체 형식 OK"가 나올 때까지 형식만 고친다. (이 명령은 정답을 읽지 않는다. 형식 문제를 고칠 때 판정 내용을 바꾸지는 말 것)

## 하지 말 것
- 위에 적은 출력 파일과 `judge_model.txt` 외의 파일을 만들거나 고치지 말 것 (코드, 문서, 다른 데이터 모두)
- git 명령, 패키지 설치, 네트워크 사용 금지

## 끝나면
아래만 답한다:
- 파일별 처리한 줄 수
- `out_sym.jsonl`: 질의(Q1~Q4)별 예/아니오 개수
- `out_ver1.jsonl` + `out_ver2.jsonl`: 복용약(A/B/C)별 t, o 값의 금지/상의/언급없음 개수
- 판단이 특히 애매했던 항목이 있었다면 id와 한 줄 이유 (최대 5개)
