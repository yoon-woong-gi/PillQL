"""여러 실행 결과의 단계별 비용·결과를 한 표로 비교 (R4 최적화 전후 표용).

usage:
    python3 scripts/compare_runs.py 기준=data/runs/baseline_filter 최적화=data/runs/final [-o 비교.md]
첫 번째 실행을 기준으로, 나머지 실행의 ③ 통과 제품 재현율(기준 통과 제품 중 몇 %를 찾았나)도 계산.
"""
import argparse
import json
from pathlib import Path

import pandas as pd


def load(d: Path, qid: str):
    f = d / qid / "run.json"
    if not f.exists():
        return None, None
    run = json.loads(f.read_text())
    p = d / qid / "stage3_filtered.csv"
    passed = set(pd.read_csv(p, dtype=str)["item_seq"]) if p.exists() else None
    return run, passed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="이름=경로")
    ap.add_argument("-o", "--out")
    a = ap.parse_args()
    runs = [(x.split("=", 1)[0], Path(x.split("=", 1)[1])) for x in a.runs]
    lines = []
    for qid in ["Q1", "Q2", "Q3", "Q4", "custom", "ask"]:
        loaded = [(n, *load(d, qid)) for n, d in runs]
        if all(r is None for _, r, _ in loaded):
            continue
        base_pass = loaded[0][2]
        lines.append(f"\n### {qid}\n")
        lines.append("| 실행 | 단계 | 입력 행 | 출력 행 | LLM 호출 | 시간(초) | 비고 |")
        lines.append("|---|---|---|---|---|---|---|")
        for n, run, passed in loaded:
            if run is None:
                continue
            for s in run["stages"]:
                note = []
                if s.get("unique_texts_in") is not None and s.get("queries"):
                    note.append(f"효능 문구 {s['unique_texts_in']}→{s.get('unique_texts_out')}")
                if s.get("unique_texts") is not None:
                    note.append(f"통과 문구 {s['unique_texts']}")
                if s.get("pairs_full") is not None:
                    note.append(f"쌍 {s['pairs_full']}→판정 {s['pairs_checked']}")
                if s["stage"].startswith("③") and passed is not None and base_pass and n != loaded[0][0]:
                    note.append(f"기준 대비 재현율 {len(passed & base_pass) / len(base_pass):.1%}")
                lines.append(f"| {n} | {s['stage']} | {s['rows_in']} | {s['rows_out']} | {s['calls']} | {s['wall_sec']} | "
                             f"{', '.join(note)} |")
            tot = run["stages"]
            lines.append(f"| {n} | **합계** | | | **{sum(s['calls'] for s in tot)}** | "
                         f"**{sum(s['wall_sec'] for s in tot):.0f}** | |")
    text = "\n".join(lines)
    if a.out:
        Path(a.out).write_text(text)
        print(f"saved → {a.out}")
    print(text)


if __name__ == "__main__":
    main()
