"""질의당 비용을 '빈 캐시'에서 재기 위한 도우미.

seed : data/cache_cold/ 를 새로 만들고 '1회 준비 비용'에 해당하는 것만 넣음
       (④ 추출 결과 = materialized view, 제품 효능 문구 임베딩). 질의마다 드는 판단 결과는 비워 둠
merge: data/cache_cold/ 에서 새로 계산된 결과를 원래 캐시(data/cache/)에 합침

usage:
  python3 scripts/cold_cache.py seed
  PILLQL_CACHE_DIR=data/cache_cold python3 scripts/run_query.py --name final
  python3 scripts/cold_cache.py merge
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MAIN, COLD = ROOT / "data" / "cache", ROOT / "data" / "cache_cold"
SEED = ["sem_extract_cached_claude-opus-5-5-session.json", "sem_classify_cached_claude-opus-5-5-session.json",
        "sem_route_cached_claude-opus-5-5-session.json", "emb_bge-m3.npz"]


def seed():
    if COLD.exists():
        shutil.rmtree(COLD)
    COLD.mkdir(parents=True)
    for f in SEED:
        if (MAIN / f).exists():
            shutil.copy(MAIN / f, COLD / f)
    print(f"{COLD} 준비: {', '.join(f for f in SEED if (COLD / f).exists())}")


def merge():
    for f in COLD.glob("*.json"):
        dst = MAIN / f.name
        cur = json.loads(dst.read_text()) if dst.exists() else {}
        new = json.loads(f.read_text())
        added = len(set(new) - set(cur))
        dst.write_text(json.dumps({**cur, **new}, ensure_ascii=False, indent=1))
        print(f"{f.name}: +{added}")
    for f in COLD.glob("*.npz"):
        dst = MAIN / f.name
        a = dict(zip(*[np.load(f)[k] for k in ("keys", "vecs")])) if f.exists() else {}
        b = dict(zip(*[np.load(dst)[k] for k in ("keys", "vecs")])) if dst.exists() else {}
        m = {**b, **a}
        np.savez(dst, keys=np.array(list(m)), vecs=np.stack(list(m.values())))
        print(f"{f.name}: +{len(set(a) - set(b))}")


if __name__ == "__main__":
    {"seed": seed, "merge": merge}[sys.argv[1]]()
