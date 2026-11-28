"""로컬 임베딩 (Ollama /api/embed, 기본 bge-m3: 한국어 지원 다국어 모델).

- 텍스트마다 벡터를 한 번만 계산해 data/cache/emb_<모델>.npz 에 저장 → 제품 쪽은 사실상 1회 비용
- 반환 벡터는 정규화되어 있어 내적 = 코사인 유사도
"""
from __future__ import annotations

import hashlib
import os
import json
import time
import urllib.request
from pathlib import Path

import numpy as np

CACHE_DIR = Path(os.environ.get("PILLQL_CACHE_DIR") or Path(__file__).resolve().parents[1] / "data" / "cache")


class OllamaEmbedder:
    def __init__(self, model: str = "bge-m3", host: str = "http://localhost:11434"):
        self.model, self.host = model, host
        self.name = f"ollama:{model}"
        self.path = CACHE_DIR / f"emb_{model.replace(':', '_')}.npz"
        self.store: dict[str, np.ndarray] = {}
        if self.path.exists():
            z = np.load(self.path)
            self.store = dict(zip(z["keys"].tolist(), z["vecs"]))
        self.calls, self.seconds, self.new = 0, 0.0, 0

    @staticmethod
    def _k(text: str) -> str:
        return hashlib.sha1(text.encode()).hexdigest()[:20]

    def _request(self, texts: list[str]) -> list[list[float]]:
        req = urllib.request.Request(f"{self.host}/api/embed",
                                     data=json.dumps({"model": self.model, "input": texts}).encode(),
                                     headers={"Content-Type": "application/json"})
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=600) as r:
            out = json.loads(r.read())["embeddings"]
        self.calls += 1
        self.seconds += time.perf_counter() - t0
        return out

    def embed(self, texts: list[str], batch: int = 32) -> np.ndarray:
        keys = [self._k(t) for t in texts]
        missing = list({k: t for k, t in zip(keys, texts) if k not in self.store}.items())
        for i in range(0, len(missing), batch):
            chunk = missing[i:i + batch]
            for (k, _), v in zip(chunk, self._request([t for _, t in chunk])):
                v = np.asarray(v, dtype=np.float32)
                self.store[k] = v / (np.linalg.norm(v) + 1e-12)
                self.new += 1
        if self.new:
            self.save()
        return np.stack([self.store[k] for k in keys]) if keys else np.zeros((0, 1), dtype=np.float32)

    def save(self):
        ks = list(self.store)
        tmp = self.path.with_name(self.path.stem + ".tmp.npz")
        np.savez(tmp, keys=np.array(ks), vecs=np.stack([self.store[k] for k in ks]))
        tmp.replace(self.path)
        self.new = 0
