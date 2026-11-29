"""Sentence embeddings from the local LM Studio server, with a content-addressed cache.

Every vector is stored once as runs/shared_embedding_cache/<model>/<sha256(model + "\\n" + text)>.json together
with the exact text it embeds. Phase 04C runs OFFLINE by default: a text without a cached vector stops the
run instead of calling the server. Calls are made only when offline=False is chosen explicitly, and
`verify()` re-embeds a sample on the server to show that the cache holds that model's real output.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

EMBEDDINGS_URL = "http://localhost:1234/v1/embeddings"
MODELS_URL = "http://localhost:1234/v1/models"


def cache_key(model: str, text: str) -> str:
    return hashlib.sha256(f"{model}\n{text}".encode("utf-8")).hexdigest()


class EmbeddingCache:
    def __init__(self, root: Path, offline: bool = True, url: str = EMBEDDINGS_URL):
        self.root, self.offline, self.url = Path(root), offline, url

    def path(self, model: str, text: str) -> Path:
        return self.root / model / f"{cache_key(model, text)}.json"

    def _request(self, model: str, texts: list[str]) -> list[list[float]]:
        import requests
        r = requests.post(self.url, json={"model": model, "input": texts}, timeout=300)
        r.raise_for_status()
        data = sorted(r.json()["data"], key=lambda d: d["index"])
        if len(data) != len(texts):
            raise RuntimeError(f"server returned {len(data)} vectors for {len(texts)} texts")
        return [d["embedding"] for d in data]

    def embed(self, texts: list[str], model: str, batch: int = 16) -> np.ndarray:
        """(n, d) array of L2-normalised vectors, read from the cache (fetched only when offline=False)."""
        missing = sorted({t for t in texts if not self.path(model, t).exists()})
        if missing and self.offline:
            raise SystemExit(f"offline: {len(missing)} texts have no cached {model} vector, e.g. {missing[0]!r}")
        for i in range(0, len(missing), batch):
            chunk = missing[i:i + batch]
            for t, v in zip(chunk, self._request(model, chunk)):
                p = self.path(model, t)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(json.dumps({"model": model, "text": t, "embedding": v}))
        rows = []
        for t in texts:
            rec = json.loads(self.path(model, t).read_text())
            if rec["text"] != t or rec["model"] != model:
                raise SystemExit(f"cache record does not match its text: {t!r}")
            rows.append(rec["embedding"])
        X = np.array(rows, dtype=float)
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        return X

    def verify(self, texts: list[str], model: str) -> dict:
        """Re-embed `texts` on the server (bypassing the cache) and compare with the cached vectors."""
        fresh = np.array(self._request(model, texts), dtype=float)
        fresh /= np.linalg.norm(fresh, axis=1, keepdims=True)
        cached = self.embed(texts, model)
        diff = np.abs(fresh - cached).max(axis=1)
        return {"model": model, "texts": len(texts), "identical": int((diff == 0).sum()),
                "max_abs_difference": float(diff.max()), "cache_matches_server": bool(diff.max() < 1e-6)}


def server_models(url: str = MODELS_URL) -> list[str] | None:
    """Model IDs exposed by the local server, or None when it is not reachable (offline runs)."""
    try:
        import requests
        return sorted(m["id"] for m in requests.get(url, timeout=2).json()["data"])
    except Exception:
        return None


def matrix_digest(X: np.ndarray) -> str:
    """Identity of an embedding matrix: sha256 of its float64 bytes (row order matters)."""
    return hashlib.sha256(np.ascontiguousarray(X, dtype=np.float64).tobytes()).hexdigest()
