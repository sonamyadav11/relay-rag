"""Hybrid search: BM25 (exact words) + a small local embedding model (meaning), fused by rank.

    bm25     the original search (unchanged)
    dense    meaning only: cosine similarity between the question and each chunk
    hybrid   both rankings combined with Reciprocal Rank Fusion:  score = sum over rankings of 1 / (60 + rank)
             RRF uses only positions, so there are no weights to tune on your own questions.

Runs on your machine. No Groq tokens are used, because the embedding model is local (first run downloads about 130 MB).

IMPORTANT, the refuse-or-answer gate stays lexical. A meaning search always returns *something*, even for a question the
papers do not answer. So `top_score` in the diagnostics is still the best BM25 score (0 when no chunk shares a single
question word), and `coverage` is still the share of question terms found in the retrieved text. Hybrid search therefore
cannot make the pipeline answer a question it used to refuse because nothing matched.
"""
import hashlib
import pathlib
import re

import numpy as np

from retrieval import Retriever, tokenize


class HashEmbedder:
    """Offline stand-in for TESTS ONLY: hashes words into a vector. It has no real notion of meaning."""
    name = "hash-256"
    dim = 256

    def embed(self, texts):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for r, t in enumerate(texts):
            for w in tokenize(t):
                out[r, int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1.0
        n = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(n, 1e-9)


class FastEmbedder:
    """Real embeddings through fastembed (ONNX, no PyTorch). BAAI/bge-small-en-v1.5, 384 numbers per text."""
    def __init__(self, model="BAAI/bge-small-en-v1.5"):
        from fastembed import TextEmbedding          # imported here so the rest of the project works without it
        self.name, self.model = model, TextEmbedding(model)

    def embed(self, texts):
        v = np.array(list(self.model.embed(list(texts))), dtype=np.float32)
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)


class HybridRetriever(Retriever):
    def __init__(self, papers, setting, mode="hybrid", embedder=None, cache_dir=".cache", rrf_k=60, pool=50):
        super().__init__(papers, setting)
        if mode not in ("bm25", "dense", "hybrid"):
            raise ValueError("mode must be bm25, dense or hybrid")
        self.mode, self.rrf_k, self.pool = mode, rrf_k, pool
        self.embedder = embedder
        self.matrix = None
        if mode != "bm25":
            self.embedder = embedder or FastEmbedder()
            self.matrix = self._chunk_vectors(pathlib.Path(cache_dir))

    def _chunk_vectors(self, cache_dir):
        """Embed every chunk once, and keep the result on disk (keyed by model + exact chunk texts)."""
        texts = [(c.header + ". " if c.header else "") + c.text for c in self.chunks]
        key = hashlib.sha1((self.embedder.name + "\n".join(texts)).encode()).hexdigest()[:16]
        f = cache_dir / f"emb_{key}.npy"
        if f.exists():
            return np.load(f)
        cache_dir.mkdir(parents=True, exist_ok=True)
        vecs = np.vstack([self.embedder.embed(texts[i:i + 64])
                          for i in range(0, len(self.chunks), 64)])
        np.save(f, vecs)
        return vecs

    def search(self, query, top_k=None):
        if self.mode == "bm25":
            return super().search(query, top_k)
        top_k = top_k or self.setting.top_k
        q = self.q_tokens(query)
        if not q:
            return [], {"coverage": 0.0, "top_score": 0.0, "q_terms": 0}

        bm = sorted(((self._bm25(q, i), i) for i in range(len(self.chunks))), reverse=True)
        bm = [(s, i) for s, i in bm if s > 0]
        sims = self.matrix @ self.embedder.embed([query])[0]
        dense = list(np.argsort(-sims)[: self.pool])

        fused = {}
        if self.mode == "hybrid":
            for rank, (_, i) in enumerate(bm[: self.pool]):
                fused[i] = fused.get(i, 0.0) + 1.0 / (self.rrf_k + rank + 1)
        for rank, i in enumerate(dense):
            fused[int(i)] = fused.get(int(i), 0.0) + 1.0 / (self.rrf_k + rank + 1)
        top = sorted(fused.items(), key=lambda kv: -kv[1])[:top_k]
        hits = [(s, self.chunks[i]) for i, s in top]

        seen = set()
        for _, c in hits:
            seen |= set(c.tokens)
        qset = set(q)
        diag = {"coverage": len(qset & seen) / len(qset),
                "top_score": bm[0][0] if bm else 0.0,          # lexical gate, see the module docstring
                "q_terms": len(qset)}
        return hits, diag