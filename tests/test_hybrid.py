import numpy as np

from hybrid import HashEmbedder, HybridRetriever
from retrieval import RetrievalSetting

PAPERS = [
    {"paper_id": "p1v1", "title": "Cats", "pages": ["cats purr softly and sleep all day on warm sofas " * 40]},
    {"paper_id": "p2v1", "title": "Rockets", "pages": ["rockets burn liquid fuel to reach orbit around the planet " * 40]},
]
S = RetrievalSetting(30, 5, 3, False, False)


def make(mode, tmp_path):
    return HybridRetriever(PAPERS, S, mode=mode, embedder=HashEmbedder(), cache_dir=str(tmp_path))


def test_modes_return_hits_from_the_right_paper(tmp_path):
    for mode in ("bm25", "dense", "hybrid"):
        hits, _ = make(mode, tmp_path).search("how do rockets reach orbit")
        assert hits and hits[0][1].paper_id == "p2v1", mode


def test_gate_stays_lexical_for_unanswerable_question(tmp_path):
    # no question word appears in the papers: dense still returns chunks, but top_score must be 0 so the pipeline refuses
    hits, diag = make("hybrid", tmp_path).search("quarterly revenue of the bakery")
    assert diag["top_score"] == 0 and diag["coverage"] < 0.5


def test_embeddings_are_cached_on_disk(tmp_path):
    make("dense", tmp_path)
    files = list(tmp_path.glob("emb_*.npy"))
    assert len(files) == 1
    again = make("dense", tmp_path)
    assert np.allclose(np.load(files[0]), again.matrix)


def test_hybrid_scores_are_rrf_and_sorted(tmp_path):
    hits, _ = make("hybrid", tmp_path).search("cats sleep on sofas")
    scores = [s for s, _ in hits]
    assert scores == sorted(scores, reverse=True) and all(0 < s <= 2 / 61 + 1e-9 for s in scores)