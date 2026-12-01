"""Build a tiny synthetic paper library for testing load behaviour WITHOUT the real papers.
Each question's words appear in the matching paper, so retrieval is never 'weak'. Answer quality cannot be
measured on this fixture; use the real papers (fetch_papers.py) for that.   python make_fixture.py [outdir]"""
import json
import pathlib
import random
import sys

out = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "fixture_papers") / "text"
out.mkdir(parents=True, exist_ok=True)
qs = json.load(open("questions.json", encoding="utf-8"))
rng = random.Random(3)
filler = "model sequence encoder layer training data token speech audio latency result table figure method".split()
titles = {"1706.03762v7": "Attention Is All You Need", "2410.00037v1": "Moshi: a speech-text foundation model for real-time dialogue",
          "2507.07955v2": "Dynamic Chunking for End-to-End Hierarchical Sequence Modeling"}
for pid, title in titles.items():
    pages = []
    mine = [q["question"] for q in qs if q.get("expected_paper") == pid] or [q["question"] for q in qs[:3]]
    for p in range(12):
        words = [rng.choice(filler) for _ in range(500)]
        for q in mine[p % len(mine)::max(1, len(mine))]:
            words[100:100] = q.split() * 2
        pages.append(" ".join(words))
    (out / f"{pid}.json").write_text(json.dumps({"paper_id": pid, "title": title, "pages": pages}), encoding="utf-8")
print("fixture written to", out)
