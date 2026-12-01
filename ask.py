"""Ask the library a question.
    python ask.py "Why does the Transformer scale dot products by sqrt(d_k)?"
    python ask.py --fake "..."        # offline plumbing test, no API key needed
    python ask.py --chunk 180 --k 5 --rerank "..."
"""
import argparse

from llm import FakeLLM, GroqClient
from agent import AgentPipeline
from pipeline import Config, Pipeline
from hybrid import HybridRetriever
from retrieval import RetrievalSetting, load_papers

ap = argparse.ArgumentParser()
ap.add_argument("question")
ap.add_argument("--fake", action="store_true")
ap.add_argument("--chunk", type=int, default=180)
ap.add_argument("--overlap", type=int, default=30)
ap.add_argument("--k", type=int, default=5)
ap.add_argument("--rerank", action="store_true")
ap.add_argument("--stem", action="store_true")
ap.add_argument("--query-mode", choices=["question", "rewrite", "both"], default="both")
ap.add_argument("--text-dir", default=None)
ap.add_argument("--search", choices=["bm25", "dense", "hybrid"], default="bm25", help="hybrid = keywords + meaning (needs fastembed)")
ap.add_argument("--sections", action="store_true", help="section-aware chunks")
ap.add_argument("--header", action="store_true", help="title + section header on every chunk (search only)")
ap.add_argument("--paper-boost", type=float, default=0.0, help="boost chunks of the paper named in the question, e.g. 0.5")
ap.add_argument("--drop-junk", action="store_true", help="leave out number-only chunks")
ap.add_argument("--agent", action="store_true", help="multi-part questions: plan, search each part, merge")
a = ap.parse_args()

setting = RetrievalSetting(a.chunk, a.overlap, a.k, a.rerank, a.stem, a.sections, a.header, a.paper_boost, a.drop_junk)
papers = load_papers(a.text_dir) if a.text_dir else load_papers()
Pipe = AgentPipeline if a.agent else Pipeline
pipe = Pipe(HybridRetriever(papers, setting, mode=a.search), FakeLLM() if a.fake else GroqClient(), Config(query_mode=a.query_mode))
res = pipe.run(a.question, on_token=None)

print(f"[{res.status}] {res.answer}")
for cid, page, title in res.citations:
    print(f"  source: {title} | page {page} | {cid}")
print("  searched for:", res.query)
print("  retrieved   :", ", ".join(f"{cid}(p{pg})" for cid, pg in res.retrieved))
if res.refusal_reason:
    print("  reason:", res.refusal_reason)
if res.draft and res.status == "refused":
    print("  draft the model wrote (rejected):", res.draft)
print(f"  first_token={res.first_token_ms:.0f}ms total={res.total_ms:.0f}ms "
      f"tokens_in={res.tokens_in} tokens_out={res.tokens_out} llm_calls={res.llm_calls}")
for s in res.steps:
    print(f"    {s['name']:<18}{s['ms']:8.1f} ms")