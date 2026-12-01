"""See what retrieval fetched for a question, and where a phrase you know is in the papers ranks.

    python show_retrieval.py "What latency does Moshi report, in theory and in practice?" --find 200
    python show_retrieval.py "..." --find "200 ms" --chunk 120 --k 8
"""
import argparse

from retrieval import RetrievalSetting, Retriever, load_papers, tokenize

ap = argparse.ArgumentParser()
ap.add_argument("question")
ap.add_argument("--find", default=None, help="text you expect the right passage to contain")
ap.add_argument("--chunk", type=int, default=180)
ap.add_argument("--overlap", type=int, default=30)
ap.add_argument("--k", type=int, default=5)
ap.add_argument("--rerank", action="store_true")
ap.add_argument("--stem", action="store_true")
ap.add_argument("--text-dir", default=None)
a = ap.parse_args()

setting = RetrievalSetting(a.chunk, a.overlap, a.k, a.rerank, a.stem)
r = Retriever(load_papers(a.text_dir) if a.text_dir else load_papers(), setting)
hits, diag = r.search(a.question)
print(f"setting {setting.name}: {len(r.chunks)} chunks in total | coverage={diag['coverage']:.2f}\n")
print("FETCHED:")
for rank, (score, c) in enumerate(hits, 1):
    flag = "  <-- contains your text" if a.find and a.find.lower() in c.text.lower() else ""
    print(f"  {rank}. {c.chunk_id:<18} p{c.page:<3} score={score:6.2f}{flag}")
    print(f"     {c.text[:110]}...")

if a.find:
    q = r.q_tokens(a.question)
    ranked = sorted(((r._bm25(q, i), i) for i in range(len(r.chunks))), reverse=True)
    print(f"\nWHERE '{a.find}' APPEARS (rank by search score among all {len(r.chunks)} chunks; you fetch the top {a.k}):")
    shown = 0
    for rank, (score, i) in enumerate(ranked, 1):
        c = r.chunks[i]
        pos = c.text.lower().find(a.find.lower())
        if pos >= 0:
            snippet = c.text[max(0, pos - 70): pos + 70].replace("\n", " ")
            print(f"  rank {rank:>4} | {c.chunk_id:<18} p{c.page:<3} | ...{snippet}...")
            shown += 1
            if shown >= 10:
                break
    if shown == 0:
        print("  not found in any chunk (check the spelling, or the PDF text extraction)")
