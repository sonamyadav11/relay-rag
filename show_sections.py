"""Show the sections found in your REAL papers, so you can check the heading detection before trusting it.

    python show_sections.py                 # all papers
    python show_sections.py --words 5       # also print the first 5 words of each section

Look for: real headings that are missing (then one section is suspiciously long), and lines that are not headings
(table rows, figure text) shown as tiny sections. The detection is a heuristic, so read this once.
"""
import argparse

from retrieval import load_papers
from sections import split_sections

ap = argparse.ArgumentParser()
ap.add_argument("--text-dir", default=None)
ap.add_argument("--words", type=int, default=0)
ap.add_argument("--junk", action="store_true", help="list the chunks the junk filter would drop")
a = ap.parse_args()

for p in (load_papers(a.text_dir) if a.text_dir else load_papers()):
    secs = split_sections(p)
    total = sum(len(s["words"]) for s in secs)
    print(f"\n=== {p['paper_id']}  {p['title']}  ({len(secs)} sections, {total} words)")
    for s in secs:
        n = len(s["words"])
        flag = "  <- very long: a heading may be missing" if n > 2500 else "  <- tiny: maybe not a heading" if n < 40 else ""
        peek = f"   | {' '.join(s['words'][:a.words])}" if a.words else ""
        print(f"  p{s['pages'][0]:<3} {n:>5} words  {s['label']}{flag}{peek}")

if a.junk:
    from retrieval import RetrievalSetting, is_junk, make_chunks
    papers = load_papers(a.text_dir) if a.text_dir else load_papers()
    keep = make_chunks(papers, RetrievalSetting(180, 30, 5))
    drop = [c for c in keep if is_junk(c.text.split())]
    print(f"\n{len(drop)} of {len(keep)} chunks are mostly numbers and would be dropped:")
    for c in drop:
        print(f"  {c.chunk_id:<18} p{c.page:<3} {' '.join(c.text.split()[:14])} ...")