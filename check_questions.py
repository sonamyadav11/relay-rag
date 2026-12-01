"""Check a question file against the REAL paper text, before you trust any score from it.

    python check_questions.py questions_heldout.json

For every answerable question it checks that each expected keyword really appears in the expected paper's text.
For unanswerable questions with a "must_not_contain" list it checks those words do NOT appear in any paper.
Anything flagged must be fixed or deleted by you (read the paper). Do this ONCE, before you look at any results,
and never change a question after seeing how a search setting scored on it. That is what keeps the set held-out.
"""
import json
import sys

from retrieval import load_papers

path = sys.argv[1] if len(sys.argv) > 1 else "questions_heldout.json"
papers = {p["paper_id"]: " ".join(p["pages"]).lower() if isinstance(p["pages"][0], str) else
          " ".join(str(x) for x in p["pages"]).lower() for p in load_papers()}
bad = 0
for q in json.load(open(path, encoding="utf-8")):
    if q["answerable"]:
        text = next((t for pid, t in papers.items() if pid.startswith(q["expected_paper"])), None)
        if text is None:
            print(f"[{q['id']}] paper {q['expected_paper']} not found"); bad += 1; continue
        for kw in q["expected_keywords"]:
            if not any(alt.strip().lower() in text for alt in kw.split("|")):
                print(f"[{q['id']}] keyword '{kw}' is NOT in {q['expected_paper']}: fix or delete this question"); bad += 1
    for w in q.get("must_not_contain", []):
        hit = [pid for pid, t in papers.items() if w in t]
        if hit:
            print(f"[{q['id']}] '{w}' appears in {hit}: this question may be answerable, check it"); bad += 1
n = len(json.load(open(path, encoding="utf-8")))
print(f"\n{n} questions checked, {bad} problem(s)." + ("  All good." if not bad else "  Fix these first."))