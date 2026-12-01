"""Show the answers that were NOT graded correct in the most recent run, so you can check them by hand.

    python show_misses.py              # last 20 questions in answers_log.jsonl (= your latest run)
    python show_misses.py --last 40
    python show_misses.py --all        # also show the correct ones
"""
import argparse
import json

ap = argparse.ArgumentParser()
ap.add_argument("--file", default="answers_log.jsonl")
ap.add_argument("--last", type=int, default=20)
ap.add_argument("--all", action="store_true")
a = ap.parse_args()

rows = [json.loads(l) for l in open(a.file, encoding="utf-8") if l.strip()][-a.last:]
good = ("correct", "refused_correctly")
shown = 0
for r in rows:
    if not a.all and r["grade"] in good:
        continue
    shown += 1
    pages = ", ".join(f"{cid.split('#')[0][:4]}..#{cid.split('#')[1]}(p{pg})" for cid, pg in r.get("retrieved", []))
    print(f"\n[{r['id']}] {r['grade']}  (setting {r['setting']})")
    print("  question :", r["question"])
    print("  searched :", r.get("query", ""))
    print("  answer   :", (r["answer"] or "")[:350].replace("\n", " "))
    if r.get("draft") and r["draft"] != r["answer"]:
        print("  DRAFT before the verify step:", r["draft"][:350].replace("\n", " "))
    if r.get("reason"):
        print("  reason   :", r["reason"])
    print("  retrieved:", pages)
print(f"\n{shown} of the last {len(rows)} rows shown. Check each grade yourself; keyword grading is crude.")
