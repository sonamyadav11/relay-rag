"""Pick the slowest successful request of a scenario and split its time into waiting / working / retrying.

    python slow_request.py overload
    python slow_request.py overload --n 3
Reads load_timeline.jsonl (written by load_test.py). Copy the printout into section 4 of your report.
"""
import argparse
import json

ap = argparse.ArgumentParser()
ap.add_argument("scenario")
ap.add_argument("--n", type=int, default=1)
ap.add_argument("--file", default="load_timeline.jsonl")
a = ap.parse_args()

rows = [json.loads(l) for l in open(a.file, encoding="utf-8")]
rows = [r for r in rows if r["scenario"] == a.scenario and r["status"] == "ok"]
rows.sort(key=lambda r: -r["total_ms"])
if not rows:
    raise SystemExit("no ok requests for that scenario")
for r in rows[: a.n]:
    t = r["total_ms"]
    print(f"\nrequest {r['request_id']}  question {r['question']}  arrived at {r['arrive_s']} s  total {t:.0f} ms")
    for name, key in (("waiting in our queue (pacing)", "queue_wait_ms"), ("sleeping between retries", "retry_wait_ms"),
                      ("working (model + search + check)", "work_ms")):
        print(f"  {name:<34} {r[key]:>8} ms  {r[key] / t * 100:5.1f}%")
    print(f"  retries: {r['retries']}   degraded: {r['degraded']}")
    print("  steps inside the work:", ", ".join(f"{s['name']} {s['ms']} ms" for s in r["steps"]))
    print("  first token = total time, because the answer is held until the check passes (so ALL delay is before the first token)")
