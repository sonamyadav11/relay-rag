"""Send many requests at the running server at once and see how it copes.

    python http_load.py --n 40 --over-s 5                  # 40 people in 5 seconds, 70% ask one of two questions
    python http_load.py --n 40 --over-s 5 --hot-share 0    # all different questions (nothing to share)

Start the server first (python server.py ...). Every number printed comes from the responses and from /stats.
"""
import argparse
import csv
import json
import random
import threading
import time

import requests


def pct(v, p):
    v = sorted(v)
    return v[max(0, -(-p * len(v) // 100) - 1)] if v else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--over-s", type=float, default=5.0, help="all arrivals happen inside this many seconds")
    ap.add_argument("--patience-s", type=float, default=30.0)
    ap.add_argument("--hot-share", type=float, default=0.7)
    ap.add_argument("--hot-n", type=int, default=2)
    ap.add_argument("--questions", default="questions.json")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="http_load_results.csv")
    a = ap.parse_args()

    qs = [q["question"] for q in json.load(open(a.questions, encoding="utf-8"))]
    rng = random.Random(a.seed)
    picks = [qs[rng.randrange(min(a.hot_n, len(qs)))] if rng.random() < a.hot_share else qs[rng.randrange(len(qs))]
             for _ in range(a.n)]
    at = sorted(rng.uniform(0, a.over_s) for _ in range(a.n))
    rows, lock, t0 = [], threading.Lock(), time.perf_counter()

    def one(i):
        time.sleep(max(0, at[i] - (time.perf_counter() - t0)))
        s = time.perf_counter()
        try:
            r = requests.post(f"{a.url}/ask", json={"question": picks[i], "patience_s": a.patience_s}, timeout=a.patience_s + 10)
            j = r.json()
            row = {"i": i, "http": r.status_code, "status": j.get("status", j.get("error", "")),
                   "served_by": j.get("served_by", ""), "queue_wait_ms": j.get("queue_wait_ms", ""),
                   "retry_after": r.headers.get("Retry-After", ""), "total_s": round(time.perf_counter() - s, 2)}
        except Exception as e:                                    # noqa: BLE001
            row = {"i": i, "http": 0, "status": type(e).__name__, "served_by": "", "queue_wait_ms": "",
                   "retry_after": "", "total_s": round(time.perf_counter() - s, 2)}
        with lock:
            rows.append(row)

    ts = [threading.Thread(target=one, args=(i,)) for i in range(a.n)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    wall = time.perf_counter() - t0

    ok = [r for r in rows if r["http"] == 200]
    by = {}
    for r in rows:
        by[(r["http"], r["status"])] = by.get((r["http"], r["status"]), 0) + 1
    print(f"{a.n} requests arrived within {a.over_s:.0f}s; all finished in {wall:.1f}s")
    for (h, s), c in sorted(by.items()):
        print(f"  HTTP {h:<3} {s:<14} {c:>3}  ({c / a.n * 100:.0f}%)")
    served = {}
    for r in ok:
        served[r["served_by"]] = served.get(r["served_by"], 0) + 1
    print("  answered requests were served by:", served)
    if ok:
        tot = [r["total_s"] for r in ok]
        qw = [float(r["queue_wait_ms"]) / 1000 for r in ok if r["queue_wait_ms"] != ""]
        print(f"  time to answer (s): p50={pct(tot, 50):.1f} p95={pct(tot, 95):.1f} max={max(tot):.1f}")
        if qw:
            print(f"  waited in line (s): p50={pct(qw, 50):.1f} p95={pct(qw, 95):.1f}")
    told = [r for r in rows if r["http"] == 429]
    if told:
        quick = [r["total_s"] for r in told]
        print(f"  turned away (429): {len(told)}, told within p50={pct(quick, 50):.2f}s; Retry-After given: "
              f"{sorted({r['retry_after'] for r in told})}")
    try:
        print("  server /stats:", json.dumps(requests.get(f"{a.url}/stats", timeout=5).json()))
    except Exception as e:                                        # noqa: BLE001
        print("  could not read /stats:", e)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: r["i"]))
    print(f"every request saved to {a.out}")


if __name__ == "__main__":
    main()