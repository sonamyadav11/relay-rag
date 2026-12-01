"""Every v2 number, computed from results_v2.csv (so it is recomputable), with 95% confidence intervals.

    python v2_report.py                           # prints and writes RESULTS_V2.md
    python v2_report.py --price-in 0.80 --price-out 4.00

How to read it:
  * success % has a Wilson 95% interval. If two intervals overlap, do NOT claim one is better.
  * 'told within' = median time until the person learned the outcome when it was NOT an answer
    (a refusal after waiting 60 s and an instant 'we're at capacity' are both 'told'; only one wastes a minute).
  * 'person-seconds waited for nothing' = total time spent by requests that ended without an answer, per 100 requests.
  * tokens and cost are per ANSWER (all model spend divided by answered requests), so a cache hit counts as 0 tokens
    and a variant that answers more people is not flattered by the people it turned away.
  * 'weaker answers' = answers produced in the cheaper degraded mode (3 pieces, no rewrite).
"""
import argparse
import collections
import csv
import json
import math
import os

PRICE_IN, PRICE_OUT = 0.80, 4.00      # USD per 1M tokens (Groq pricing page, qwen3.8-27b, 13 Nov 2026)

SECTIONS = [
    ("Provider silently lowers the per-minute limit (adaptive limiter)", ["lh_v1", "lh_adaptive"]),
    ("Incident burst: 30 people in 10 s, 70% ask one of two questions", ["bi_v1", "bi_coalesce", "bi_cache_coalesce", "bi_admission", "bi_all"]),
    ("Control: 20 people, 20 DIFFERENT questions (nothing to share)", ["u20_v1", "u20_cache_coalesce", "u20_admission"]),
    ("How repetitive must traffic be? (share asking a hot question)", ["h30_v1", "h30_cache_coalesce", "bi_v1", "bi_cache_coalesce", "h90_v1", "h90_cache_coalesce"]),
]
LABELS = {"lh_v1": "v1 (fixed pacing)", "lh_adaptive": "adaptive limiter", "bi_v1": "v1", "bi_coalesce": "+ coalescing",
          "bi_cache_coalesce": "+ cache + coalescing", "bi_admission": "admission control only",
          "bi_all": "everything on", "u20_v1": "v1", "u20_cache_coalesce": "cache + coalescing",
          "u20_admission": "admission control only", "h30_v1": "30% hot: v1", "h30_cache_coalesce": "30% hot: cache + coalescing",
          "h90_v1": "90% hot: v1", "h90_cache_coalesce": "90% hot: cache + coalescing"}
LABELS["bi_v1"], LABELS["bi_cache_coalesce"] = "70% hot: v1", "70% hot: cache + coalescing"


def pct(vals, p):
    v = sorted(vals)
    return v[max(0, math.ceil(p / 100 * len(v)) - 1)] if v else None


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h) * 100, min(1.0, c + h) * 100)


def stat429(path):
    out = collections.defaultdict(lambda: [0, 0])
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            j = json.loads(line)
            s = j["stand_in_stats"]
            out[j["scenario"]][0] += s.get("429", 0)
            out[j["scenario"]][1] += s.get("requests", 0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="results_v2.csv")
    ap.add_argument("--stats", default="stand_in_stats_v2.jsonl")
    ap.add_argument("--price-in", type=float, default=PRICE_IN)
    ap.add_argument("--price-out", type=float, default=PRICE_OUT)
    ap.add_argument("--out", default="RESULTS_V2.md")
    a = ap.parse_args()
    rows = collections.defaultdict(list)
    with open(a.file, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows[r["scenario"]].append(r)
    s429 = stat429(a.stats)
    per_seed = {"bi_": 30, "u20_": 20, "h30_": 30, "h90_": 30}
    for n, rs in rows.items():
        for pre, k in per_seed.items():
            if n.startswith(pre) and len(rs) % k != 0:
                print(f"WARNING: {n} has {len(rs)} rows, not a multiple of {k}. results_v2.csv probably mixes two runs; "
                      "delete it and stand_in_stats_v2.jsonl and run run_v2.py once more.")
    lines = ["# v2 results (all numbers computed from results_v2.csv)", ""]
    for title, names in SECTIONS:
        lines += [f"## {title}", "",
                  "| Variant | Requests | Success % (95% CI) | Total time p50 / p95 of answered (ms) | Told within (median, ms, unanswered) "
                  "| Person-seconds waited for nothing per 100 requests | Tokens per answer | Cost per 1,000 answers | "
                  "Served by cache / coalescing | Weaker answers | Provider 429s |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for n in names:
            rs = rows.get(n)
            if not rs:
                lines.append(f"| {LABELS.get(n, n)} | no rows | | | | | | | | | |")
                continue
            N = len(rs)
            ok = [r for r in rs if r["status"] == "ok"]
            bad = [r for r in rs if r["status"] != "ok"]
            lo, hi = wilson(len(ok), N)
            tt = [float(r["total_ms"]) for r in ok]
            told = [float(r["total_ms"]) for r in bad]
            wasted = sum(told) / 1000 / N * 100
            tin = sum(float(r["tokens_in"] or 0) for r in rs)
            tout = sum(float(r["tokens_out"] or 0) for r in rs)
            cost = (tin * a.price_in + tout * a.price_out) / 1e6 / max(1, len(ok)) * 1000
            weaker = sum(1 for r in ok if "_degraded" in r["retrieval_setting"])
            shared = sum(1 for r in ok if r["retrieval_setting"].endswith(("_cache", "_coalesced")))
            c, q = s429.get(n, (None, None))
            lines.append(
                f"| {LABELS.get(n, n)} | {N} | {len(ok) / N * 100:.1f} ({lo:.1f} to {hi:.1f}) | "
                f"{pct(tt, 50) or 0:.0f} / {pct(tt, 95) or 0:.0f} | {(pct(told, 50) if told else 0):.0f} | {wasted:.0f} | "
                f"{(tin + tout) / max(1, len(ok)):.0f} | ${cost:.2f} | {shared} of {len(ok)} | {weaker} of {len(ok)} | "
                f"{c if c is not None else 'not recorded'} |")
        lines.append("")
    text = "\n".join(lines)
    print(text)
    open(a.out, "w", encoding="utf-8").write(text + "\n")
    print(f"(saved to {a.out})")


if __name__ == "__main__":
    main()