"""Fit the stand-in's latency and answer-length from YOUR real measurements in results.csv.

    python calibrate_stand_in.py                       # uses scenarios t3_k5, t3_k3, t3_k5_stem
    python calibrate_stand_in.py --scenarios t3_k5,t3_k3

Uses rows that are source=real, status=ok, retries=0, with a model call (tokens_in > 0). With one model call per
request, total_ms is (almost) the model's time. The time to first token and the decode speed were NOT logged
separately, so we assume a decode speed (8 ms per output token) and put the rest into time-to-first-token.
Writes stand_in_config.json, with a plain list of what was measured and what is assumed.
"""
import argparse
import csv
import json
import math
import statistics as st

ap = argparse.ArgumentParser()
ap.add_argument("--file", default="results.csv")
ap.add_argument("--scenarios", default="t3_k5,t3_k3,t3_k5_stem")
ap.add_argument("--ms-per-token", type=float, default=8.0)
ap.add_argument("--out", default="stand_in_config.json")
a = ap.parse_args()

wanted = set(a.scenarios.split(","))
rows = [r for r in csv.DictReader(open(a.file, newline="", encoding="utf-8"))
        if r["scenario"] in wanted and r["source"] == "real" and r["status"] == "ok"
        and int(r["retries"] or 0) == 0 and int(r["tokens_in"] or 0) > 0]
if len(rows) < 10:
    raise SystemExit(f"only {len(rows)} usable real rows in {a.file} for scenarios {sorted(wanted)}")

total = [float(r["total_ms"]) for r in rows]
outs = [int(r["tokens_out"]) for r in rows if int(r["tokens_out"]) > 6]     # real answers, not the ~6-token refusals
mean_out = st.mean(outs)
ttft = [max(50.0, t - a.ms_per_token * int(r["tokens_out"])) for t, r in zip(total, rows)]
cfg = {"ttft_median_ms": round(st.median(ttft), 1), "ttft_sigma": round(st.pstdev([math.log(x) for x in ttft]), 3),
       "ms_per_out_token": a.ms_per_token, "out_median_tokens": round(st.median(outs), 1),
       "out_sigma": round(st.pstdev([math.log(x) for x in outs]), 3)}
srt = sorted(total)
note = {"rows_used": len(rows), "scenarios": sorted(wanted),
        "real_total_ms_p50": srt[math.ceil(.5 * len(srt)) - 1], "real_total_ms_p95": srt[math.ceil(.95 * len(srt)) - 1],
        "measured": ["limits (8,000 tokens/min, 30 requests/min, 1,000 requests/day, 200,000 tokens/day)",
                     "latency distribution (median, spread)", "answer length"],
        "assumed": ["decode speed (ms per output token)", "slowdown under load", "failure, hang and slow-tail rates",
                    "429 body wording and retry-after rounding", "token limit checked against prompt + max_tokens"],
        "warning": "Groq's speed drifted between runs minutes apart (median 1.4 s vs 2.8 s for the same prompt size), "
                   "so these latency numbers are one snapshot, not a constant."}
json.dump({"config": cfg, "notes": note}, open(a.out, "w", encoding="utf-8"), indent=2)
print(json.dumps(cfg, indent=2))
print(f"\nfrom {len(rows)} real requests; real total p50 {note['real_total_ms_p50']:.0f} ms, p95 {note['real_total_ms_p95']:.0f} ms")
print("saved", a.out)
