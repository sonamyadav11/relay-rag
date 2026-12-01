"""Build the required results tables straight from results.csv, so every number is recomputable.

    python make_tables.py                                   # Table 3 for t3_k5, t3_k3, t3_k5_stem
    python make_tables.py --table3 t3_k5,t3_k3,t3_k5_stem --load steady,burst,overload
    python make_tables.py --price-in 0.29 --price-out 0.59  # USD per 1M tokens, for cost per 1,000 answers

Definitions (copy these into your write-up):
  * Percentiles use the nearest-rank method: the ceil(p/100*n)-th smallest value.
  * Time percentiles use rows with status 'ok' only.
  * Quality percentages are over rows that have an answer_grade (rate-limited or failed requests have none).
  * Tokens per answer = mean of tokens_in + tokens_out over those same rows (refusals made by retrieval,
    with no model call, count as 0 tokens).
  * Offered rate = (requests - 1) / (last start - first start) * 60.
  * Peak queue length = the most requests outstanding at once (started, not yet finished), from start_time + total_ms.
  * Duration = last request's end - first request's start.
  * 'Timed out or given up' = status timeout + status error.
Writes the same tables to tables.md.
"""
import argparse
import csv
import math
from datetime import datetime


def pct(vals, p):
    v = sorted(vals)
    return v[max(0, math.ceil(p / 100 * len(v)) - 1)] if v else None


def num(r, k):
    v = r.get(k, "")
    return float(v) if v not in ("", None) else None


def ms(x):
    return "not measured" if x is None else f"{x:.0f}"


def p1(x):
    return "not measured" if x is None else f"{x:.1f}"


def trio(vals, ps):
    return " / ".join(ms(pct(vals, p)) for p in ps)


def table3(rows_by_sc, names):
    out = ["### Table 3: Retrieval settings", "",
           "| Scenario (setting) | Questions asked | Correct and cited % | Wrong % | Correctly refused % | "
           "(extra) Wrongly refused % | Tokens per answer | First token p50 / p95 (ms) | Total p50 / p95 (ms) |",
           "|---|---|---|---|---|---|---|---|---|"]
    for sc in names:
        rows = rows_by_sc.get(sc, [])
        if not rows:
            out.append(f"| {sc} | 0 (no rows found) | | | | | | | |")
            continue
        graded = [r for r in rows if r["answer_grade"]]
        if not graded:
            out.append(f"| {sc} | {len(rows)} | no graded rows (stand-in rows are not graded) | | | | | | |")
            continue
        n = len(graded)
        share = lambda g: sum(1 for r in graded if r["answer_grade"] == g) / n * 100
        tok = [num(r, "tokens_in") + num(r, "tokens_out") for r in graded]
        ok = [r for r in rows if r["status"] == "ok"]
        ft = [num(r, "first_token_ms") for r in ok if num(r, "first_token_ms") is not None]
        tt = [num(r, "total_ms") for r in ok if num(r, "total_ms") is not None]
        setting = "/".join(sorted({r["retrieval_setting"] for r in rows}))
        out.append(f"| {sc} ({setting}) | {len(rows)} | {p1(share('correct'))} | {p1(share('wrong'))} | "
                   f"{p1(share('refused_correctly'))} | {p1(share('refused_wrongly'))} | "
                   f"{sum(tok) / len(tok):.0f} | {trio(ft, (50, 95))} | {trio(tt, (50, 95))} |")
    return out


def table2(rows_by_sc, names, price_in, price_out):
    a = ["### Table 2a: Latency", "",
         "| Scenario | Real or stand-in | Requests sent | Duration (s) | Offered rate (per min) | "
         "First token p50 / p95 / p99 (ms) | Total time p50 / p95 / p99 (ms) |", "|---|---|---|---|---|---|---|"]
    b = ["### Table 2b: Outcomes", "",
         "| Scenario | Succeeded % | Rate-limited % | Timed out or given up % | Retries per request | "
         "Peak queue length | Tokens per answer | Cost per 1,000 answers |", "|---|---|---|---|---|---|---|---|"]
    for sc in names:
        rows = rows_by_sc.get(sc, [])
        if not rows:
            a.append(f"| {sc} | no rows found | | | | | |")
            b.append(f"| {sc} | no rows found | | | | | | |")
            continue
        n = len(rows)
        st = [datetime.fromisoformat(r["start_time"]) for r in rows]
        end = [s.timestamp() + (num(r, "total_ms") or 0) / 1000 for s, r in zip(st, rows)]
        dur = max(end) - min(s.timestamp() for s in st)
        window = max(s.timestamp() for s in st) - min(s.timestamp() for s in st)
        rate = (n - 1) / window * 60 if window > 0 else None
        ok = [r for r in rows if r["status"] == "ok"]
        ft = [num(r, "first_token_ms") for r in ok if num(r, "first_token_ms") is not None]
        tt = [num(r, "total_ms") for r in ok if num(r, "total_ms") is not None]
        src = "/".join(sorted({r["source"] for r in rows}))
        a.append(f"| {sc} | {src} | {n} | {dur:.1f} | {p1(rate)} | {trio(ft, (50, 95, 99))} | {trio(tt, (50, 95, 99))} |")
        # peak queue length = the most requests outstanding at once (arrived, not yet finished), from start/end times
        ev = sorted([(s.timestamp(), 1) for s in st] + [(e, -1) for e in end], key=lambda x: (x[0], x[1]))
        cur = peak = 0
        for _, d in ev:
            cur += d
            peak = max(peak, cur)
        cnt = lambda s: sum(1 for r in rows if r["status"] == s)
        tok_in = [num(r, "tokens_in") for r in ok]
        tok_out = [num(r, "tokens_out") for r in ok]
        tok = [i + o for i, o in zip(tok_in, tok_out)]
        mean_tok = sum(tok) / len(tok) if tok else None
        cost = ("not measured (set --price-in / --price-out)" if price_in is None or not ok else
                f"${sum(i * price_in + o * price_out for i, o in zip(tok_in, tok_out)) / 1e6 / len(ok) * 1000:.4f}")
        b.append(f"| {sc} | {p1(cnt('ok') / n * 100)} | {p1(cnt('rate_limited') / n * 100)} | "
                 f"{p1((cnt('timeout') + cnt('error')) / n * 100)} | {sum(num(r, 'retries') or 0 for r in rows) / n:.2f} | "
                 f"{peak} | {'not measured' if mean_tok is None else f'{mean_tok:.0f}'} | {cost} |")
    return a + [""] + b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="results.csv")
    ap.add_argument("--table3", default="t3_k5,t3_k3,t3_k5_stem")
    ap.add_argument("--load", default="", help="comma list of load scenarios for Tables 2a/2b")
    ap.add_argument("--price-in", type=float, default=None, help="USD per 1M input tokens")
    ap.add_argument("--price-out", type=float, default=None, help="USD per 1M output tokens")
    ap.add_argument("--out", default="tables.md")
    a = ap.parse_args()

    rows_by_sc = {}
    with open(a.file, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows_by_sc.setdefault(r["scenario"], []).append(r)
    print("scenarios in", a.file, ":", {k: len(v) for k, v in rows_by_sc.items()}, "\n")

    lines = table3(rows_by_sc, [s for s in a.table3.split(",") if s])
    load = [s for s in a.load.split(",") if s]
    if load:
        lines += [""] + table2(rows_by_sc, load, a.price_in, a.price_out)
    text = "\n".join(lines)
    print(text)
    open(a.out, "w", encoding="utf-8").write(text + "\n")
    print(f"\n(saved to {a.out})")


if __name__ == "__main__":
    main()
