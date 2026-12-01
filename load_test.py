"""Load generator. Requests ARRIVE on a schedule whether or not earlier ones have finished (like real users),
each runs the full pipeline in its own thread, and every request becomes one row in results.csv.

    # against the stand-in (free; start stand_in.py first):
    python load_test.py --scenario steady    --shape steady   --rate 3  --duration 120 --base-url http://127.0.0.1:8099/v1
    python load_test.py --scenario burst     --shape burst    --burst-n 40 --burst-s 5 --tail-s 60 --base-url ...
    python load_test.py --scenario overload  --shape overload --rate 30 --duration 120 --base-url ...
    # against the REAL service (spends your shared daily budget; needs --confirm-real):
    python load_test.py --scenario real_steady --rate 3 --duration 120 --confirm-real

Policy switches (these are your design decisions; measure them):
    --pace on|off          wait for token budget instead of sending and getting a 429
    --max-retries N        --retry-mode retry-after|backoff|naive    --retry-on-timeout
    --patience-s S         a person gives up after S seconds (request ends as timeout / rate_limited)
    --degrade-at N         when N requests are already waiting, answer in the cheaper mode (3 chunks, no rewrite)
    --call-timeout-s S     how long to wait on one model call before treating it as timed out
Also writes load_timeline.jsonl (per request: waiting / retrying / working split, user-facing message).
"""
import argparse
import json
import math
import random
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone

from agent import AgentPipeline
from gateway import Gateway, Shed
from llm import GroqClient, LLMError, RateLimited
from pipeline import Config, Pipeline
from rate_limit_handler import PatienceExceeded, RateLimitHandler, is_timeout
from results_log import append_row
from retrieval import RetrievalSetting, Retriever, load_papers
from run_eval import grade, pct


def schedule(a):
    rng = random.Random(a.seed)
    if a.shape == "burst":
        return sorted(rng.uniform(0, a.burst_s) for _ in range(a.burst_n))
    if a.arrivals == "poisson":
        t, out = 0.0, []
        while True:
            t += rng.expovariate(a.rate / 60)
            if t > a.duration:
                return out
            out.append(t)
    return [i * 60 / a.rate for i in range(int(a.rate * a.duration / 60))]


def user_message(status, exc, patience_s):
    """What the waiting person actually sees when the answer cannot be given."""
    if status == "ok":
        return ""
    if isinstance(exc, Shed):
        return ("We're at capacity right now and I can't answer inside the time you'd wait, so I'm telling you straight away "
                f"instead of keeping you waiting. Nothing is wrong with your question. Please ask again in about "
                f"{max(1, math.ceil(exc.retry_after))} seconds.")
    ra = getattr(exc, "retry_after", None)
    body = (getattr(exc, "body", "") or "").lower()
    if status == "rate_limited" and ((ra or 0) >= 60 or "day" in body):
        back = datetime.now() + timedelta(seconds=ra or 3600)
        return ("I've reached today's usage limit, so I can't answer right now. Nothing is wrong with your question "
                f"and nothing you typed is lost. Please ask again in about "
                f"{max(1, math.ceil((ra or 3600) / 60))} minutes (around {back:%H:%M}).")
    if isinstance(exc, PatienceExceeded) and exc.cause == "queue":
        return ("We're very busy right now and the wait for your turn would be longer than you'd want, so I'm telling you "
                "straight away instead of keeping you waiting. Nothing is wrong with your question. Please ask again in a minute.")
    if status in ("rate_limited", "timeout"):
        return (f"Your question was taking longer than {patience_s:.0f} seconds, so I stopped rather than keep you waiting. "
                "Nothing is wrong with your question. Please ask again in a minute.")
    return "Something went wrong on our side while answering. Please try again; if it keeps failing, ask a teammate."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--shape", choices=["steady", "burst", "overload"], default="steady")
    ap.add_argument("--rate", type=float, default=3.0, help="offered requests per minute (steady / overload)")
    ap.add_argument("--duration", type=float, default=120.0, help="seconds of arrivals (steady / overload)")
    ap.add_argument("--arrivals", choices=["fixed", "poisson"], default="fixed")
    ap.add_argument("--burst-n", type=int, default=40)
    ap.add_argument("--burst-s", type=float, default=5.0)
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--confirm-real", action="store_true", help="required to send load to the REAL service")
    ap.add_argument("--questions", default="questions.json")
    ap.add_argument("--text-dir", default=None)
    ap.add_argument("--chunk", type=int, default=180)
    ap.add_argument("--overlap", type=int, default=30)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--stem", action="store_true")
    ap.add_argument("--pace", choices=["on", "off"], default="on")
    ap.add_argument("--tpm", type=int, default=8000, help="token budget per minute the pacing bucket is sized to")
    ap.add_argument("--max-retries", type=int, default=4)
    ap.add_argument("--retry-mode", choices=["retry-after", "backoff", "naive"], default="retry-after")
    ap.add_argument("--retry-on-timeout", action="store_true")
    ap.add_argument("--patience-s", type=float, default=30.0)
    ap.add_argument("--call-timeout-s", type=float, default=20.0)
    ap.add_argument("--degrade-at", type=int, default=0, help="0 = never degrade")
    ap.add_argument("--seed", type=int, default=7)
    # v2 policies (all off by default = identical to v1)
    ap.add_argument("--agent", action="store_true", help="multi-part questions use the plan/search-each-part path")
    ap.add_argument("--adaptive", action="store_true", help="learn the real token limit from 429s (AIMD)")
    ap.add_argument("--cache", action="store_true", help="answer repeated questions from memory")
    ap.add_argument("--coalesce", action="store_true", help="identical in-flight questions share one model call")
    ap.add_argument("--admission", action="store_true", help="refuse at once when the wait would exceed patience")
    ap.add_argument("--degrade-wait-s", type=float, default=0.0, help="cheaper mode when estimated wait >= this (0 = off)")
    ap.add_argument("--workload", choices=["cycle", "incident"], default="cycle",
                    help="cycle = go through the questions in order; incident = most people ask the same few questions")
    ap.add_argument("--hot-share", type=float, default=0.7, help="incident: share of requests that ask a 'hot' question")
    ap.add_argument("--hot-n", type=int, default=2, help="incident: how many different hot questions")
    ap.add_argument("--out", default="results.csv")
    a = ap.parse_args()

    arrivals = schedule(a)
    source = "stand-in" if a.base_url else "real"
    if source == "real":
        est = len(arrivals) * 1800
        print(f"REAL service: {len(arrivals)} requests, about {est:,} tokens of your shared daily budget (200,000).")
        if not a.confirm_real:
            raise SystemExit("add --confirm-real to go ahead")
    questions = json.load(open(a.questions, encoding="utf-8"))
    setting = RetrievalSetting(a.chunk, a.overlap, a.k, False, a.stem)
    retriever = Retriever(load_papers(a.text_dir) if a.text_dir else load_papers(), setting)
    handler = RateLimitHandler(GroqClient(base_url=a.base_url, timeout=a.call_timeout_s), tpm=a.tpm,
                               pace=(a.pace == "on"), max_retries=a.max_retries, retry_mode=a.retry_mode,
                               retry_on_timeout=a.retry_on_timeout, adaptive=a.adaptive)
    pipe = (AgentPipeline if a.agent else Pipeline)(retriever, handler, Config(query_mode="question"),
                    degraded=lambda: a.degrade_at > 0 and handler.waiting >= a.degrade_at)
    gw = Gateway(pipe, handler, cache=a.cache, coalesce=a.coalesce, admission=a.admission,
                 degrade_wait_s=a.degrade_wait_s)
    wl = random.Random(a.seed + 1)
    hot = list(range(min(a.hot_n, len(questions))))

    def pick(i):
        if a.workload == "incident":
            return wl.choice(hot) if wl.random() < a.hot_share else wl.randrange(len(questions))
        return i % len(questions)
    picks = [pick(i) for i in range(len(arrivals))]     # decided up front: results do not depend on thread timing
    print(f"{a.scenario}: {len(arrivals)} requests over {arrivals[-1] if arrivals else 0:.0f}s -> {source} "
          f"| pace={a.pace} retries={a.max_retries}/{a.retry_mode}{'+timeout' if a.retry_on_timeout else ''} "
          f"patience={a.patience_s:.0f}s degrade-at={a.degrade_at} adaptive={a.adaptive} cache={a.cache} "
          f"coalesce={a.coalesce} admission={a.admission} degrade-wait={a.degrade_wait_s} workload={a.workload}")

    rows, tl_lock = [], threading.Lock()

    def one(i, t_arrive):
        q = questions[picks[i]]
        start = datetime.now(timezone.utc)
        t0 = time.monotonic()
        handler.set_deadline(t0 + a.patience_s)
        row = {"request_id": uuid.uuid4().hex[:10], "scenario": a.scenario, "source": source,
               "start_time": start.isoformat(), "retrieval_setting": setting.name + "_question"}
        exc, res, status = None, None, "ok"
        try:
            res = gw.run(q["question"], patience_s=a.patience_s)
        except PatienceExceeded as e:
            exc, status = e, ("rate_limited" if e.cause == "rate_limit" else "timeout")
        except RateLimited as e:
            exc, status = e, "rate_limited"
        except LLMError as e:
            exc, status = e, ("timeout" if is_timeout(e) else "error")
        total = (time.monotonic() - t0) * 1000
        if status == "ok":
            row.update(first_token_ms=round(res.first_token_ms, 1), total_ms=round(res.total_ms, 1), status="ok",
                       retries=res.retries, tokens_in=res.tokens_in, tokens_out=res.tokens_out,
                       answer_grade=grade(q, res) if source == "real" else "")
            pw, rw, deg, steps = res.pace_wait_ms, res.retry_wait_ms, res.degraded, res.steps
            if res.degraded:
                row["retrieval_setting"] += "_degraded"
            if a.agent:
                row["retrieval_setting"] += "_agent"
            if res.source != "model":
                row["retrieval_setting"] += "_" + res.source
        else:
            row.update(first_token_ms=round(total, 1), total_ms=round(total, 1), status=status,
                       retries=getattr(exc, "retries", 0), tokens_in=0, tokens_out=0, answer_grade="")
            pw, rw, deg, steps = getattr(exc, "pace_wait_ms", 0.0), getattr(exc, "retry_wait_ms", 0.0), False, []
        append_row(row, a.out)
        timeline = {"request_id": row["request_id"], "scenario": a.scenario, "question": q["id"],
                    "arrive_s": round(t_arrive, 2), "status": status, "total_ms": row["total_ms"],
                    "retries": row["retries"], "queue_wait_ms": round(pw), "retry_wait_ms": round(rw),
                    "work_ms": round(max(0.0, row["total_ms"] - pw - rw)), "degraded": deg, "source": res.source if res else "",
                    "steps": [{"name": s["name"], "ms": round(s["ms"])} for s in steps],
                    "user_message": user_message(status, exc, a.patience_s)}
        with tl_lock:
            rows.append(row)
            with open("load_timeline.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(timeline) + "\n")

    t_start, threads = time.monotonic(), []
    for i, t in enumerate(arrivals):
        time.sleep(max(0.0, t_start + t - time.monotonic()))
        th = threading.Thread(target=one, args=(i, t), daemon=True)
        th.start()
        threads.append(th)
    for th in threads:
        th.join(timeout=a.patience_s + a.call_timeout_s * (a.max_retries + 1) + 30)

    n = len(rows)
    by = {s: sum(1 for r in rows if r["status"] == s) for s in ("ok", "rate_limited", "timeout", "error")}
    ok_t = [r["total_ms"] for r in rows if r["status"] == "ok"]
    print(f"\n{a.scenario}: {n}/{len(arrivals)} finished in {time.monotonic() - t_start:.0f}s | " +
          " ".join(f"{k}={v} ({v / max(1, n) * 100:.1f}%)" for k, v in by.items()))
    if ok_t:
        print(f"ok total time p50={pct(ok_t, 50):.0f} ms p95={pct(ok_t, 95):.0f} ms | "
              f"retries/request={sum(r['retries'] for r in rows) / n:.2f} | peak waiting in queue={handler.peak_waiting}")
    print(f"gateway: {gw.stats}" + (f" | limiter scale changes: {handler.adapt_log}" if a.adaptive else ""))
    print(f"rows appended to {a.out}; per-request breakdown in load_timeline.jsonl")


if __name__ == "__main__":
    main()
