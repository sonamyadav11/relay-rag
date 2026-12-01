"""Stand-in model service. Speaks the same API as Groq (/v1/chat/completions, streaming), so the pipeline runs
against it unchanged:   python run_eval.py --base-url http://127.0.0.1:8099/v1 ...

It can: be slow (lognormal latency), become slower under load (more requests in flight -> slower), fail
(HTTP 500), hang (never answer -> client timeout), refuse because a limit was reached (429 + retry-after for
requests/minute, tokens/minute, requests/day, tokens/day), and stream its reply a piece at a time.

CALIBRATED from the real service (see calibrate_stand_in.py -> stand_in_config.json):
   limits (8,000 tokens/min, 30 requests/min, 1,000 requests/day, 200,000 tokens/day) from Groq's limits page and
   response headers; latency distribution from real requests in results.csv; output length from real answers.
ASSUMED (never measured on the real service; say so in the report):
   slowdown under load (slow_knee, slow_alpha), the split between time-to-first-token and decode speed,
   the failure/hang/slow-tail rates, the wording of the 429 body, retry-after rounding, and that the token
   limit is checked against prompt + max_tokens at admission and trued-up afterwards (inferred from the
   pacing experiments, medium-low confidence).

    python stand_in.py --port 8099                      # defaults
    python stand_in.py --config stand_in_config.json --rpd-used 1000   # 'daily budget exhausted' scenario
    GET http://127.0.0.1:8099/stats                      # counters, including peak requests in flight
"""
import argparse
import json
import math
import random
import re
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

DEFAULT = {
    "ttft_median_ms": 1500.0,   # time to first token at low load (median)         [calibrate from real runs]
    "ttft_sigma": 0.35,         # lognormal spread                                  [calibrate from real runs]
    "ms_per_out_token": 8.0,    # decode speed                                      [ASSUMED]
    "out_median_tokens": 60.0,  # length of a normal answer                         [calibrate from real runs]
    "out_sigma": 0.6,
    "tokens_per_word_in": 1.7,  # prompt size estimate (words * 1.7)                [fits the ~1,700-token prompts]
    "tpm": 8000, "rpm": 30, "rpd": 1000, "tpd": 200000,     # limits found on the real service
    "rpd_used": 0, "tpd_used": 0,                           # start already partly used up (budget-exhausted tests)
    "slow_knee": 4,             # requests in flight before slowdown starts         [ASSUMED]
    "slow_alpha": 0.5,          # +50% latency for each 'knee' of extra in-flight   [ASSUMED]
    "p_error": 0.0, "p_hang": 0.0, "hang_s": 90.0,          # failure rates                                    [ASSUMED]
    "p_slow": 0.02, "slow_factor": 5.0,                     # rare very slow successes ('slow for no reason')  [ASSUMED]
    "seed": 1,
}


def fmt_reset(sec):
    sec = max(0.0, sec)
    if sec < 1:
        return f"{sec * 1000:.0f}ms"
    m, s = divmod(sec, 60)
    return f"{int(m)}m{s:.1f}s" if m else f"{s:.1f}s"


class Limits:
    """Token buckets for tokens/min, tokens/day and requests/day (continuous refill), plus a sliding window for requests/min."""

    def __init__(self, c):
        self.c, self.lock, self.t = c, threading.Lock(), time.monotonic()
        self.tok = float(c["tpm"])
        self.req_day = float(c["rpd"] - c["rpd_used"])
        self.tok_day = float(c["tpd"] - c["tpd_used"])
        self.recent = deque()

    def _refill(self, now):
        dt, c = now - self.t, self.c
        self.t = now
        self.tok = min(c["tpm"], self.tok + dt * c["tpm"] / 60)
        self.req_day = min(c["rpd"], self.req_day + dt * c["rpd"] / 86400)
        self.tok_day = min(c["tpd"], self.tok_day + dt * c["tpd"] / 86400)
        while self.recent and now - self.recent[0] >= 60:
            self.recent.popleft()

    def admit(self, est):
        """Returns (ok, kind, retry_after_seconds)."""
        c = self.c
        with self.lock:
            now = time.monotonic()
            self._refill(now)
            if est > c["tpm"]:
                return False, "too_large", 0.0
            if self.req_day < 1:
                return False, "requests per day", (1 - self.req_day) * 86400 / c["rpd"]
            if self.tok_day < est:
                return False, "tokens per day", (est - self.tok_day) * 86400 / c["tpd"]
            if len(self.recent) >= c["rpm"]:
                return False, "requests per minute", self.recent[0] + 60 - now
            if self.tok < est:
                return False, "tokens per minute", (est - self.tok) * 60 / c["tpm"]
            self.tok -= est
            self.tok_day -= est
            self.req_day -= 1
            self.recent.append(now)
            return True, "", 0.0

    def trueup(self, refund):
        with self.lock:
            self.tok = min(self.c["tpm"], self.tok + refund)
            self.tok_day = min(self.c["tpd"], self.tok_day + refund)

    def headers(self):
        c = self.c
        with self.lock:
            self._refill(time.monotonic())
            return {"x-ratelimit-limit-requests": str(c["rpd"]), "x-ratelimit-limit-tokens": str(c["tpm"]),
                    "x-ratelimit-remaining-requests": str(int(self.req_day)),
                    "x-ratelimit-remaining-tokens": str(int(self.tok)),
                    "x-ratelimit-reset-requests": fmt_reset((c["rpd"] - self.req_day) * 86400 / c["rpd"]),
                    "x-ratelimit-reset-tokens": fmt_reset((c["tpm"] - self.tok) * 60 / c["tpm"])}


class State:
    def __init__(self, c):
        self.c, self.limits = c, Limits(c)
        self.rng, self.lock = random.Random(c["seed"]), threading.Lock()
        self.inflight = self.peak = 0
        self.counts = {"requests": 0, "ok": 0, "429": 0, "429_by_kind": {}, "error": 0, "hang": 0, "slow": 0, "413": 0}

    def rand(self, f):
        with self.lock:
            return f(self.rng)

    def bump(self, key, kind=None):
        with self.lock:
            self.counts[key] += 1
            if kind:
                self.counts["429_by_kind"][kind] = self.counts["429_by_kind"].get(kind, 0) + 1


PASSAGE = re.compile(r"\[(\S+?#\d+)\|p(\d+)\]\s*\([^)]*\)\s*(.+?)(?:\n\n|$)", re.S)


def make_reply(messages, n_out):
    system, user = messages[0]["content"], messages[-1]["content"]
    if "DECOMPOSE" in system:
        q = user.split("QUESTION:")[-1].strip().rstrip("?")
        parts = [x.strip() for x in re.split(r",? and |, ", q) if len(x.split()) >= 3]
        return "\n".join(parts[:3]) if len(parts) >= 2 else q
    if "REWRITE" in system:
        q = user.split("QUESTION:")[-1].strip()
        return " ".join(q.split()[:8])
    m = PASSAGE.search(user)
    if not m:
        return "NOT_IN_PAPERS"
    words = m.group(3).split()[: max(5, int(n_out / 1.3))]
    return f"{' '.join(words)} [{m.group(1)}|p{m.group(2)}]"


def build_handler(S):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, code, body, headers=None):
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path.startswith("/stats"):
                with S.lock:
                    body = dict(S.counts, peak_inflight=S.peak, inflight_now=S.inflight)
                self._json(200, body)
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self):
            c = S.c
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            messages = req.get("messages", [])
            max_tokens = int(req.get("max_tokens") or 1024)
            S.bump("requests")
            tokens_in = int(sum(len(m["content"].split()) for m in messages) * c["tokens_per_word_in"]) + 5
            est = tokens_in + max_tokens            # admission is checked against prompt + max_tokens (inferred)
            ok, kind, retry = S.limits.admit(est)
            hdr = S.limits.headers()
            if not ok:
                if kind == "too_large":
                    S.bump("413")
                    return self._json(413, {"error": {"message": f"Request too large: needs ~{est} tokens, limit {c['tpm']} per minute.",
                                                      "type": "tokens", "code": "request_too_large"}}, hdr)
                S.bump("429", kind)
                hdr["retry-after"] = str(max(1, math.ceil(retry)))
                return self._json(429, {"error": {"message": f"Rate limit reached ({kind}). Please try again in {retry:.1f}s. "
                                                             "[stand-in wording, not copied from the real service]",
                                                  "type": kind, "code": "rate_limit_exceeded"}}, hdr)
            with S.lock:
                S.inflight += 1
                S.peak = max(S.peak, S.inflight)
                load = S.inflight
            try:
                if S.rand(lambda r: r.random()) < c["p_hang"]:
                    S.bump("hang")
                    time.sleep(c["hang_s"])
                    return
                if S.rand(lambda r: r.random()) < c["p_error"]:
                    S.bump("error")
                    time.sleep(0.2)
                    S.limits.trueup(max_tokens)     # a failed call is assumed not to use the budget
                    return self._json(500, {"error": {"message": "internal error (stand-in)", "type": "server_error"}}, hdr)
                mult = 1 + c["slow_alpha"] * max(0, load - c["slow_knee"]) / max(1, c["slow_knee"])
                if S.rand(lambda r: r.random()) < c["p_slow"]:
                    S.bump("slow")
                    mult *= c["slow_factor"]
                n_out = int(min(max_tokens, max(6, S.rand(lambda r: c["out_median_tokens"] * r.lognormvariate(0, c["out_sigma"])))))
                ttft = S.rand(lambda r: c["ttft_median_ms"] * r.lognormvariate(0, c["ttft_sigma"])) * mult / 1000
                decode = n_out * c["ms_per_out_token"] * mult / 1000
                text = make_reply(messages, n_out)
                pieces = re.findall(r"\S+\s*", text) or [text]
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                for k, v in hdr.items():
                    self.send_header(k, v)
                self.end_headers()
                time.sleep(ttft)
                for p in pieces:
                    self.wfile.write(("data: " + json.dumps({"choices": [{"delta": {"content": p}}]}) + "\n\n").encode())
                    self.wfile.flush()
                    time.sleep(decode / len(pieces))
                usage = {"prompt_tokens": tokens_in, "completion_tokens": n_out, "total_tokens": tokens_in + n_out}
                self.wfile.write(("data: " + json.dumps({"choices": [], "usage": usage}) + "\n\ndata: [DONE]\n\n").encode())
                self.wfile.flush()
                S.limits.trueup(max_tokens - n_out)     # unused reserved output goes back to the budget
                S.bump("ok")
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                with S.lock:
                    S.inflight -= 1
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--config", default=None, help="JSON written by calibrate_stand_in.py")
    for k, v in DEFAULT.items():
        ap.add_argument("--" + k.replace("_", "-"), type=type(v), default=None)
    a = ap.parse_args()
    c = dict(DEFAULT)
    if a.config:
        c.update({k: v for k, v in json.load(open(a.config, encoding="utf-8")).get("config", {}).items() if k in DEFAULT})
    for k in DEFAULT:
        if getattr(a, k) is not None:
            c[k] = getattr(a, k)
    S = State(c)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), build_handler(S))
    srv.daemon_threads = True
    print(f"stand-in listening on http://127.0.0.1:{a.port}/v1   (stats: /stats)")
    print("config:", json.dumps(c))
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nfinal stats:", json.dumps(dict(S.counts, peak_inflight=S.peak)))


if __name__ == "__main__":
    main()
