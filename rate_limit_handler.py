"""Rate limit handler. Wraps any model client with pacing, retries and patience.

PACING (pace=True): a token bucket sized to YOUR measured limit (8,000 tokens/minute on qwen/qwen3.8-27b).
  Before each call we reserve its estimated tokens (prompt + max_tokens); if the bucket is short we WAIT instead
  of sending and getting a 429. Cost: waiting time. Gain: no wasted 429s.
RETRIES: on a 429 we wait and try again, at most max_retries times.
  retry_mode "retry-after": wait as long as the server says (default).  "backoff": exponential, ignore the server.
  "naive": retry at once.  retry_on_timeout=True also retries a call that timed out (can DUPLICATE work on a slow
  service: the slow call is still running on the server, and now there is a second one).
PATIENCE: each request can carry a deadline (set_deadline). If waiting would pass the deadline, we give up at once
  (PatienceExceeded) instead of making the person wait for nothing.
ADAPTIVE (adaptive=True, off by default so v1 results stay reproducible): the bucket starts at your configured limit, but
  every "tokens per minute" 429 cuts the assumed rate by half (never below min_scale), and after quiet_s seconds without
  a 429 it climbs back by `increase` per step toward the configured limit (AIMD, like TCP). This is what keeps working
  when the provider silently lowers its limit.
Every call records pace_wait_ms (our queue), retry_wait_ms (retry sleeps) and retries, so a slow request can be split
into waiting / retrying / working.
"""
import csv
import os
import random
import threading
import time
from datetime import datetime, timezone

from llm import LLMError, RateLimited

EVENTS_FILE = os.path.join("evidence", "rate_limit_events.csv")
_events_lock = threading.Lock()


def log_429(e, est, attempt):
    """Keep what the server said on every 429: raw evidence for 'what it returns' and 'time until it recovers'."""
    h = e.headers or {}
    with _events_lock:
        os.makedirs(os.path.dirname(EVENTS_FILE), exist_ok=True)
        new = not os.path.exists(EVENTS_FILE)
        with open(EVENTS_FILE, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["time_utc", "attempt", "est_tokens", "retry_after_s", "remaining_tokens",
                            "reset_tokens", "remaining_requests", "body"])
            w.writerow([datetime.now(timezone.utc).isoformat(), attempt, est, e.retry_after,
                        h.get("x-ratelimit-remaining-tokens"), h.get("x-ratelimit-reset-tokens"),
                        h.get("x-ratelimit-remaining-requests"), (e.body or "")[:300].replace("\n", " ")])


class PatienceExceeded(Exception):
    """The person's patience ran out. cause: 'queue' (our own pacing queue) or 'rate_limit' (a 429 told us to wait too long)."""

    def __init__(self, cause, retry_after=None, body=""):
        super().__init__(f"patience exceeded ({cause})")
        self.cause, self.retry_after, self.body = cause, retry_after, body


def is_timeout(e):
    s = str(e).lower()
    return s.startswith("timeout") or "timed out" in s


class RateLimitHandler:
    def __init__(self, inner, tpm=8000, pace=True, max_retries=4, retry_mode="retry-after", retry_on_timeout=False,
                 backoff_base=2.0, backoff_cap=30.0, safety=0.9, log_events=True,
                 adaptive=False, min_scale=0.1, decrease=0.5, increase=0.1, quiet_s=20.0, cooldown_s=60.0):
        self.inner, self.pace, self.max_retries = inner, pace, max_retries
        self.retry_mode, self.retry_on_timeout = retry_mode, retry_on_timeout
        self.backoff_base, self.backoff_cap, self.log_events = backoff_base, backoff_cap, log_events
        self.capacity = tpm * safety            # stay a little under the limit
        self.rate = tpm * safety / 60.0         # tokens refilled per second
        self.bucket, self.last = self.capacity, time.monotonic()
        self.lock = threading.Lock()
        self.local = threading.local()
        self.waiting = self.peak_waiting = 0    # requests currently asleep in our queue / retry sleep
        self.model = getattr(inner, "model", "?")
        self.adaptive, self.min_scale, self.decrease = adaptive, min_scale, decrease
        self.increase, self.quiet_s, self.cooldown_s = increase, quiet_s, cooldown_s
        self.last_decrease = -1e9
        self.base_capacity, self.base_rate = self.capacity, self.rate
        self.scale, self.last_429, self.last_adjust = 1.0, 0.0, time.monotonic()
        self.adapt_log = []                     # (seconds since start, scale) after every change: evidence for plots
        self._t_start = time.monotonic()

    # ---- adaptive limit (AIMD) ----
    def _apply_scale(self):
        self.capacity = self.base_capacity * self.scale
        self.rate = self.base_rate * self.scale
        self.adapt_log.append((round(time.monotonic() - self._t_start, 2), round(self.scale, 3)))

    def _on_token_limit(self):
        """A tokens-per-minute 429: the real limit is lower than we assumed. Cut the rate and make everyone wait."""
        if not self.adaptive:
            return
        with self.lock:
            now = time.monotonic()
            if now - self.last_decrease > self.cooldown_s:   # one cut per window: let the cut take effect first
                self.scale = max(self.min_scale, self.scale * self.decrease)
                self.last_decrease = now
                self._apply_scale()
            self.last_429 = now
            self.bucket = min(self.bucket, 0.0)

    def _on_success(self):
        if not self.adaptive or self.scale >= 1.0:
            return
        with self.lock:
            now = time.monotonic()
            if now - self.last_429 >= self.quiet_s and now - self.last_adjust >= self.quiet_s:
                self.scale = min(1.0, self.scale + self.increase)
                self.last_adjust = now
                self._apply_scale()

    def queue_delay_s(self, est):
        """How long a request needing est tokens would wait for its turn right now (does not reserve anything)."""
        with self.lock:
            now = time.monotonic()
            bucket = min(self.capacity, self.bucket + (now - self.last) * self.rate)
            return max(0.0, (est - bucket) / self.rate) if self.pace else 0.0

    def estimate_tokens(self, messages, max_tokens):
        return min(self._estimate(messages, max_tokens), int(self.capacity))

    # ---- per-request deadline (patience) ----
    def set_deadline(self, t):
        self.local.deadline = t                 # monotonic time, or None

    def _check(self, extra, cause, e=None):
        d = getattr(self.local, "deadline", None)
        if d is not None and time.monotonic() + extra > d:
            raise PatienceExceeded(cause, getattr(e, "retry_after", None), getattr(e, "body", ""))

    def _sleep(self, sec):
        with self.lock:
            self.waiting += 1
            self.peak_waiting = max(self.peak_waiting, self.waiting)
        try:
            time.sleep(sec)
        finally:
            with self.lock:
                self.waiting -= 1

    # ---- token bucket ----
    @staticmethod
    def _estimate(messages, max_tokens):
        # Count the full max_tokens: providers seem to count the reserved output against the limit up front.
        return sum(len(m["content"]) for m in messages) // 4 + max_tokens

    def _reserve(self, est):
        """Take est tokens from the bucket (it may go negative = a queue). Returns seconds to wait."""
        with self.lock:
            now = time.monotonic()
            self.bucket = min(self.capacity, self.bucket + (now - self.last) * self.rate)
            self.last = now
            self.bucket -= est
            return max(0.0, -self.bucket / self.rate)

    def _refund(self, amount):
        with self.lock:
            self.bucket = min(self.capacity, self.bucket + amount)

    def _delay(self, e, retries):
        if self.retry_mode == "naive":
            return 0.02
        if self.retry_mode == "retry-after" and e is not None and getattr(e, "retry_after", None) is not None:
            return e.retry_after
        return min(self.backoff_cap, self.backoff_base * (2 ** retries)) * random.uniform(0.5, 1.0)

    @staticmethod
    def _fail(e, retries, pace_wait, retry_wait):
        e.retries, e.pace_wait_ms, e.retry_wait_ms = retries, pace_wait * 1000, retry_wait * 1000
        e.wait_ms = (pace_wait + retry_wait) * 1000
        return e

    def chat(self, messages, max_tokens=400, temperature=0.0, on_token=None):
        est = min(self._estimate(messages, max_tokens), int(self.capacity))
        retries, pace_wait, retry_wait = 0, 0.0, 0.0
        while True:
            if self.pace:
                w = self._reserve(est)
                if w > 0:
                    try:
                        self._check(w, "queue")
                    except PatienceExceeded as pe:
                        self._refund(est)
                        raise self._fail(pe, retries, pace_wait, retry_wait)
                    self._sleep(w)
                    pace_wait += w
            try:
                r = self.inner.chat(messages, max_tokens=max_tokens, temperature=temperature, on_token=on_token)
                if self.pace:   # correct the estimate with the real usage
                    self._refund(est - (r.tokens_in + r.tokens_out))
                r.retries, r.pace_wait_ms, r.retry_wait_ms = retries, pace_wait * 1000, retry_wait * 1000
                r.wait_ms = (pace_wait + retry_wait) * 1000
                self._on_success()
                return r
            except RateLimited as e:
                if self.log_events:
                    log_429(e, est, retries + 1)
                if "token" in (e.body or "").lower():
                    self._on_token_limit()
                if self.pace:
                    self._refund(est)           # that request did not use the budget
                if retries >= self.max_retries:
                    raise self._fail(e, retries, pace_wait, retry_wait)
                delay = self._delay(e, retries)
                try:
                    self._check(delay, "rate_limit", e)
                except PatienceExceeded as pe:
                    raise self._fail(pe, retries, pace_wait, retry_wait)
                self._sleep(delay + 0.05)
                retry_wait += delay
                retries += 1
            except LLMError as e:
                if not (self.retry_on_timeout and is_timeout(e) and retries < self.max_retries):
                    raise self._fail(e, retries, pace_wait, retry_wait)
                delay = self._delay(None, retries)      # the timed-out call may STILL be running on the server
                try:
                    self._check(delay, "queue")
                except PatienceExceeded as pe:
                    raise self._fail(pe, retries, pace_wait, retry_wait)
                self._sleep(delay)
                retry_wait += delay
                retries += 1
