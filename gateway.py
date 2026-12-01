"""Gateway in front of the pipeline: three load-handling policies, each OFF by default (so v1 results stay
reproducible) and each measurable on its own.

 cache      identical question asked again within ttl_s -> answer straight from memory, zero model tokens.
            Only full-quality answers are cached (never a degraded one).
 coalesce   identical question already being answered right now -> wait for that answer instead of making a
            second model call. A burst after an incident is mostly the same question, so this is where bursts
            are cheapest to survive.
 admission  deadline-aware: if the estimated queue wait already exceeds the person's remaining patience, say so
            at once (Shed, with a suggested retry time) instead of making them wait for nothing.
 degrade    if the estimated wait is long but still inside patience, answer in the cheaper mode (3 pieces, no
            rewrite call) so more people get an answer inside the same token budget.

What each one trades away is written next to it, because the report has to say what it costs:
 cache      a cached answer can be stale (not an issue for 3 fixed papers; it would be for live data).
 coalesce   one failure or one slow leader hurts every follower waiting on it.
 admission  some people are turned away who might have squeezed in; we judge by an estimate.
 degrade    weaker answers (3 pieces scored 55% against 60% in Table 3).
"""
import copy
import re
import threading
import time
from collections import OrderedDict

from llm import RateLimited


class Shed(RateLimited):
    """We refused at the door because the answer could not arrive inside the person's patience."""

    def __init__(self, retry_after, est_wait_s):
        super().__init__(retry_after, {}, f"shed: estimated wait {est_wait_s:.0f}s exceeds remaining patience")
        self.est_wait_s = est_wait_s


def normalize(question):
    """Same question, different spacing/case/punctuation -> same key."""
    return re.sub(r"[^a-z0-9 ]+", "", re.sub(r"\s+", " ", question.lower())).strip()


class _Flight:
    def __init__(self):
        self.done = threading.Event()
        self.result = None
        self.error = None


class Gateway:
    def __init__(self, pipeline, handler=None, cache=False, coalesce=False, admission=False, degrade_wait_s=0.0,
                 ttl_s=600.0, max_entries=1000, work_estimate_s=3.0, max_tokens=500):
        self.pipe, self.handler = pipeline, handler
        self.cache_on, self.coalesce_on, self.admission_on = cache, coalesce, admission
        self.degrade_wait_s, self.ttl_s, self.max_entries = degrade_wait_s, ttl_s, max_entries
        self.work_estimate_s, self.max_tokens = work_estimate_s, max_tokens
        self.cache, self.flights, self.lock = OrderedDict(), {}, threading.Lock()
        self.local = threading.local()
        self.stats = {"cache_hit": 0, "coalesced": 0, "model": 0, "shed": 0, "degraded": 0}
        if degrade_wait_s > 0:          # otherwise leave the pipeline's own degrade hook alone (v1 --degrade-at)
            pipeline.degraded = lambda: getattr(self.local, "degraded", False)

    # ---- helpers ----
    def _est_wait(self, question):
        if self.handler is None:
            return 0.0
        est = self.handler.estimate_tokens([{"content": question}], self.max_tokens + 1400)   # ~1,800 per answer
        return self.handler.queue_delay_s(est)

    def _cached(self, key):
        with self.lock:
            hit = self.cache.get(key)
            if hit and time.monotonic() - hit[0] <= self.ttl_s:
                self.cache.move_to_end(key)
                return hit[1]
            self.cache.pop(key, None)
        return None

    def _store(self, key, res):
        if res.degraded:
            return
        with self.lock:
            self.cache[key] = (time.monotonic(), res)
            while len(self.cache) > self.max_entries:
                self.cache.popitem(last=False)

    @staticmethod
    def _copy_for_reuse(res, source, t0):
        out = copy.copy(res)
        out.source = source
        out.tokens_in = out.tokens_out = out.llm_calls = 0      # this person caused no model call
        out.retries = 0
        out.total_ms = out.first_token_ms = (time.perf_counter() - t0) * 1000
        out.pace_wait_ms = out.total_ms if source == "coalesced" else 0.0
        out.retry_wait_ms = 0.0
        out.steps = []
        return out

    # ---- main entry ----
    def run(self, question, patience_s=None):
        t0 = time.perf_counter()
        key = normalize(question)
        self.local.degraded = False

        if self.cache_on:
            hit = self._cached(key)
            if hit is not None:
                self.stats["cache_hit"] += 1
                return self._copy_for_reuse(hit, "cache", t0)

        own = None                      # the flight THIS request leads (None if it leads nothing)
        if self.coalesce_on:
            with self.lock:
                flight = self.flights.get(key)
                if flight is None:
                    own = self.flights[key] = _Flight()
            if own is None:
                flight.done.wait(timeout=patience_s)
                if flight.result is not None:
                    self.stats["coalesced"] += 1
                    return self._copy_for_reuse(flight.result, "coalesced", t0)
                # the leader failed or we ran out of patience: try for ourselves, without leading a flight

        try:
            wait = self._est_wait(question)
            if self.admission_on and patience_s is not None and wait + self.work_estimate_s > patience_s:
                self.stats["shed"] += 1
                raise Shed(retry_after=max(1.0, wait), est_wait_s=wait)
            if self.degrade_wait_s > 0 and wait >= self.degrade_wait_s:
                self.local.degraded = True
                self.stats["degraded"] += 1
            res = self.pipe.run(question)
            res.source = "model"
            self.stats["model"] += 1
            if self.cache_on:
                self._store(key, res)
            if own is not None:
                own.result = res
            return res
        except BaseException as e:
            if own is not None:
                own.error = e
            raise
        finally:
            if own is not None:
                with self.lock:
                    self.flights.pop(key, None)
                own.done.set()
