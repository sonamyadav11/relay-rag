"""Dispatcher: decides how many requests are processed at once, and how the rest wait.

    request --> cache hit?  yes -> answered at once (no worker used)
                same question already waiting or running?  yes -> share that answer (no extra slot used)
                line full?  yes -> turned away AT ONCE with "retry in N seconds"
                otherwise -> waits in a first-come-first-served line
    N workers (max_inflight) take jobs from the line, one each. A job whose people have all given up, or whose
    patience has run out while waiting, is skipped: no model tokens are spent on an answer nobody will see.

Why a limit on "at once"? Without one, every arriving request starts working immediately, all of them competing for the
same token budget and (on a real service) slowing each other down. With one, the work that is allowed to start is in
order, and the rest wait in a line we control and can describe honestly.

What it costs (say this in the report):
  * a request can wait in line, so a quiet system and a busy one answer in different times;
  * a shared (coalesced) answer fails for everyone if the one call that makes it fails;
  * first-come-first-served is not fair between users (see "not built yet" in the README).
Capacity = max_inflight running + max_queue waiting. Note the token limit, not max_inflight, is what caps throughput on
the free tier (about 4 answers a minute); max_inflight protects the service from a pile-up, it does not raise the ceiling.
"""
import collections
import copy
import math
import threading
import time
from concurrent.futures import Future

from gateway import normalize


class QueueFull(Exception):
    """The line is full. retry_after is our honest estimate, in seconds, of when there will be room."""

    def __init__(self, retry_after):
        super().__init__(f"queue full, retry in {retry_after}s")
        self.retry_after = retry_after


class Expired(Exception):
    """Patience ran out while the request was still waiting in line, so it was never started."""


class _Job:
    def __init__(self, key, question):
        self.key, self.question = key, question
        self.waiters = []          # [(Future, deadline, arrived_monotonic)] first one is the leader
        self.deadline = None


class Dispatcher:
    def __init__(self, gateway, handler=None, max_inflight=4, max_queue=50, coalesce=True, service_estimate_s=3.0):
        self.gw, self.handler = gateway, handler
        self.max_inflight, self.max_queue, self.coalesce = max_inflight, max_queue, coalesce
        self.cv = threading.Condition()
        self.line = collections.deque()
        self.flights = {}                      # key -> _Job (waiting or running)
        self.in_flight = 0
        self._svc = service_estimate_s         # smoothed seconds per answer, for Retry-After
        self._stop = False
        self.stats = {"accepted": 0, "cache_hit": 0, "coalesced": 0, "rejected_full": 0, "expired_in_line": 0,
                      "abandoned": 0, "completed": 0, "failed": 0, "peak_in_flight": 0, "peak_line": 0,
                      "wait_ms_total": 0.0, "service_ms_total": 0.0, "ran": 0}
        self.workers = [threading.Thread(target=self._work, daemon=True, name=f"relay-worker-{i}")
                        for i in range(max_inflight)]
        for w in self.workers:
            w.start()

    # ---------------- submit ----------------
    def retry_after_s(self):
        busy = len(self.line) + self.in_flight
        return int(min(60, max(1, math.ceil(busy * self._svc / self.max_inflight))))

    def submit(self, question, patience_s=30.0):
        """Returns a Future for THIS request (cancelling it never cancels anyone else's). Raises QueueFull."""
        t0 = time.monotonic()
        deadline = t0 + patience_s
        mine = Future()
        key = normalize(question)

        if self.gw.cache_on:
            hit = self.gw._cached(key)
            if hit is not None:
                res = self.gw._copy_for_reuse(hit, "cache", time.perf_counter())
                res.queue_wait_ms = 0.0
                with self.cv:
                    self.stats["cache_hit"] += 1
                mine.set_result(res)
                return mine

        with self.cv:
            job = self.flights.get(key) if self.coalesce else None
            if job is not None:                                   # same question already waiting or running
                job.waiters.append((mine, deadline, t0))
                self.stats["coalesced"] += 1
                return mine
            if len(self.line) + self.in_flight >= self.max_inflight + self.max_queue:
                self.stats["rejected_full"] += 1
                raise QueueFull(self.retry_after_s())
            job = _Job(key, question)
            job.waiters.append((mine, deadline, t0))
            self.flights[key] = job
            self.line.append(job)
            self.stats["accepted"] += 1
            self.stats["peak_line"] = max(self.stats["peak_line"], len(self.line))
            self.cv.notify()
        return mine

    # ---------------- workers ----------------
    def _work(self):
        while True:
            with self.cv:
                while not self.line and not self._stop:
                    self.cv.wait()
                if self._stop:
                    return
                job = self.line.popleft()
                now = time.monotonic()
                live = [w for w in job.waiters if not w[0].cancelled() and w[1] > now]
                if not live:                                      # nobody left who would see an answer
                    gone = self.flights.pop(job.key, None)
                    dead = [w for w in (gone.waiters if gone else []) if not w[0].cancelled()]
                    self.stats["expired_in_line" if dead else "abandoned"] += 1
                    for f, _, _ in dead:
                        self._set(f, exc=Expired("patience ran out while waiting in line"))
                    continue
                job.deadline = max(w[1] for w in live)
                started = now
                self.in_flight += 1
                self.stats["peak_in_flight"] = max(self.stats["peak_in_flight"], self.in_flight)
            res, err = None, None
            t_run = time.perf_counter()
            try:
                if self.handler is not None:
                    self.handler.set_deadline(job.deadline)
                res = self.gw.run(job.question, patience_s=max(0.1, job.deadline - time.monotonic()))
            except BaseException as e:                            # noqa: BLE001 - every failure goes to the waiters
                err = e
            svc = time.perf_counter() - t_run
            with self.cv:
                self.in_flight -= 1
                waiters = list(self.flights.pop(job.key, job).waiters)
                if err is None:
                    self.stats["completed"] += 1
                else:
                    self.stats["failed"] += 1
                self.stats["ran"] += 1
                self.stats["service_ms_total"] += svc * 1000
                self.stats["wait_ms_total"] += (started - waiters[0][2]) * 1000
                if err is None and getattr(res, "source", "model") == "model":
                    self._svc = 0.8 * self._svc + 0.2 * svc
            for i, (f, _, arrived) in enumerate(waiters):
                if f.cancelled():
                    continue
                if err is not None:
                    self._set(f, exc=err)
                    continue
                out = res if i == 0 else self.gw._copy_for_reuse(res, "coalesced", time.perf_counter() - (time.monotonic() - arrived))
                out = copy.copy(out)
                out.queue_wait_ms = max(0.0, (started - arrived) * 1000)
                self._set(f, result=out)

    @staticmethod
    def _set(f, result=None, exc=None):
        try:
            f.set_exception(exc) if exc is not None else f.set_result(result)
        except Exception:                                         # the person gave up at this very moment
            pass

    # ---------------- observability ----------------
    def snapshot(self):
        with self.cv:
            s = dict(self.stats)
            ran = max(1, s["ran"])
            s.update({"in_flight_now": self.in_flight, "waiting_now": len(self.line),
                      "max_inflight": self.max_inflight, "max_queue": self.max_queue,
                      "avg_wait_ms": round(s.pop("wait_ms_total") / ran, 1),
                      "avg_service_ms": round(s.pop("service_ms_total") / ran, 1),
                      "retry_after_now_s": self.retry_after_s()})
            return s

    def shutdown(self):
        with self.cv:
            self._stop = True
            self.cv.notify_all()