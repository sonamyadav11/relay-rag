import threading
import time

import pytest
from fastapi.testclient import TestClient

from dispatcher import Dispatcher, Expired, QueueFull
from gateway import Gateway
from pipeline import Result
from server import create_app


class Pipe:
    """Stand-in for the pipeline: takes `delay` seconds, remembers how many ran at once and in what order."""
    def __init__(self, delay=0.2, fail=False):
        self.delay, self.fail = delay, fail
        self.degraded = lambda: False
        self.lock, self.now, self.peak, self.calls, self.order = threading.Lock(), 0, 0, 0, []

    def run(self, question, on_token=None):
        with self.lock:
            self.now += 1
            self.peak = max(self.peak, self.now)
            self.calls += 1
            self.order.append(question)
        time.sleep(self.delay)
        with self.lock:
            self.now -= 1
        if self.fail:
            raise RuntimeError("model failed")
        return Result(question, "answered", f"answer to {question}", tokens_in=1000, tokens_out=80, llm_calls=2)


def make(pipe, cache=False, **kw):
    gw = Gateway(pipe, None, cache=cache, coalesce=False)
    return Dispatcher(gw, None, **kw), gw


def test_never_more_than_max_inflight_at_once():
    pipe = Pipe(0.15)
    d, _ = make(pipe, max_inflight=3, max_queue=20)
    futs = [d.submit(f"question {i}", 30) for i in range(10)]
    assert all(f.result(timeout=10).status == "answered" for f in futs)
    assert pipe.peak == 3 and d.snapshot()["peak_in_flight"] == 3
    d.shutdown()


def test_line_is_first_come_first_served():
    pipe = Pipe(0.05)
    d, _ = make(pipe, max_inflight=1, max_queue=20)
    futs = [d.submit(f"q{i}", 30) for i in range(6)]
    [f.result(timeout=10) for f in futs]
    assert pipe.order == [f"q{i}" for i in range(6)]
    d.shutdown()


def test_full_line_turns_people_away_at_once_with_retry_time():
    pipe = Pipe(0.4)
    d, _ = make(pipe, max_inflight=1, max_queue=2)
    futs = [d.submit(f"q{i}", 30) for i in range(3)]          # 1 running + 2 waiting = full
    t = time.perf_counter()
    with pytest.raises(QueueFull) as e:
        d.submit("one too many", 30)
    assert time.perf_counter() - t < 0.05 and e.value.retry_after >= 1
    assert d.snapshot()["rejected_full"] == 1
    [f.result(timeout=10) for f in futs]
    d.shutdown()


def test_request_whose_patience_ran_out_in_line_is_never_started():
    pipe = Pipe(0.4)
    d, _ = make(pipe, max_inflight=1, max_queue=5)
    first = d.submit("slow first", 30)
    second = d.submit("impatient", 0.1)                        # will be waiting longer than 0.1 s
    first.result(timeout=10)
    with pytest.raises(Expired):
        second.result(timeout=10)
    assert pipe.calls == 1 and "impatient" not in pipe.order
    assert d.snapshot()["expired_in_line"] == 1
    d.shutdown()


def test_identical_questions_share_one_call_and_do_not_use_extra_slots():
    pipe = Pipe(0.3)
    d, _ = make(pipe, max_inflight=1, max_queue=1)
    futs = [d.submit("same question", 30) for _ in range(6)]   # would overflow a line of 1 if each took a slot
    res = [f.result(timeout=10) for f in futs]
    assert pipe.calls == 1 and len(res) == 6
    assert sorted(r.source for r in res) == ["coalesced"] * 5 + ["model"]
    assert d.snapshot()["coalesced"] == 5
    d.shutdown()


def test_one_follower_giving_up_does_not_cancel_the_others():
    pipe = Pipe(0.3)
    d, _ = make(pipe, max_inflight=1, max_queue=5)
    a, b = d.submit("shared", 30), d.submit("shared", 30)
    assert b.cancel()
    assert a.result(timeout=10).status == "answered" and b.cancelled()
    d.shutdown()


def test_cache_hit_is_answered_even_when_the_line_is_full():
    pipe = Pipe(0.2)
    d, _ = make(pipe, cache=True, max_inflight=1, max_queue=0)
    d.submit("remember me", 30).result(timeout=10)             # fills the cache
    busy = d.submit("something else", 30)                      # occupies the only slot, line is full
    with pytest.raises(QueueFull):
        d.submit("a third", 30)
    hit = d.submit("remember me", 30).result(timeout=1)
    assert hit.source == "cache" and hit.tokens_in == 0
    busy.result(timeout=10)
    d.shutdown()


def test_a_failed_call_reaches_everyone_who_shared_it_and_the_worker_survives():
    pipe = Pipe(0.1, fail=True)
    d, _ = make(pipe, max_inflight=1, max_queue=5)
    futs = [d.submit("shared", 30) for _ in range(3)]
    for f in futs:
        with pytest.raises(RuntimeError):
            f.result(timeout=10)
    pipe.fail = False
    assert d.submit("next one", 30).result(timeout=10).status == "answered"
    d.shutdown()


def test_http_api_answers_stats_and_busy_reply():
    pipe = Pipe(1.0)
    d, gw = make(pipe, max_inflight=1, max_queue=0)
    client = TestClient(create_app(d, gw))
    out = {}
    t = threading.Thread(target=lambda: out.update(r=client.post("/ask", json={"question": "first", "patience_s": 10})))
    t.start()
    deadline = time.monotonic() + 5
    while d.snapshot()["accepted"] < 1 and time.monotonic() < deadline:   # wait until the first request is really in
        time.sleep(0.01)
    busy = client.post("/ask", json={"question": "second", "patience_s": 10})
    assert busy.status_code == 429 and int(busy.headers["Retry-After"]) >= 1 and "capacity" in busy.json()["message"]
    t.join()
    ok = out["r"]
    assert ok.status_code == 200 and ok.json()["status"] == "answered" and "queue_wait_ms" in ok.json()
    assert client.get("/stats").json()["dispatcher"]["rejected_full"] == 1
    assert client.post("/ask", json={"question": "  "}).status_code == 400
    d.shutdown()


def test_http_api_times_out_politely_when_patience_is_short():
    pipe = Pipe(0.6)
    d, gw = make(pipe, max_inflight=1, max_queue=5)
    client = TestClient(create_app(d, gw))
    r = client.post("/ask", json={"question": "too slow", "patience_s": 0.2})
    assert r.status_code == 504 and "stopped" in r.json()["message"]
    d.shutdown()


def test_busy_refusal_is_told_as_busy_not_as_a_timeout():
    from rate_limit_handler import PatienceExceeded
    from server import friendly
    code, ra, msg = friendly(PatienceExceeded("queue", None, ""), 30)
    assert code == 429 and ra == 60 and "straight away" in msg and "longer than 30" not in msg
    code, _, msg = friendly(PatienceExceeded("rate_limit", 5, ""), 30)
    assert code == 504 and "longer than 30" in msg