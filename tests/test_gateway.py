import threading
import time

import pytest

from gateway import Gateway, Shed, normalize
from llm import RateLimited
from pipeline import Result


class SlowPipe:
    """Stands in for the pipeline: counts how many times the model path really ran."""
    def __init__(self, delay=0.15, fail_first=False):
        self.calls, self.delay, self.fail_first = 0, delay, fail_first
        self.degraded = lambda: False
        self.lock = threading.Lock()

    def run(self, question, on_token=None):
        with self.lock:
            self.calls += 1
            n = self.calls
        time.sleep(self.delay)
        if self.fail_first and n == 1:
            raise RuntimeError("boom")
        r = Result(question, "answered", "answer", tokens_in=1000, tokens_out=80, llm_calls=2)
        r.degraded = self.degraded()
        return r


class FakeHandler:
    def __init__(self, wait): self.wait = wait
    def estimate_tokens(self, messages, max_tokens): return 1800
    def queue_delay_s(self, est): return self.wait


def test_normalize_ignores_case_spacing_punctuation():
    assert normalize("What  is   the LATENCY?") == normalize("what is the latency")


def test_coalescing_five_identical_requests_one_model_call():
    pipe = SlowPipe()
    gw = Gateway(pipe, coalesce=True)
    out = []
    ts = [threading.Thread(target=lambda: out.append(gw.run("Same question?", patience_s=5))) for _ in range(5)]
    [t.start() for t in ts]; [t.join() for t in ts]
    assert pipe.calls == 1
    assert sorted(r.source for r in out) == ["coalesced"] * 4 + ["model"]
    assert all(r.tokens_in == 0 for r in out if r.source == "coalesced")       # followers cost no tokens


def test_different_questions_are_not_merged():
    pipe = SlowPipe()
    gw = Gateway(pipe, coalesce=True, cache=True)
    gw.run("question one here", 5); gw.run("question two here", 5)
    assert pipe.calls == 2


def test_cache_hit_costs_nothing_and_expires():
    pipe = SlowPipe(delay=0)
    gw = Gateway(pipe, cache=True, ttl_s=0.2)
    gw.run("q one two three", 5)
    hit = gw.run("Q one two three!", 5)
    assert hit.source == "cache" and hit.tokens_in == 0 and pipe.calls == 1
    time.sleep(0.25)
    assert gw.run("q one two three", 5).source == "model" and pipe.calls == 2


def test_degraded_answers_are_never_cached():
    pipe = SlowPipe(delay=0)
    gw = Gateway(pipe, handler=FakeHandler(30), cache=True, degrade_wait_s=10)
    assert gw.run("weak answer please", 100).degraded is True
    gw.handler = FakeHandler(0); pipe.degraded = lambda: False
    assert gw.run("weak answer please", 100).source == "model"                 # not served from cache


def test_leader_failure_followers_still_get_an_answer():
    pipe = SlowPipe(fail_first=True)
    gw = Gateway(pipe, coalesce=True)
    results, errors = [], []

    def go():
        try: results.append(gw.run("shared question text", 5))
        except Exception as e: errors.append(e)
    ts = [threading.Thread(target=go) for _ in range(3)]
    ts[0].start(); time.sleep(0.03); ts[1].start(); ts[2].start()
    [t.join() for t in ts]
    assert len(errors) == 1 and len(results) == 2                              # only the leader saw the failure


def test_admission_sheds_when_wait_exceeds_patience_and_suggests_retry():
    gw = Gateway(SlowPipe(delay=0), handler=FakeHandler(50), admission=True)
    with pytest.raises(Shed) as e:
        gw.run("too late question", patience_s=30)
    assert isinstance(e.value, RateLimited) and e.value.retry_after >= 50
    assert gw.stats["shed"] == 1


def test_admission_lets_through_when_wait_is_short():
    gw = Gateway(SlowPipe(delay=0), handler=FakeHandler(5), admission=True)
    assert gw.run("quick question here", patience_s=30).source == "model"


def test_everything_off_is_plain_passthrough():
    pipe = SlowPipe(delay=0)
    gw = Gateway(pipe)
    gw.run("same same same", 5); gw.run("same same same", 5)
    assert pipe.calls == 2
