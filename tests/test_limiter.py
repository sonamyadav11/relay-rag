import time

from llm import LLMResult, RateLimited
from rate_limit_handler import RateLimitHandler


class Inner:
    model = "fake"
    def __init__(self, token_429s=0):
        self.n, self.token_429s = 0, token_429s
    def chat(self, messages, max_tokens=400, temperature=0.0, on_token=None):
        self.n += 1
        if self.n <= self.token_429s:
            raise RateLimited(0.01, {}, "Rate limit reached: tokens per minute (TPM)")
        return LLMResult("ok", 1, 1, 100, 20)


MSG = [{"role": "user", "content": "x" * 400}]


def test_default_is_not_adaptive_and_never_changes_rate():
    h = RateLimitHandler(Inner(token_429s=2), tpm=8000, log_events=False)
    h.chat(MSG, max_tokens=100)
    assert h.scale == 1.0 and h.adapt_log == []


def test_token_429_halves_rate_once_per_cooldown():
    h = RateLimitHandler(Inner(token_429s=3), tpm=8000, adaptive=True, cooldown_s=60, log_events=False, max_retries=5)
    h.chat(MSG, max_tokens=100)
    assert h.scale == 0.5                                  # three 429s in one window = ONE cut, not 0.125
    assert abs(h.rate - h.base_rate * 0.5) < 1e-9


def test_request_429_does_not_cut_token_rate():
    class Inner2(Inner):
        def chat(self, *a, **k):
            self.n += 1
            if self.n == 1:
                raise RateLimited(0.01, {}, "Rate limit reached: requests per day (RPD)")
            return LLMResult("ok", 1, 1, 100, 20)
    h = RateLimitHandler(Inner2(), tpm=8000, adaptive=True, log_events=False)
    h.chat(MSG, max_tokens=100)
    assert h.scale == 1.0


def test_rate_climbs_back_after_quiet_period_and_never_exceeds_base():
    h = RateLimitHandler(Inner(token_429s=1), tpm=8000, adaptive=True, quiet_s=0.3, increase=0.3, log_events=False)
    h.chat(MSG, max_tokens=100)
    assert h.scale == 0.5
    for _ in range(3):
        time.sleep(0.35)
        h.chat(MSG, max_tokens=100)
    assert h.scale == 1.0 and h.rate <= h.base_rate + 1e-9


def test_queue_delay_is_zero_when_bucket_full_and_grows_when_drained():
    h = RateLimitHandler(Inner(), tpm=8000, log_events=False)
    assert h.queue_delay_s(1800) == 0.0
    h.bucket = -3600
    assert 40 < h.queue_delay_s(1800) < 60                 # (1800 + 3600) tokens at 120 tokens/s = 45 s


def test_min_scale_floor():
    h = RateLimitHandler(Inner(token_429s=1), tpm=8000, adaptive=True, min_scale=0.8, log_events=False)
    h.chat(MSG, max_tokens=100)
    assert h.scale == 0.8
