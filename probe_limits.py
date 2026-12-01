"""Read Groq's real limits for YOUR key and model. Each request is tiny (a few tokens).

    python probe_limits.py              # one tiny request; prints the rate-limit headers
    python probe_limits.py --burst 40   # also fires tiny requests back to back until the first 429
                                        # (uses up to 40 of your daily requests; reveals the per-minute request limit)

Per Groq's docs: x-ratelimit-limit-requests is the per-DAY request limit,
                 x-ratelimit-limit-tokens   is the per-MINUTE token limit,
                 retry-after appears only on a 429.
Save the output: it goes into Table 1 of your write-up.
"""
import argparse
import time

from llm import GroqClient, LLMError, RateLimited


def show(h):
    for k in sorted(h):
        if k.startswith("x-ratelimit") or k == "retry-after":
            print(f"   {k}: {h[k]}")


ap = argparse.ArgumentParser()
ap.add_argument("--burst", type=int, default=0)
a = ap.parse_args()

c = GroqClient()
msgs = [{"role": "user", "content": "Reply with the single word OK."}]
print("model:", c.model)

t = time.perf_counter()
try:
    r = c.chat(msgs, max_tokens=5)
    print(f"one request ok in {(time.perf_counter() - t) * 1000:.0f} ms | tokens_in={r.tokens_in} tokens_out={r.tokens_out}")
    show(r.headers)
except RateLimited as e:
    print("429 on the very first request")
    show(e.headers)
    print("   body:", e.body)
except LLMError as e:
    print("error:", e)

if a.burst:
    print(f"\nburst: up to {a.burst} tiny requests back to back")
    t0 = time.perf_counter()
    for i in range(1, a.burst + 1):
        s = time.perf_counter()
        try:
            r = c.chat(msgs, max_tokens=5)
            print(f"  #{i:>3} ok  {(time.perf_counter() - s) * 1000:6.0f} ms  "
                  f"remaining-requests={r.headers.get('x-ratelimit-remaining-requests')}  "
                  f"remaining-tokens={r.headers.get('x-ratelimit-remaining-tokens')}")
        except RateLimited as e:
            print(f"  #{i:>3} 429 after {time.perf_counter() - t0:.1f} s of bursting")
            show(e.headers)
            print("   body:", e.body)
            break
        except LLMError as e:
            print(f"  #{i:>3} error: {e}")
            break
    else:
        print("  no 429 within the burst: the per-minute request limit is higher than", a.burst)
