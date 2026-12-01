"""Model client. Talks to any OpenAI-compatible /chat/completions endpoint, so the same code works against
Groq (real) and against the stand-in service later. Streams, so time to first token is measurable.

    export GROQ_API_KEY=...            # never commit this
    export LLM_BASE_URL=https://api.groq.com/openai/v1   (default)
    export LLM_MODEL=<a Groq model id>  (check Groq's current model list / limits page)
"""
import json
import os
import time
from dataclasses import dataclass, field

import requests

try:  # read variables from the .env file next to this script, if python-dotenv is installed
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"), override=True)
except ImportError:
    pass


class RateLimited(Exception):
    def __init__(self, retry_after, headers, body=""):
        super().__init__(f"429 retry_after={retry_after}")
        self.retry_after, self.headers, self.body = retry_after, headers, body


class LLMError(Exception):
    pass


@dataclass
class LLMResult:
    text: str
    first_token_ms: float
    total_ms: float
    tokens_in: int
    tokens_out: int
    headers: dict = field(default_factory=dict)


class GroqClient:
    def __init__(self, base_url=None, api_key=None, model=None, timeout=60):
        self.base_url = (base_url or os.getenv("LLM_BASE_URL") or "https://api.groq.com/openai/v1").rstrip("/")
        self.api_key = api_key or os.getenv("GROQ_API_KEY", "")
        self.model = model or os.getenv("LLM_MODEL") or "llama-3.1-8b-instant"
        self.timeout = timeout

    def chat(self, messages, max_tokens=400, temperature=0.0, on_token=None):
        payload = {"model": self.model, "messages": messages, "max_tokens": max_tokens,
                   "temperature": temperature, "stream": True,
                   "stream_options": {"include_usage": True}}
        # Reasoning models: set LLM_REASONING_EFFORT in .env (qwen: none/low/medium/high, gpt-oss: low/medium/high)
        effort = os.getenv("LLM_REASONING_EFFORT", "").strip()
        if effort:
            payload["reasoning_effort"] = effort
        if self.model.startswith("openai/gpt-oss"):
            payload["include_reasoning"] = False   # keep the reasoning text out of the reply
        t0 = time.perf_counter()
        try:
            r = requests.post(
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json=payload,
                stream=True, timeout=self.timeout,
            )
        except requests.Timeout as e:
            raise LLMError("timeout") from e
        except requests.RequestException as e:
            raise LLMError(f"network: {e}") from e
        hdrs = {k.lower(): v for k, v in r.headers.items()}
        if r.status_code == 429:
            ra = hdrs.get("retry-after")
            raise RateLimited(float(ra) if ra else None, hdrs, r.text[:500])
        if r.status_code >= 400:
            raise LLMError(f"http {r.status_code}: {r.text[:300]}")
        text, first, usage = [], None, {}
        try:
            for line in r.iter_lines(decode_unicode=True):
                if not line or not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                obj = json.loads(payload)
                if obj.get("usage"):
                    usage = obj["usage"]
                elif obj.get("x_groq", {}).get("usage"):
                    usage = obj["x_groq"]["usage"]
                for ch in obj.get("choices", []):
                    piece = (ch.get("delta") or {}).get("content")
                    if piece:
                        if first is None:
                            first = (time.perf_counter() - t0) * 1000
                        text.append(piece)
                        if on_token:
                            on_token(piece)
        except requests.RequestException as e:
            raise LLMError(f"stream: {e}") from e
        total = (time.perf_counter() - t0) * 1000
        out = "".join(text)
        if not out.strip():
            raise LLMError("empty reply (a reasoning model may have used up max_tokens thinking; "
                           "lower LLM_REASONING_EFFORT or raise max_tokens)")
        return LLMResult(out, first if first is not None else total, total,
                         usage.get("prompt_tokens", 0), usage.get("completion_tokens", max(1, len(out) // 4)), hdrs)


class FakeLLM:
    """Offline model for plumbing tests only (NOT the load-test stand-in). Echoes the first passage sentence."""
    model = "fake"

    def chat(self, messages, max_tokens=400, temperature=0.0, on_token=None):
        t0 = time.perf_counter()
        sys_txt, user = messages[0]["content"], messages[-1]["content"]
        if "DECOMPOSE" in sys_txt:
            import re
            q = user.split("QUESTION:")[-1].strip().rstrip("?")
            parts = [x.strip() for x in re.split(r",? and |, ", q) if len(x.split()) >= 3]
            out = "\n".join(parts[:3]) if len(parts) >= 2 else q
        elif "REWRITE" in sys_txt:
            out = user.split("QUESTION:")[-1].strip().split("\n")[0]
        else:
            import re
            m = re.search(r"\[(\S+?#\d+)\|p(\d+)\]\s*(.+?)(?:\n|$)", user)
            if "Mixture of Experts" in user or not m:
                out = "NOT_IN_PAPERS"
            else:
                out = f"{m.group(3)[:160]} [{m.group(1)}|p{m.group(2)}]"
        if on_token:
            on_token(out)
        ms = (time.perf_counter() - t0) * 1000
        return LLMResult(out, ms, ms, len(user) // 4, len(out) // 4)
