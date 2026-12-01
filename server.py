"""The Relay as a web API, with a controlled line in front of the model.

    python server.py --mode demo                          # fake model, free, to see the behaviour
    python server.py --mode real --max-inflight 2         # real Groq (uses your tokens and your .env key)
    python server.py --mode real --base-url http://127.0.0.1:8099/v1    # the local stand-in service

    POST /ask   {"question": "...", "patience_s": 30}
        200  answered or refused (see "status"), with sources, tokens, queue_wait_ms and where it was served from
        429  too many people: the line is full (Retry-After header says when to come back), or the provider says wait
        504  you waited longer than your patience, so we stopped instead of keeping you waiting
    GET  /stats    how many are running, waiting, rejected, shared, and the average wait
    GET  /health
"""
import argparse
import asyncio
import dataclasses
import math

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from dispatcher import Dispatcher, Expired, QueueFull
from gateway import Shed
from llm import LLMError, RateLimited
from rate_limit_handler import PatienceExceeded


def friendly(exc, patience_s):
    """-> (http status, retry_after seconds or None, message for the person)."""
    if isinstance(exc, QueueFull):
        return 429, exc.retry_after, (f"We're at capacity right now. Nothing is wrong with your question. "
                                      f"Please ask again in about {exc.retry_after} seconds.")
    if isinstance(exc, Shed):
        ra = max(1, math.ceil(exc.retry_after))
        return 429, ra, (f"We're at capacity and I can't answer inside the time you'd wait, so I'm telling you now "
                         f"instead of keeping you waiting. Please ask again in about {ra} seconds.")
    if isinstance(exc, RateLimited):
        ra = getattr(exc, "retry_after", None)
        if (ra or 0) >= 60:
            return 429, int(ra), (f"I've reached today's usage limit. Nothing you typed is lost. "
                                  f"Please ask again in about {max(1, math.ceil(ra / 60))} minutes.")
        return 429, int(ra or 5), "The model service is busy. Please ask again in a few seconds."
    if isinstance(exc, PatienceExceeded) and exc.cause == "queue":      # refused at once: the wait for a turn was too long
        return 429, 60, ("We're very busy right now and the wait for your turn would be longer than you'd want, so I'm "
                         "telling you straight away instead of keeping you waiting. Nothing is wrong with your "
                         "question. Please ask again in a minute.")
    if isinstance(exc, (Expired, PatienceExceeded, asyncio.TimeoutError)):
        return 504, None, (f"This was taking longer than {patience_s:.0f} seconds, so I stopped rather than keep you "
                           "waiting. Nothing is wrong with your question. Please ask again in a minute.")
    if isinstance(exc, LLMError):
        return 502, None, "The model service had a problem. Please try again."
    return 500, None, "Something went wrong on our side. Please try again."


def body_of(res):
    return {"status": res.status, "answer": res.answer,
            "citations": [{"chunk": c, "page": p, "paper": t} for c, p, t in res.citations],
            "refusal_reason": res.refusal_reason, "served_by": res.source, "degraded": res.degraded,
            "total_ms": round(res.total_ms), "queue_wait_ms": round(getattr(res, "queue_wait_ms", 0.0)),
            "tokens_in": res.tokens_in, "tokens_out": res.tokens_out, "llm_calls": res.llm_calls,
            "retries": res.retries}


def create_app(dispatcher, gateway=None, handler=None):
    app = FastAPI(title="The Relay")

    @app.get("/health")
    def health():
        return {"ok": True}

    @app.get("/stats")
    def stats():
        out = {"dispatcher": dispatcher.snapshot()}
        if gateway is not None:
            out["gateway"] = dict(gateway.stats)
        if handler is not None:
            out["rate_limiter_waiting"] = handler.waiting
        return out

    @app.post("/ask")
    async def ask(body: dict):
        question = str(body.get("question", "")).strip()
        patience = float(body.get("patience_s", 30.0))
        if not question:
            return JSONResponse({"error": "empty_question", "message": "Please type a question."}, status_code=400)
        try:
            fut = dispatcher.submit(question, patience)
        except QueueFull as e:
            code, ra, msg = friendly(e, patience)
            return JSONResponse({"error": "queue_full", "message": msg, "retry_after_s": ra},
                                status_code=code, headers={"Retry-After": str(ra)})
        try:
            res = await asyncio.wait_for(asyncio.wrap_future(fut), timeout=patience)
        except Exception as e:                                    # noqa: BLE001 - mapped to an honest reply
            fut.cancel()
            code, ra, msg = friendly(e, patience)
            headers = {"Retry-After": str(ra)} if ra else {}
            return JSONResponse({"error": type(e).__name__, "message": msg, "retry_after_s": ra},
                                status_code=code, headers=headers)
        return body_of(res)

    return app


def build(a):
    from gateway import Gateway
    from hybrid import HybridRetriever
    from llm import FakeLLM, GroqClient
    from pipeline import Config, Pipeline
    from rate_limit_handler import RateLimitHandler
    from retrieval import RetrievalSetting, load_papers

    papers = load_papers(a.text_dir) if a.text_dir else load_papers()
    retr = HybridRetriever(papers, RetrievalSetting(180, 30, 5, False, False, paper_boost=a.paper_boost), mode="bm25")
    client = FakeLLM() if a.mode == "demo" else GroqClient(base_url=a.base_url)
    handler = RateLimitHandler(client, tpm=a.tpm, pace=True, max_retries=4, retry_mode="retry-after")
    pipe = Pipeline(retr, handler, Config(query_mode="question"))
    # The dispatcher shares identical in-flight questions itself, so the gateway only keeps the cache (and optional admission).
    gw = Gateway(pipe, handler, cache=not a.no_cache, coalesce=False, admission=a.admission)
    disp = Dispatcher(gw, handler, max_inflight=a.max_inflight, max_queue=a.max_queue, coalesce=not a.no_coalesce)
    return create_app(disp, gw, handler)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["demo", "real"], default="demo", help="demo = fake model, real = Groq (or --base-url)")
    ap.add_argument("--base-url", default=None, help="e.g. http://127.0.0.1:8099/v1 for the stand-in")
    ap.add_argument("--text-dir", default=None)
    ap.add_argument("--max-inflight", type=int, default=4, help="how many requests are processed at once")
    ap.add_argument("--max-queue", type=int, default=50, help="how many more may wait in line before we say 'busy'")
    ap.add_argument("--tpm", type=int, default=8000)
    ap.add_argument("--paper-boost", type=float, default=0.5)
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--no-coalesce", action="store_true")
    ap.add_argument("--admission", action="store_true")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    import uvicorn
    print(f"The Relay API on http://{a.host}:{a.port}  mode={a.mode}  max_inflight={a.max_inflight}  max_queue={a.max_queue}")
    uvicorn.run(build(a), host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()