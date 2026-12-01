"""The RAG pipeline. Five steps, one tool call, one branch and one loop:

 1 understand : model call - turn the question into a short keyword query            (LLM)
 2 retrieve   : search the three papers                                              (TOOL)
 3 decide     : enough evidence?  yes -> draft | weak -> LOOP once, widen search | still weak -> REFUSE (BRANCH)
 4 draft      : model call - answer ONLY from passages, cite [paper_id#chunk|pPAGE]  (LLM, streamed)
 5 verify     : code check - cited chunks exist and the answer is supported by them; else refuse

Every step is timed, so a slow request can later be split into waiting / working / retrying.
"""
import re
import time
from dataclasses import dataclass, field

from retrieval import Retriever, tokenize

REFUSAL = "The three papers I have do not say this, so I can't answer it from them."

REWRITE_SYS = (
    "REWRITE. Turn the user's question into a short search query of the most important technical keywords "
    "(max 12 words). Output only the keywords."
)
DRAFT_SYS = (
    "You answer questions using ONLY the numbered passages given. Rules: "
    "1) Every factual sentence must end with a citation like [1706.03762v7#12|p5] copied exactly from the passage tag. "
    "2) If the passages do not contain the answer, reply with exactly: NOT_IN_PAPERS. "
    "3) Never use outside knowledge. Do not guess numbers. Be concise (max 120 words)."
)

CITE_RE = re.compile(r"\[([0-9]{4}\.[0-9]{5}v\d+#\d+)\|p(\d+)\]")


@dataclass
class Config:
    min_coverage: float = 0.5      # share of question terms that must appear in retrieved text
    min_support: float = 0.35      # share of answer content terms that must appear in cited chunks
    widen_factor: int = 2          # on weak retrieval, fetch this many times more pieces (the loop)
    max_passage_words: int = 400   # hard cap on a passage handed to the model (token guard)
    draft_max_tokens: int = 500
    # First token = when the person first sees text of the FINAL reply.
    # False: hold the draft until verify passes (never shows an unchecked answer; first token ~ total time).
    # True : show the draft as it streams and verify afterwards (fast first token, but an unverified answer can be shown).
    stream_before_verify: bool = False
    # What we search with: "question" (no rewrite call, fastest), "rewrite" (model keywords only),
    # "both" (question + model keywords). Measured: rewrite-only lost the Moshi "200ms in practice" page.
    query_mode: str = "both"


@dataclass
class Result:
    question: str
    status: str                    # answered | refused
    answer: str
    citations: list = field(default_factory=list)   # [(chunk_id, page, paper title)]
    refusal_reason: str = ""
    steps: list = field(default_factory=list)       # [{name, start, end, ms, tokens_in, tokens_out}]
    tokens_in: int = 0
    tokens_out: int = 0
    first_token_ms: float = 0.0    # from request start to first token of the final answer
    total_ms: float = 0.0
    llm_calls: int = 0
    draft: str = ""                # what the model wrote before the verify step (kept even if verify rejects it)
    retries: int = 0               # 429 retries across all model calls of this request
    wait_ms: float = 0.0           # time spent waiting (pacing queue + retry sleeps)
    pace_wait_ms: float = 0.0      # ... of which: our own queue (token bucket)
    retry_wait_ms: float = 0.0     # ... of which: sleeping between retries
    degraded: bool = False         # answered in the cheaper limit-pressure mode (fewer chunks)
    query: str = ""                                  # the keywords the pipeline actually searched with
    retrieved: list = field(default_factory=list)    # [(chunk_id, page)] handed to the model
    source: str = "model"          # model | cache | coalesced (set by gateway.py; "who paid for this answer")


class Pipeline:
    def __init__(self, retriever: Retriever, llm, cfg: Config = None, degraded=lambda: False):
        self.r, self.llm, self.cfg = retriever, llm, cfg or Config()
        self.degraded = degraded    # hook for limit-pressure mode, used in the load-test phase

    # -- helpers ---------------------------------------------------------
    def _step(self, res, name, t_req0, fn):
        s = time.perf_counter()
        out = fn()
        e = time.perf_counter()
        res.steps.append({"name": name, "start_ms": (s - t_req0) * 1000, "end_ms": (e - t_req0) * 1000,
                          "ms": (e - s) * 1000})
        return out

    def _call_llm(self, res, messages, max_tokens, on_token=None):
        try:
            r = self.llm.chat(messages, max_tokens=max_tokens, on_token=on_token)
        except Exception as e:   # keep retry/wait counts even when the request finally fails
            res.retries += getattr(e, "retries", 0)
            res.wait_ms += getattr(e, "wait_ms", 0.0)
            res.pace_wait_ms += getattr(e, "pace_wait_ms", 0.0)
            res.retry_wait_ms += getattr(e, "retry_wait_ms", 0.0)
            e.retries, e.wait_ms = res.retries, res.wait_ms
            e.pace_wait_ms, e.retry_wait_ms = res.pace_wait_ms, res.retry_wait_ms
            raise
        res.retries += getattr(r, "retries", 0)
        res.wait_ms += getattr(r, "wait_ms", 0.0)
        res.pace_wait_ms += getattr(r, "pace_wait_ms", 0.0)
        res.retry_wait_ms += getattr(r, "retry_wait_ms", 0.0)
        res.tokens_in += r.tokens_in
        res.tokens_out += r.tokens_out
        res.llm_calls += 1
        return r

    def _passages(self, hits):
        lines = []
        for _, c in hits:
            words = c.text.split()[: self.cfg.max_passage_words]
            lines.append(f"[{c.chunk_id}|p{c.page}] ({c.title}) {' '.join(words)}")
        return "\n\n".join(lines)

    # -- the pipeline ----------------------------------------------------
    def run(self, question, on_token=None):
        t0 = time.perf_counter()
        res = Result(question, "refused", REFUSAL)
        cfg = self.cfg

        # 1 understand (skipped when the system is under limit pressure: saves one call)
        deg = self.degraded()      # limit pressure: skip the rewrite call and fetch only 3 chunks (cheaper, weaker)
        res.degraded = deg
        if deg or cfg.query_mode == "question":
            query = question
            res.steps.append({"name": "understand(skipped)", "start_ms": 0, "end_ms": 0, "ms": 0})
        else:
            def understand():
                r = self._call_llm(res, [{"role": "system", "content": REWRITE_SYS},
                                         {"role": "user", "content": f"QUESTION: {question}"}], 80)
                return (r.text.strip() or question)
            query = self._step(res, "understand", t0, understand)
            if cfg.query_mode == "both":
                query = f"{question} {query}"

        res.query = query

        # 2 retrieve (tool call)
        hits, diag = self._step(res, "retrieve", t0, lambda: self.r.search(query, 3 if deg else None))

        # 3 decide: answer / widen (loop) / refuse (branch)
        def weak(d):
            return d["coverage"] < cfg.min_coverage or d["top_score"] <= 0
        if weak(diag):
            wide_k = self.r.setting.top_k * cfg.widen_factor
            hits2, diag2 = self._step(res, "retrieve(widen)", t0, lambda: self.r.search(question + " " + query, wide_k))
            if weak(diag2):
                res.refusal_reason = f"weak retrieval (coverage={diag2['coverage']:.2f})"
                return self._finish(res, t0, first=None)
            hits = hits2[: self.r.setting.top_k + 2]     # keep the prompt small even after widening

        res.retrieved = [(c.chunk_id, c.page) for _, c in hits]

        # 4 draft
        first = {}

        def tok(piece):
            first.setdefault("t", (time.perf_counter() - t0) * 1000)
            if on_token:
                on_token(piece)

        def draft():
            return self._call_llm(res, [{"role": "system", "content": DRAFT_SYS},
                                        {"role": "user", "content": f"PASSAGES:\n{self._passages(hits)}\n\nQUESTION: {question}"}],
                                  cfg.draft_max_tokens, on_token=tok)
        r = self._step(res, "draft", t0, draft)
        text = r.text.strip()
        res.draft = text

        if "NOT_IN_PAPERS" in text:
            res.refusal_reason = "model found no answer in passages"
            return self._finish(res, t0, first=None)   # person sees the refusal text only at the end

        # 5 verify
        ok, why, cites = self._step(res, "verify", t0, lambda: self._verify(text, hits))
        if not ok:
            res.refusal_reason = f"verification failed: {why}"
            return self._finish(res, t0, first=None)
        res.status, res.answer, res.citations = "answered", text, cites
        return self._finish(res, t0, first=first.get("t") if cfg.stream_before_verify else None)

    def _verify(self, text, hits):
        by_id = {c.chunk_id: c for _, c in hits}
        found = CITE_RE.findall(text)
        if not found:
            return False, "no citations", []
        cites, cited_tokens = [], set()
        for cid, page in found:
            if cid not in by_id:
                return False, f"cited unknown passage {cid}", []
            c = by_id[cid]
            if cid not in [x[0] for x in cites]:
                cites.append((cid, c.page, c.title))
            cited_tokens |= set(c.tokens)
        body = set(tokenize(CITE_RE.sub("", text), stem_words=self.r.setting.stem))   # same processing as the chunks
        if body and len(body & cited_tokens) / len(body) < self.cfg.min_support:
            return False, "answer not supported by cited passages", []
        return True, "", cites

    def _finish(self, res, t0, first):
        res.total_ms = (time.perf_counter() - t0) * 1000
        res.first_token_ms = first if first is not None else res.total_ms
        return res