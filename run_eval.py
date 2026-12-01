"""Run the question set through the pipeline, grade each answer, and log every request to results.csv.

    python run_eval.py                              # default setting, real Groq model
    python run_eval.py --fake --text-dir <dir>      # offline plumbing test
    python run_eval.py --chunk 120 --k 4 --rerank   # another retrieval setting (for Table 3)
    python run_eval.py --limit 3                    # only the first 3 questions (saves your daily quota)

Grading is a first pass done by code (see grade()). Always skim answers_log.jsonl by hand and fix grades
you disagree with: keyword matching is crude and you should say so in your report.
"""
import argparse
import json
import math
import statistics
import time
import uuid
from datetime import datetime, timezone

from agent import AgentPipeline
from llm import FakeLLM, GroqClient, LLMError, RateLimited
from pipeline import Config, Pipeline
from rate_limit_handler import RateLimitHandler
from results_log import append_row
from retrieval import RetrievalSetting, Retriever, load_papers


def grade(q, res):
    refused = res.status == "refused"
    if not q["answerable"]:
        return "refused_correctly" if refused else "wrong"
    if refused:
        return "refused_wrongly"
    text = res.answer.lower()
    cited_ok = any(c[0].startswith(q["expected_paper"]) for c in res.citations)
    kw_ok = all(any(alt.strip().lower() in text for alt in kw.split("|")) for kw in q["expected_keywords"])
    return "correct" if (cited_ok and kw_ok) else "wrong"


def pct(vals, p):
    vals = sorted(vals)   # nearest-rank: the ceil(p/100*n)-th smallest value (same method as make_tables.py)
    return vals[max(0, math.ceil(p / 100 * len(vals)) - 1)] if vals else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default="questions.json")
    ap.add_argument("--out", default="results.csv")
    ap.add_argument("--scenario", default="quality_eval")
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--text-dir", default=None)
    ap.add_argument("--chunk", type=int, default=180)
    ap.add_argument("--overlap", type=int, default=30)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--rerank", action="store_true")
    ap.add_argument("--sections", action="store_true", help="section-aware chunks")
    ap.add_argument("--header", action="store_true", help="title + section header on every chunk (search only)")
    ap.add_argument("--paper-boost", type=float, default=0.0, help="boost chunks of the paper named in the question, e.g. 0.5")
    ap.add_argument("--drop-junk", action="store_true", help="leave out number-only chunks")
    ap.add_argument("--stem", action="store_true", help="match word stems (fine-tune ~ fine-tuning)")
    ap.add_argument("--base-url", default=None, help="send model calls to the stand-in, e.g. http://127.0.0.1:8099/v1")
    ap.add_argument("--pace", choices=["on", "off"], default="on", help="token-bucket pacing before each call")
    ap.add_argument("--max-retries", type=int, default=4, help="retries on a 429 (0 = give up at once)")
    ap.add_argument("--tpm", type=int, default=8000, help="your measured tokens-per-minute limit")
    ap.add_argument("--query-mode", choices=["question", "rewrite", "both"], default="both")
    ap.add_argument("--sleep", type=float, default=3.0, help="seconds between questions (gentle on the rate limit)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--agent", action="store_true", help="multi-part questions: plan, search each part, merge")
    a = ap.parse_args()

    setting = RetrievalSetting(a.chunk, a.overlap, a.k, a.rerank, a.stem, a.sections, a.header, a.paper_boost, a.drop_junk)
    papers = load_papers(a.text_dir) if a.text_dir else load_papers()
    llm = FakeLLM() if a.fake else RateLimitHandler(GroqClient(base_url=a.base_url), tpm=a.tpm, pace=(a.pace == "on"),
                                                  max_retries=a.max_retries)
    pipe = (AgentPipeline if a.agent else Pipeline)(Retriever(papers, setting), llm, Config(query_mode=a.query_mode))
    source = "fake-test" if a.fake else ("stand-in" if a.base_url else "real")
    if a.fake and a.out == "results.csv":
        a.out = "results_fake_test.csv"   # plumbing tests must never pollute the real results file
    questions = json.load(open(a.questions, encoding="utf-8"))[: a.limit]

    grades, ttft, total, tok = [], [], [], []
    with open("answers_log.jsonl", "a", encoding="utf-8") as alog:
        for i, q in enumerate(questions):
            start = datetime.now(timezone.utc).isoformat()
            row = {"request_id": uuid.uuid4().hex[:10], "scenario": a.scenario, "source": source,
                   "start_time": start, "retries": 0,
                   "retrieval_setting": f"{setting.name}_{a.query_mode}{'_agent' if a.agent else ''}"}
            t0 = time.perf_counter()
            try:
                res = pipe.run(q["question"])
                g = grade(q, res)
                row.update(first_token_ms=round(res.first_token_ms, 1), total_ms=round(res.total_ms, 1),
                           status="ok", retries=res.retries, tokens_in=res.tokens_in,
                           tokens_out=res.tokens_out, answer_grade=g)
                grades.append(g); ttft.append(res.first_token_ms); total.append(res.total_ms)
                tok.append(res.tokens_in + res.tokens_out)
                alog.write(json.dumps({"id": q["id"], "setting": setting.name, "grade": g, "status": res.status,
                                       "question": q["question"], "answer": res.answer,
                                       "citations": res.citations, "reason": res.refusal_reason,
                                       "query": res.query, "retrieved": res.retrieved,
                                       "draft": res.draft}) + "\n")
                print(f"{q['id']}: {g:<18} {res.total_ms:7.0f} ms  {res.tokens_in + res.tokens_out:5d} tokens")
            except RateLimited as e:
                ms = (time.perf_counter() - t0) * 1000
                row.update(first_token_ms=round(ms, 1), total_ms=round(ms, 1), status="rate_limited",
                           retries=getattr(e, "retries", 0), tokens_in=0, tokens_out=0, answer_grade="")
                print(f"{q['id']}: RATE LIMITED retry-after={e.retry_after} headers="
                      f"{ {k: v for k, v in e.headers.items() if 'limit' in k or 'remaining' in k or 'reset' in k or 'retry' in k} }")
            except LLMError as e:
                ms = (time.perf_counter() - t0) * 1000
                st = "timeout" if str(e).startswith("timeout") else "error"
                row.update(first_token_ms=round(ms, 1), total_ms=round(ms, 1), status=st,
                           tokens_in=0, tokens_out=0, answer_grade="")
                print(f"{q['id']}: {st.upper()} {e}")
            append_row(row, a.out)
            if i < len(questions) - 1:
                time.sleep(a.sleep)

    n = len(grades)
    if n:
        print(f"\nsetting {setting.name} | {n} graded | " +
              " ".join(f"{g}={grades.count(g)}" for g in ["correct", "wrong", "refused_correctly", "refused_wrongly"]))
        print(f"tokens/answer mean={statistics.mean(tok):.0f} | first token p50={pct(ttft, 50):.0f} ms | "
              f"total p50={pct(total, 50):.0f} ms")
    print(f"rows appended to {a.out}; full answers in answers_log.jsonl (check the grades by hand)")


if __name__ == "__main__":
    main()