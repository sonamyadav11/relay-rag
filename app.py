"""The Relay: ask questions about three research papers.   Run:   streamlit run app.py

It uses the same pipeline and gateway as the command-line tools, so what you see here is what the load tests measured.
The sidebar starts in Demo mode (a fake model, free). Switch to Live to use your Groq key and tokens.
"""
import math
import os
import time

import streamlit as st

from agent import AgentPipeline
from gateway import Gateway, Shed
from hybrid import HybridRetriever
from llm import FakeLLM, GroqClient, LLMError, RateLimited
from pipeline import CITE_RE, Config, Pipeline
from rate_limit_handler import PatienceExceeded, RateLimitHandler
from retrieval import RetrievalSetting, load_papers

st.set_page_config(page_title="The Relay", page_icon="📚", layout="centered")
st.markdown("<style>.stAppDeployButton{display:none}</style>", unsafe_allow_html=True)

TEXT_DIR = os.environ.get("RELAY_TEXT_DIR")        # optional: point at another folder of paper text

EXAMPLES = [
    "What is multi-head attention in the Transformer?",
    "How does Moshi handle overlapping speech?",
    "What does the ratio loss do in H-Net?",
    "What is the weather in Paris today?",
]
LOAD_PRESETS = {
    "Recommended: reuse repeated questions": dict(cache=True, coalesce=True, admission=False),
    "Off: every question goes to the model": dict(cache=False, coalesce=False, admission=False),
    "Strict: also turn people away early when the wait would be too long": dict(cache=True, coalesce=True, admission=True),
}
SERVED = {"model": "a fresh model call", "cache": "memory (no model call)",
          "coalesced": "shared with an identical question already in progress"}


@st.cache_resource(show_spinner="Loading the papers...")
def get_retriever(search):
    papers = load_papers(TEXT_DIR) if TEXT_DIR else load_papers()
    return HybridRetriever(papers, RetrievalSetting(180, 30, 5, False, False, paper_boost=0.5), mode=search)


@st.cache_resource(show_spinner=False)
def get_stack(mode, cache, coalesce, admission, agent, search):
    """One shared pipeline per setting, so every visitor of this page shares one cache and one rate limiter."""
    retr = get_retriever(search)
    client = FakeLLM() if mode == "demo" else GroqClient()
    handler = RateLimitHandler(client, tpm=8000, pace=True, max_retries=4, retry_mode="retry-after")
    pipe = (AgentPipeline if agent else Pipeline)(retr, handler, Config(query_mode="question"))
    return Gateway(pipe, handler, cache=cache, coalesce=coalesce, admission=admission), handler, retr


def friendly_error(exc, patience_s):
    """What the person sees when no answer can be given. Honest about why, and says when to retry."""
    if isinstance(exc, Shed):
        return (f"We're at capacity, and I can't answer inside the time you'd wait, so I'm saying so now instead of "
                f"keeping you waiting. Please ask again in about {max(1, math.ceil(exc.retry_after))} seconds.")
    if isinstance(exc, PatienceExceeded) and exc.cause == "queue":
        return "We're very busy, so the wait for your turn would be longer than you'd want. Please ask again in a minute."
    if isinstance(exc, (PatienceExceeded, RateLimited)):
        return (f"This was taking longer than {patience_s:.0f} seconds, so I stopped. "
                "Nothing is wrong with your question. Please ask again in a minute.")
    if isinstance(exc, LLMError):
        return f"The model service had a problem ({exc}). Please try again."
    return f"Something went wrong on our side: {exc}"


def numbered_answer(answer):
    """Turn the raw citation tags [1706.03762v7#6|p2] into readable numbers [1]; returns (text, ids in order)."""
    order = []

    def number(m):
        cid = m.group(1)
        if cid not in order:
            order.append(cid)
        return f" **[{order.index(cid) + 1}]**"
    return CITE_RE.sub(number, answer), order


def use_example(text):
    st.session_state["q"] = text


# ---------------- sidebar: only what a visitor needs ----------------
with st.sidebar:
    st.header("📚 The Relay")
    mode_label = st.radio("Model", ["Demo (free, fake model)", "Live (real Groq)"], index=0,
                          help="Demo shows how the page works without spending anything. Live answers for real and uses your Groq tokens.")
    mode = "demo" if mode_label.startswith("Demo") else "real"
    if mode == "real" and not os.getenv("GROQ_API_KEY"):
        st.error("No Groq key found. Add GROQ_API_KEY to your .env file, or switch to Demo.")
        st.stop()

    with st.expander("Advanced (you can ignore these)"):
        preset = st.selectbox("When many people ask at once", list(LOAD_PRESETS),
                              help="Recommended is what I measured: identical questions are answered once and shared.")
        use_agent = st.checkbox("Split multi-part questions", value=False,
                                help="Plans and searches each part separately. Slower and uses more tokens. Not measured on the real model.")
        search_label = st.selectbox("Search method", ["Keywords (recommended)", "Keywords + meaning (experimental)"],
                                    help="The experimental one did not beat keyword search in my tests and needs `pip install fastembed`.")
        patience_s = st.slider("How long I'll wait (seconds)", 5, 90, 30)
    load = LOAD_PRESETS[preset]
    search = "bm25" if search_label.startswith("Keywords (") else "hybrid"

try:
    gw, handler, retriever = get_stack(mode, load["cache"], load["coalesce"], load["admission"], use_agent, search)
except Exception as e:                                           # noqa: BLE001
    st.error(f"Could not start with '{search_label}': {e}")
    st.stop()
chunks_by_id = {c.chunk_id: c for c in retriever.chunks}

# ---------------- main page ----------------
st.title("📚 The Relay")
st.caption("Ask about three research papers: **Attention Is All You Need**, **Moshi** and **H-Net**. "
           "Every answer cites its sources and is checked against them. If the papers don't say, it says so.")

st.write("Try an example:")
cols = st.columns(2)
for i, ex in enumerate(EXAMPLES):
    cols[i % 2].button(ex, key=f"ex{i}", on_click=use_example, args=(ex,), use_container_width=True)

with st.form("ask"):
    question = st.text_input("Your question", key="q", placeholder="e.g. Why does the Transformer scale dot products by sqrt(d_k)?")
    ask = st.form_submit_button("Ask", type="primary")

if ask and question.strip():
    t0 = time.monotonic()
    handler.set_deadline(t0 + patience_s)
    try:
        with st.spinner("Searching the papers, writing, and checking the answer..."):
            st.session_state["last"] = ("ok", question.strip(), gw.run(question.strip(), patience_s=patience_s))
    except Exception as e:                                       # noqa: BLE001 - show every failure kindly
        st.session_state["last"] = ("err", question.strip(), friendly_error(e, patience_s))

last = st.session_state.get("last")
if last:
    kind, asked, res = last
    st.divider()
    st.markdown(f"**Question:** {asked}")
    if kind == "err":
        st.warning(res)
    else:
        text, order = numbered_answer(res.answer)
        if res.status == "answered":
            st.success("Answered, and every citation was checked against the papers", icon="✅")
        else:
            st.info("The papers don't answer this, so I won't guess", icon="ℹ️")
        with st.container(border=True):
            st.markdown(text)
        if res.status != "answered" and res.refusal_reason:
            st.caption(f"Why: {res.refusal_reason}")

        cited = [(cid, page, title) for cid, page, title in res.citations]
        ordered = sorted(cited, key=lambda c: order.index(c[0]) if c[0] in order else len(order))
        if ordered:
            st.markdown("**Sources**")
            for n, (cid, page, title) in enumerate(ordered, start=1):
                with st.expander(f"[{n}]  {title}, page {page}"):
                    ch = chunks_by_id.get(cid)
                    st.write(ch.text if ch else "(passage not found)")

        st.caption(f"⏱ {res.total_ms / 1000:.1f} s  ·  🔢 {res.tokens_in + res.tokens_out:,} tokens  ·  "
                   f"🤖 {res.llm_calls} model call{'s' if res.llm_calls != 1 else ''}  ·  "
                   + ("no model call was needed (the search found too little)" if res.llm_calls == 0 and res.source == "model"
                      else f"served by {SERVED.get(res.source, res.source)}")
                   + ("  ·  cheaper mode used because of load" if res.degraded else ""))
        with st.expander("How this answer was made"):
            st.write("**Searched for:**", res.query or "(n/a)")
            st.write("**Passages retrieved:**", ", ".join(f"{cid} (p{pg})" for cid, pg in res.retrieved) or "(none)")
            for s in res.steps:
                st.write(f"- {s['name']}: {s['ms']:.0f} ms")

# Drawn last, so it counts the question that was just answered (the sidebar is filled after the page is processed).
with st.sidebar:
    with st.expander("System status"):
        s = gw.stats
        c1, c2 = st.columns(2)
        c1.metric("Fresh answers", s["model"], help="Answers written by the model for this question.")
        c2.metric("From memory", s["cache_hit"], help="Repeated questions answered without the model.")
        c1.metric("Shared answers", s["coalesced"], help="Identical questions answered together by one model call.")
        c2.metric("Turned away", s["shed"], help="People told at once that the wait would be too long.")