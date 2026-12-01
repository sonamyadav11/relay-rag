"""Chunking and retrieval over the paper library (pure Python, no dependencies).

A RetrievalSetting is the experiment knob for Table 3:
    chunk_words : size of each piece
    overlap     : words shared between neighbouring pieces
    top_k       : how many pieces are handed to the model
    rerank      : cheap re-ranking of the BM25 candidates (term coverage + phrase proximity)
"""
import json
import math
import pathlib
import re
from collections import Counter
from dataclasses import dataclass, field

TEXT_DIR = pathlib.Path(__file__).parent / "papers" / "text"

STOP = set("""a an the of in on at to for from by with and or but is are was were be been being this that these those
it its as into than then so such not no do does did how what which who whom whose why when where can could should would
may might will shall about over under between both each any all more most other some their there they them we our you
your i he she his her also using use used paper papers""".split())


@dataclass(frozen=True)
class RetrievalSetting:
    chunk_words: int = 180
    overlap: int = 30
    top_k: int = 5
    rerank: bool = False
    stem: bool = False          # match word stems: "fine-tune" ~ "fine-tuning", "practice" ~ "practical"
    sections: bool = False      # never let a chunk cross a section heading (see sections.py)
    header: bool = False        # search also sees "<paper title> | <section>" in front of every chunk (not shown to the model)
    paper_boost: float = 0.0    # >0: chunks of a paper NAMED in the question score (1 + boost) times higher (paper_aliases.json)
    drop_junk: bool = False     # leave out chunks that are mostly numbers (figure axes, table cells)

    @property
    def name(self):
        return (f"c{self.chunk_words}_k{self.top_k}_{'rr' if self.rerank else 'nr'}{'_st' if self.stem else ''}"
                f"{'_sec' if self.sections else ''}{'_hdr' if self.header else ''}"
                f"{'_pb' if self.paper_boost > 0 else ''}{'_dj' if self.drop_junk else ''}")


@dataclass
class Chunk:
    chunk_id: str
    paper_id: str
    title: str
    page: int          # 1-based page where the chunk starts
    text: str
    tokens: list = field(default_factory=list, repr=False)          # words of the text only (verification and the refuse gate use these)
    header: str = ""                                                # "<title> | <section>", used by search only
    section: str = ""                                               # section the chunk starts in (for display)
    search_tokens: list = field(default_factory=list, repr=False)   # words of header + text (BM25 uses these when present)


def stem(w):
    """Tiny rule-based stemmer (no libraries). Crude on purpose: it only has to make both sides of a match agree.
    practice/practical -> practic, fine-tune/fine-tuning -> fin tun, full/fully -> ful, route/routing -> rout."""
    if len(w) <= 3 or w.isdigit():
        return w
    if w.endswith("ies") and len(w) > 4:     # latencies -> latency
        return w[:-3] + "y"
    for suf in ("ational", "ization", "ations", "ation", "ingly", "edly", "ing", "ed", "ly", "al", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            w = w[: -len(suf)]
            break
    if len(w) >= 4 and w.endswith("e"):
        w = w[:-1]
    if len(w) >= 4 and w.endswith("ll"):
        w = w[:-1]
    return w


def tokenize(text, stem_words=False):
    text = text.lower()
    if not stem_words:   # original behaviour, kept identical so earlier results stay reproducible
        return [t for t in re.findall(r"[a-z0-9]+(?:[-'][a-z0-9]+)*", text) if t not in STOP]
    # stem mode: split hyphens too, so "full-duplex" becomes "full" + "duplex"
    return [stem(t) for t in re.findall(r"[a-z0-9]+", text) if t not in STOP and (len(t) > 1 or t.isdigit())]


def load_papers(text_dir=TEXT_DIR):
    papers = []
    for f in sorted(pathlib.Path(text_dir).glob("*.json")):
        papers.append(json.loads(f.read_text(encoding="utf-8")))
    if not papers:
        raise FileNotFoundError(f"No paper text in {text_dir}. Run fetch_papers.py first.")
    return papers


NUMERIC = re.compile(r"^[\d.,:%+\-()/]+$")


def is_junk(words):
    """True when more than half of the words are bare numbers: axis ticks and table cells, not prose."""
    return bool(words) and sum(1 for w in words if NUMERIC.match(w)) / len(words) > 0.5


def make_chunks(papers, setting):
    """Sliding word window; each chunk remembers the page it starts on.
    sections=True: the window restarts at every section heading, so a chunk never mixes two sections.
    header=True: the paper title (and section) is added to what search sees, not to what the model reads."""
    chunks = []
    step = max(1, setting.chunk_words - setting.overlap)
    for p in papers:
        if setting.sections:
            from sections import split_sections
            parts = [(sec["label"], sec["words"], sec["pages"]) for sec in split_sections(p)]
        else:
            words, word_page = [], []
            for pg, txt in enumerate(p["pages"], start=1):
                ws = [w for w in re.sub(r"\s+", " ", txt).strip().split(" ") if w]
                words += ws
                word_page += [pg] * len(ws)
            parts = [("", words, word_page)]
        i = 0
        for label, words, word_page in parts:
            for k, start in enumerate(range(0, max(1, len(words)), step)):
                piece = words[start:start + setting.chunk_words]
                if len(piece) < 20 and k > 0:
                    break
                if not piece:
                    break
                if setting.drop_junk and is_junk(piece):
                    continue
                text = " ".join(piece)
                head = ""
                if setting.header:
                    head = p["title"] + (f" | {label}" if label else "")
                chunks.append(Chunk(f"{p['paper_id']}#{i}", p["paper_id"], p["title"], word_page[start], text,
                                    tokenize(text, setting.stem), head, label,
                                    tokenize(head + " " + text, setting.stem) if head else []))
                i += 1
    return chunks


class Retriever:
    def __init__(self, papers, setting, k1=1.5, b=0.75):
        self.setting, self.k1, self.b = setting, k1, b
        self.chunks = make_chunks(papers, setting)
        self.df = Counter()
        for c in self.chunks:
            self.df.update(set(c.search_tokens or c.tokens))
        self.avgdl = sum(len(c.search_tokens or c.tokens) for c in self.chunks) / max(1, len(self.chunks))
        self.tf = [Counter(c.search_tokens or c.tokens) for c in self.chunks]

    def q_tokens(self, query):
        return tokenize(query, self.setting.stem)

    def _bm25(self, q_tokens, i):
        n, score, dl = len(self.chunks), 0.0, len(self.chunks[i].search_tokens or self.chunks[i].tokens)
        for t in set(q_tokens):
            f = self.tf[i].get(t, 0)
            if not f:
                continue
            idf = math.log(1 + (n - self.df[t] + 0.5) / (self.df[t] + 0.5))
            score += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
        return score

    def _rerank(self, q_tokens, cands):
        """Cheap, no extra model call: reward chunks that cover many distinct query terms and
        contain query bigrams next to each other. Costs CPU only, zero tokens."""
        qset = set(q_tokens)
        bigrams = set(zip(q_tokens, q_tokens[1:]))
        out = []
        for score, i in cands:
            toks = self.chunks[i].search_tokens or self.chunks[i].tokens
            coverage = len(qset & set(toks)) / max(1, len(qset))
            bg = len(bigrams & set(zip(toks, toks[1:]))) / max(1, len(bigrams))
            out.append((score * (1 + coverage + 2 * bg), i))
        return sorted(out, reverse=True)

    def _named_papers(self, query):
        """Ids of the papers the question names (by the aliases in paper_aliases.json). Whole words only, so
        "RQ-Transformer" does not count as "Transformer"."""
        if not hasattr(self, "_aliases"):
            f = pathlib.Path(__file__).parent / "paper_aliases.json"
            self._aliases = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
        q = query.lower()
        return {pid for pid, names in self._aliases.items()
                if any(re.search(r"(?<![\w-])" + re.escape(n.lower()) + r"(?![\w-])", q) for n in names)}

    def search(self, query, top_k=None):
        """Returns (hits, diagnostics). hits = [(score, Chunk)], diagnostics feed the answer/refuse decision."""
        top_k = top_k or self.setting.top_k
        q = self.q_tokens(query)
        if not q:
            return [], {"coverage": 0.0, "top_score": 0.0, "q_terms": 0}
        scored = sorted(((self._bm25(q, i), i) for i in range(len(self.chunks))), reverse=True)
        scored = [s for s in scored if s[0] > 0]
        if self.setting.paper_boost > 0:
            named = self._named_papers(query)
            if named:
                f = 1 + self.setting.paper_boost
                scored = sorted(((sc * f if any(self.chunks[i].paper_id.startswith(p) for p in named) else sc, i)
                                 for sc, i in scored), reverse=True)
        if self.setting.rerank:
            scored = self._rerank(q, scored[: max(top_k * 4, 20)])
        top = scored[:top_k]
        hits = [(s, self.chunks[i]) for s, i in top]
        seen = set()
        for _, c in hits:
            seen |= set(c.tokens)
        qset = set(q)
        diag = {
            "coverage": len(qset & seen) / len(qset),   # share of question terms found in what we retrieved
            "top_score": hits[0][0] if hits else 0.0,
            "q_terms": len(qset),
        }
        return hits, diag