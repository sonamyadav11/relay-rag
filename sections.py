"""Find section headings in the extracted paper text, so chunks can respect section boundaries.

arXiv papers number their sections ("3.2 Attention", "5 Experiments") and use a few fixed names (Abstract,
Introduction, References ...). PDF text extraction keeps line breaks, so a heading is a short line that matches one of
those two shapes. This is a heuristic: run `python show_sections.py` on your real papers and read the result.
"""
import re

NUMBERED = re.compile(r"^(\d{1,2}(?:\.\d{1,2}){0,2})\.?\s+([A-Z][A-Za-z0-9\-:,'()/& ]{2,80})$")
NAMED = re.compile(r"^(abstract|introduction|related work|background|preliminaries|methods?|experiments?|results|"
                   r"discussion|limitations|conclusions?|conclusions? and future work|"
                   r"acknowledg(?:e)?ments?(?: and disclosure of funding)?|references|appendix(?: [a-z])?|"
                   r"ethics statement)$", re.I)       # the WHOLE line, so "Background noise" is not a heading
MIN_WORDS = 40      # a section shorter than this (a parent heading right before its first subsection) joins the next one


def clean_label(s):
    """PDF extraction splits some capitals ("T ext", "R VQ"). Repair them in headings (never touches 'A' or 'I')."""
    s = re.sub(r"\b([B-HJ-Z]) ([A-Z]{2,})\b", r"\1\2", s)
    return re.sub(r"\b([B-HJ-Z]) ([a-z]{2,})", r"\1\2", s)


def heading_of(line):
    """The heading text if this line looks like a section heading, else None."""
    s = " ".join(line.split())
    if not s or len(s) > 90:
        return None
    m = NUMBERED.match(s)
    if m:
        title = m.group(2).strip()
        if (len(title.split()) > 10 or title.endswith((".", ",", ";")) or sum(c.isdigit() for c in title) > 3
                or int(m.group(1).split(".")[0]) > 30):
            return None
        return clean_label(f"{m.group(1)} {title}")
    if NAMED.match(s) and len(s.split()) <= 6:
        return s
    return None


def split_sections(paper):
    """-> [{"label": str, "words": [str], "pages": [int]}] in reading order. Text before the first heading is
    labelled "Front matter". Every word keeps the page it came from. Sections under MIN_WORDS are joined to the
    next one (label "parent > child") so no tiny chunk is made from a bare heading."""
    sections = [{"label": "Front matter", "words": [], "pages": []}]
    for pg, txt in enumerate(paper["pages"], start=1):
        for line in (txt or "").split("\n"):
            h = heading_of(line)
            if h:
                sections.append({"label": h, "words": [], "pages": []})
            ws = [w for w in line.split() if w]
            sections[-1]["words"] += ws
            sections[-1]["pages"] += [pg] * len(ws)
    raw = [s for s in sections if s["words"]]
    out, carry = [], None
    for idx, s in enumerate(raw):
        if carry:                                   # join the too-short section in front of this one
            label = s["label"] if carry["label"] == "Front matter" else f"{carry['label']} > {s['label']}"
            s = {"label": label, "words": carry["words"] + s["words"], "pages": carry["pages"] + s["pages"]}
            carry = None
        if len(s["words"]) < MIN_WORDS and idx < len(raw) - 1:
            carry = s
            continue
        out.append(s)
    return out + ([carry] if carry else [])