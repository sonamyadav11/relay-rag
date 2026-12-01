"""Compare search modes on a question file. FREE: no Groq tokens (the embedding model runs on your machine).

    python compare_retrieval.py --questions questions_heldout.json
    python compare_retrieval.py --questions questions.json,questions_heldout.json --modes bm25,dense,hybrid

For each mode it reports, at the chosen k (default 5):
  hit rate        answerable questions whose retrieved chunks contain ALL expected keywords of the expected paper
                  (95% Wilson interval). A proxy: the words being present does not guarantee a good answer.
  right-paper %   average share of the k chunks that come from the paper the question is about
                  (the "explain architecture of transformer" problem: four of five chunks came from the wrong paper)
  gate holds %    unanswerable questions where retrieval alone would already refuse (the same coverage rule the
                  pipeline uses). Higher is safer; hybrid search must not lower this.
It also lists which questions each mode FIXED or BROKE compared with bm25, so you can read them yourself.
"""
import argparse
import csv
import json
import math

from hybrid import FastEmbedder, HashEmbedder, HybridRetriever
from pipeline import Config
from retrieval import RetrievalSetting, load_papers
from retrieval_eval import covered


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p, d = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h) * 100, min(1.0, c + h) * 100)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default="questions_heldout.json", help="one or more files, comma separated")
    ap.add_argument("--text-dir", default=None)
    ap.add_argument("--modes", default="bm25,dense,hybrid")
    ap.add_argument("--variants", default="base",
                    help="chunking variants, comma separated: base, hdr (title+section header), sec (section-aware), sec_hdr, pb (paper-aware boost), dj (drop number-only chunks), pb_dj")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--embedder", choices=["fastembed", "hash"], default="fastembed",
                    help="'hash' is a plumbing test only, it has no real notion of meaning")
    ap.add_argument("--out", default="RETRIEVAL_COMPARE.md")
    a = ap.parse_args()

    qs = [q for f in a.questions.split(",") for q in json.load(open(f, encoding="utf-8"))]
    papers = load_papers(a.text_dir) if a.text_dir else load_papers()
    emb = HashEmbedder() if a.embedder == "hash" else FastEmbedder()
    VARIANTS = {"base": {}, "hdr": {"header": True}, "sec": {"sections": True}, "sec_hdr": {"sections": True, "header": True},
                "pb": {"paper_boost": 0.5}, "dj": {"drop_junk": True}, "pb_dj": {"paper_boost": 0.5, "drop_junk": True}}
    variants = [v for v in a.variants.split(",") if v]
    modes = [m for m in a.modes.split(",") if m]
    min_cov = Config().min_coverage
    ans = [q for q in qs if q["answerable"]]
    unans = [q for q in qs if not q["answerable"]]

    per, lines, rows = {}, [], []
    for variant, mode in [(v, m) for v in variants for m in modes]:
        label = mode if variants == ["base"] else f"{variant} + {mode}"
        r = HybridRetriever(papers, RetrievalSetting(180, 30, a.k, False, False, **VARIANTS[variant]), mode=mode, embedder=emb)
        hit, share = {}, []
        for q in ans:
            hits, _ = r.search(q["question"], a.k)
            hit[q["id"]] = covered(q, hits)
            share.append(sum(c.paper_id.startswith(q["expected_paper"]) for _, c in hits) / max(1, len(hits)))
        gate = 0
        for q in unans:
            hits, d = r.search(q["question"], a.k)
            gate += (d["coverage"] < min_cov or d["top_score"] <= 0)
        per[label] = {"hit": hit, "share": sum(share) / max(1, len(share)), "gate": gate}
        for q in ans:
            rows.append({"mode": label, "id": q["id"], "hit": int(hit[q["id"]])})

    lines += [f"# Retrieval comparison (k={a.k}, {len(ans)} answerable and {len(unans)} unanswerable questions)", "",
              f"Files: {a.questions}. Embedding model: {emb.name}. No Groq tokens used.", "",
              "| Mode | Hit rate (95% CI) | Right-paper share of top-k | Unanswerable refused by retrieval gate |",
              "|---|---|---|---|"]
    for mode, v in per.items():
        k = sum(v["hit"].values())
        lo, hi = wilson(k, len(ans))
        lines.append(f"| {mode} | {k}/{len(ans)} = {k / max(1, len(ans)) * 100:.0f}% ({lo:.0f} to {hi:.0f}) | "
                     f"{v['share'] * 100:.0f}% | {v['gate']}/{len(unans)} |")
    base = per.get("bm25") or per.get("base + bm25")
    if base:
        lines += ["", "## Compared with bm25, question by question", ""]
        for mode, v in per.items():
            if v is base:
                continue
            fixed = [i for i in v["hit"] if v["hit"][i] and not base["hit"][i]]
            broke = [i for i in v["hit"] if base["hit"][i] and not v["hit"][i]]
            lines.append(f"* {mode}: fixed {len(fixed)} {fixed}, broke {len(broke)} {broke}")
    lines += ["", "Read the wording of every fixed and broken question before you quote a result. With this few "
                  "questions a difference of one or two is noise, and intervals that overlap mean no proven difference."]
    text = "\n".join(lines)
    print(text)
    open(a.out, "w", encoding="utf-8").write(text + "\n")
    with open("retrieval_compare_rows.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["mode", "id", "hit"])
        w.writeheader()
        w.writerows(rows)
    print(f"\nsaved {a.out} and retrieval_compare_rows.csv")


if __name__ == "__main__":
    main()