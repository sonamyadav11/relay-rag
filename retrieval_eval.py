"""FREE retrieval screening: tries many retrieval settings with NO model calls (zero Groq tokens).

For every answerable question it asks: do the chunks we would hand to the model contain the expected keywords
(from questions.json) of the expected paper? That is "hit rate". It also estimates the prompt size (cost).

    python retrieval_eval.py
    python retrieval_eval.py --text-dir papers/text --questions questions.json

Use this to PICK about 3 settings, then run those 3 with the real model (run_eval.py), because the final
Table 3 numbers must come from results.csv. Hit rate is a proxy: the keywords being in the prompt does not
guarantee a good answer, and the match is crude. Prompt-size estimate = words * 1.7 + 150 (fits the ~1,700
tokens measured for the default setting; the real numbers come from results.csv).
"""
import argparse
import csv
import itertools
import json
import time

from retrieval import RetrievalSetting, Retriever, load_papers

TOK_PER_WORD, OVERHEAD = 1.7, 150


def covered(q, hits):
    text = " ".join(c.text.lower() for _, c in hits if c.paper_id.startswith(q["expected_paper"]))
    return all(any(alt.strip().lower() in text for alt in kw.split("|")) for kw in q["expected_keywords"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default="questions.json")
    ap.add_argument("--text-dir", default=None)
    ap.add_argument("--out", default="retrieval_grid.csv")
    ap.add_argument("--chunks", default="120,180,300")
    ap.add_argument("--ks", default="3,5,8")
    ap.add_argument("--top", type=int, default=12)
    a = ap.parse_args()

    papers = load_papers(a.text_dir) if a.text_dir else load_papers()
    qs = json.load(open(a.questions, encoding="utf-8"))
    ans = [q for q in qs if q["answerable"]]
    rows = []
    for chunk, stem in itertools.product([int(x) for x in a.chunks.split(",")], [False, True]):
        r = Retriever(papers, RetrievalSetting(chunk, chunk // 6, 5, False, stem))
        for k, rerank in itertools.product([int(x) for x in a.ks.split(",")], [False, True]):
            r.setting = RetrievalSetting(chunk, chunk // 6, k, rerank, stem)
            hit_ids, words, t0 = [], [], time.perf_counter()
            for q in qs:
                hits, _ = r.search(q["question"])
                words.append(sum(len(c.text.split()) for _, c in hits))
                if q["answerable"] and covered(q, hits):
                    hit_ids.append(q["id"])
            ms = (time.perf_counter() - t0) / len(qs) * 1000
            miss = [q["id"] for q in ans if q["id"] not in hit_ids]
            rows.append({"setting": r.setting.name, "chunk": chunk, "k": k, "rerank": rerank, "stem": stem,
                         "hits": len(hit_ids), "answerable": len(ans),
                         "hit_rate": round(len(hit_ids) / len(ans), 3),
                         "est_prompt_tokens": round(sum(words) / len(words) * TOK_PER_WORD + OVERHEAD),
                         "search_ms": round(ms, 2), "missed": " ".join(miss)})
    rows.sort(key=lambda x: (-x["hit_rate"], x["est_prompt_tokens"]))
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"{len(rows)} settings, {len(ans)} answerable questions. Best first (ties: cheaper prompt first):\n")
    print(f"{'setting':<22}{'hits':>6}{'rate':>7}{'~prompt tok':>13}{'ms/q':>8}   missed")
    for x in rows[: a.top]:
        print(f"{x['setting']:<22}{x['hits']:>4}/{x['answerable']:<2}{x['hit_rate']:>7.2f}{x['est_prompt_tokens']:>13}{x['search_ms']:>8.1f}   {x['missed']}")
    base = next((x for x in rows if x["setting"] == "c180_k5_nr"), None)
    if base:
        print(f"\nyour current default c180_k5_nr: {base['hits']}/{base['answerable']} hits, ~{base['est_prompt_tokens']} tokens, missed: {base['missed']}")
    print(f"all rows saved to {a.out}")


if __name__ == "__main__":
    main()
