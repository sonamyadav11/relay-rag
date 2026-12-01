# Retrieval comparison (k=5, 16 answerable and 6 unanswerable questions)

Files: questions_round3.json. Embedding model: BAAI/bge-small-en-v1.5. No Groq tokens used.

| Mode | Hit rate (95% CI) | Right-paper share of top-k | Unanswerable refused by retrieval gate |
|---|---|---|---|
| base + bm25 | 14/16 = 88% (64 to 97) | 84% | 2/6 |
| pb + bm25 | 14/16 = 88% (64 to 97) | 98% | 2/6 |
| dj + bm25 | 14/16 = 88% (64 to 97) | 84% | 2/6 |
| pb_dj + bm25 | 14/16 = 88% (64 to 97) | 98% | 2/6 |

## Compared with bm25, question by question

* pb + bm25: fixed 0 [], broke 0 []
* dj + bm25: fixed 0 [], broke 0 []
* pb_dj + bm25: fixed 0 [], broke 0 []

Read the wording of every fixed and broken question before you quote a result. With this few questions a difference of one or two is noise, and intervals that overlap mean no proven difference.
