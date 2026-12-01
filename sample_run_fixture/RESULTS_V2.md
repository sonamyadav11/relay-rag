# v2 results (all numbers computed from results_v2.csv)

## Provider silently lowers the per-minute limit (adaptive limiter)

| Variant | Requests | Success % (95% CI) | Total time p50 / p95 of answered (ms) | Told within (median, ms, unanswered) | Person-seconds waited for nothing per 100 requests | Tokens per answer | Cost per 1,000 answers | Served by cache / coalescing | Weaker answers | Provider 429s |
|---|---|---|---|---|---|---|---|---|---|---|
| v1 (fixed pacing) | 35 | 68.6 (52.0 to 81.4) | 4524 / 29564 | 8056 | 344 | 1771 | $1.75 | 0 of 24 | 0 of 24 | 34 |
| adaptive limiter | 35 | 65.7 (49.2 to 79.2) | 4525 / 29059 | 1 | 59 | 1781 | $1.75 | 0 of 23 | 0 of 23 | 10 |

## Incident burst: 30 people in 10 s, 70% ask one of two questions

| Variant | Requests | Success % (95% CI) | Total time p50 / p95 of answered (ms) | Told within (median, ms, unanswered) | Person-seconds waited for nothing per 100 requests | Tokens per answer | Cost per 1,000 answers | Served by cache / coalescing | Weaker answers | Provider 429s |
|---|---|---|---|---|---|---|---|---|---|---|
| 70% hot: v1 | 90 | 31.1 (22.5 to 41.3) | 2126 / 61353 | 1 | 0 | 1356 | $1.34 | 0 of 28 | 0 of 28 | 0 |
| + coalescing | 90 | 85.6 (76.8 to 91.4) | 20346 / 55717 | 1 | 0 | 495 | $0.49 | 49 of 77 | 0 of 77 | 0 |
| 70% hot: cache + coalescing | 90 | 97.8 (92.3 to 99.4) | 0 / 38395 | 0 | 0 | 392 | $0.39 | 65 of 88 | 0 of 88 | 0 |
| admission control only | 90 | 24.4 (16.7 to 34.2) | 13229 / 61354 | 0 | 0 | 1726 | $1.71 | 0 of 22 | 0 of 22 | 0 |
| everything on | 90 | 100.0 (95.9 to 100.0) | 0 / 32986 | 0 | 0 | 376 | $0.37 | 62 of 90 | 15 of 90 | 0 |

## Control: 20 people, 20 DIFFERENT questions (nothing to share)

| Variant | Requests | Success % (95% CI) | Total time p50 / p95 of answered (ms) | Told within (median, ms, unanswered) | Person-seconds waited for nothing per 100 requests | Tokens per answer | Cost per 1,000 answers | Served by cache / coalescing | Weaker answers | Provider 429s |
|---|---|---|---|---|---|---|---|---|---|---|
| v1 | 60 | 45.0 (33.1 to 57.5) | 2132 / 57994 | 1 | 0 | 1413 | $1.40 | 0 of 27 | 0 of 27 | 0 |
| cache + coalescing | 60 | 45.0 (33.1 to 57.5) | 2130 / 58000 | 1 | 0 | 1413 | $1.40 | 0 of 27 | 0 of 27 | 0 |
| admission control only | 60 | 35.0 (24.2 to 47.6) | 9008 / 57997 | 0 | 0 | 1817 | $1.80 | 0 of 21 | 0 of 21 | 0 |

## How repetitive must traffic be? (share asking a hot question)

| Variant | Requests | Success % (95% CI) | Total time p50 / p95 of answered (ms) | Told within (median, ms, unanswered) | Person-seconds waited for nothing per 100 requests | Tokens per answer | Cost per 1,000 answers | Served by cache / coalescing | Weaker answers | Provider 429s |
|---|---|---|---|---|---|---|---|---|---|---|
| 30% hot: v1 | 90 | 35.6 (26.4 to 45.9) | 2004 / 58380 | 1 | 0 | 1189 | $1.18 | 0 of 32 | 0 of 32 | 0 |
| 30% hot: cache + coalescing | 90 | 82.2 (73.1 to 88.8) | 129 / 54739 | 1 | 0 | 516 | $0.51 | 47 of 74 | 0 of 74 | 0 |
| 70% hot: v1 | 90 | 31.1 (22.5 to 41.3) | 2126 / 61353 | 1 | 0 | 1356 | $1.34 | 0 of 28 | 0 of 28 | 0 |
| 70% hot: cache + coalescing | 90 | 97.8 (92.3 to 99.4) | 0 / 38395 | 0 | 0 | 392 | $0.39 | 65 of 88 | 0 of 88 | 0 |
| 90% hot: v1 | 90 | 23.3 (15.8 to 33.1) | 14278 / 61585 | 1 | 0 | 1808 | $1.79 | 0 of 21 | 0 of 21 | 0 |
| 90% hot: cache + coalescing | 90 | 100.0 (95.9 to 100.0) | 0 / 2007 | 0 | 0 | 240 | $0.23 | 78 of 90 | 0 of 90 | 0 |

