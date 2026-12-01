# v2 results (all numbers computed from results_v2.csv)

## Provider silently lowers the per-minute limit (adaptive limiter)

| Variant | Requests | Success % (95% CI) | Total time p50 / p95 of answered (ms) | Told within (median, ms, unanswered) | Person-seconds waited for nothing per 100 requests | Tokens per answer | Cost per 1,000 answers | Served by cache / coalescing | Weaker answers | Provider 429s |
|---|---|---|---|---|---|---|---|---|---|---|
| v1 (fixed pacing) | 35 | 62.9 (46.3 to 76.8) | 4580 / 27596 | 3078 | 282 | 1819 | $1.79 | 0 of 22 | 0 of 22 | 32 |
| adaptive limiter | 35 | 57.1 (40.9 to 72.0) | 4581 / 30542 | 0 | 6 | 1816 | $1.78 | 0 of 20 | 0 of 20 | 10 |

## Incident burst: 30 people in 10 s, 70% ask one of two questions

| Variant | Requests | Success % (95% CI) | Total time p50 / p95 of answered (ms) | Told within (median, ms, unanswered) | Person-seconds waited for nothing per 100 requests | Tokens per answer | Cost per 1,000 answers | Served by cache / coalescing | Weaker answers | Provider 429s |
|---|---|---|---|---|---|---|---|---|---|---|
| 70% hot: v1 | 90 | 24.4 (16.7 to 34.2) | 11102 / 61312 | 0 | 0 | 1741 | $1.72 | 0 of 22 | 0 of 22 | 0 |
| + coalescing | 90 | 74.4 (64.6 to 82.3) | 25510 / 54086 | 0 | 0 | 572 | $0.56 | 45 of 67 | 0 of 67 | 0 |
| 70% hot: cache + coalescing | 90 | 95.6 (89.1 to 98.3) | 0 / 47488 | 0 | 0 | 424 | $0.42 | 65 of 86 | 0 of 86 | 0 |
| admission control only | 90 | 24.4 (16.7 to 34.2) | 11082 / 59461 | 0 | 0 | 1742 | $1.72 | 0 of 22 | 0 of 22 | 0 |
| everything on | 90 | 97.8 (92.3 to 99.4) | 0 / 37994 | 0 | 0 | 397 | $0.40 | 65 of 88 | 14 of 88 | 0 |

## Control: 20 people, 20 DIFFERENT questions (nothing to share)

| Variant | Requests | Success % (95% CI) | Total time p50 / p95 of answered (ms) | Told within (median, ms, unanswered) | Person-seconds waited for nothing per 100 requests | Tokens per answer | Cost per 1,000 answers | Served by cache / coalescing | Weaker answers | Provider 429s |
|---|---|---|---|---|---|---|---|---|---|---|
| v1 | 60 | 40.0 (28.6 to 52.6) | 2198 / 56896 | 0 | 0 | 1593 | $1.57 | 0 of 24 | 0 of 24 | 0 |
| cache + coalescing | 60 | 40.0 (28.6 to 52.6) | 2223 / 56902 | 0 | 0 | 1593 | $1.57 | 0 of 24 | 0 of 24 | 0 |
| admission control only | 60 | 35.0 (24.2 to 47.6) | 6889 / 55873 | 0 | 0 | 1820 | $1.80 | 0 of 21 | 0 of 21 | 0 |

## How repetitive must traffic be? (share asking a hot question)

| Variant | Requests | Success % (95% CI) | Total time p50 / p95 of answered (ms) | Told within (median, ms, unanswered) | Person-seconds waited for nothing per 100 requests | Tokens per answer | Cost per 1,000 answers | Served by cache / coalescing | Weaker answers | Provider 429s |
|---|---|---|---|---|---|---|---|---|---|---|
| 30% hot: v1 | 90 | 27.8 (19.6 to 37.8) | 2197 / 61278 | 0 | 0 | 1530 | $1.51 | 0 of 25 | 0 of 25 | 0 |
| 30% hot: cache + coalescing | 90 | 75.6 (65.8 to 83.3) | 382 / 54414 | 0 | 0 | 563 | $0.56 | 44 of 68 | 0 of 68 | 0 |
| 70% hot: v1 | 90 | 24.4 (16.7 to 34.2) | 11102 / 61312 | 0 | 0 | 1741 | $1.72 | 0 of 22 | 0 of 22 | 0 |
| 70% hot: cache + coalescing | 90 | 95.6 (89.1 to 98.3) | 0 / 47488 | 0 | 0 | 424 | $0.42 | 65 of 86 | 0 of 86 | 0 |
| 90% hot: v1 | 90 | 23.3 (15.8 to 33.1) | 11768 / 61740 | 0 | 0 | 1824 | $1.80 | 0 of 21 | 0 of 21 | 0 |
| 90% hot: cache + coalescing | 90 | 100.0 (95.9 to 100.0) | 0 / 2197 | 0 | 0 | 242 | $0.24 | 78 of 90 | 0 of 90 | 0 |

