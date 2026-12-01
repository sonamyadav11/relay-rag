"""One row per request, exactly the columns the brief requires. Thread-safe, so load tests can share it."""
import csv
import os
import threading

COLUMNS = ["request_id", "scenario", "source", "start_time", "first_token_ms", "total_ms", "status",
           "retries", "tokens_in", "tokens_out", "retrieval_setting", "answer_grade"]
_lock = threading.Lock()


def append_row(row, path="results.csv"):
    with _lock:
        new = not os.path.exists(path) or os.path.getsize(path) == 0
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS)
            if new:
                w.writeheader()
            w.writerow({c: row.get(c, "") for c in COLUMNS})
