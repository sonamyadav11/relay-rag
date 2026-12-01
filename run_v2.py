"""Run every v2 comparison on the stand-in (free: no Groq tokens), several random seeds each, in parallel.
Every request lands in results_v2.csv; the stand-in's own counters go to stand_in_stats_v2.jsonl.

    python run_v2.py                      # all comparisons, 3 seeds each (about 8-10 minutes)
    python run_v2.py --seeds 1 --only lh  # quick look at one group
    python run_v2.py --list
    python v2_report.py                   # then: every number, with confidence intervals

Works on Windows, macOS and Linux. Use your real papers with --text-dir papers/text (default), or the synthetic
fixture (python make_fixture.py) with --text-dir fixture_papers/text.
"""
import argparse
import concurrent.futures as cf
import csv
import glob
import json
import os
import shlex
import socket
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
BURST = "--shape burst --burst-n 30 --burst-s 10 --patience-s 60"
INCIDENT = BURST + " --workload incident --hot-share {h} --hot-n 2"
LIMIT = "--shape steady --rate 4 --duration 180 --arrivals poisson"
UNIQUE = "--shape burst --burst-n 20 --burst-s 10 --patience-s 60 --workload cycle"
ALL_ON = " --coalesce --cache --admission --adaptive --degrade-wait-s 15"

# name: (stand-in switches, load_test switches, group)
VARIANTS = {
    "lh_v1":              ("--tpm 4000 --rpm 15", LIMIT, "lh"),
    "lh_adaptive":        ("--tpm 4000 --rpm 15", LIMIT + " --adaptive", "lh"),
    "bi_v1":              ("", INCIDENT.format(h=0.7), "bi"),
    "bi_coalesce":        ("", INCIDENT.format(h=0.7) + " --coalesce", "bi"),
    "bi_cache_coalesce":  ("", INCIDENT.format(h=0.7) + " --coalesce --cache", "bi"),
    "bi_admission":       ("", INCIDENT.format(h=0.7) + " --admission", "bi"),
    "bi_all":             ("", INCIDENT.format(h=0.7) + ALL_ON, "bi"),
    "u20_v1":             ("", UNIQUE, "u20"),
    "u20_cache_coalesce": ("", UNIQUE + " --coalesce --cache", "u20"),
    "u20_admission":      ("", UNIQUE + " --admission", "u20"),
    "h30_v1":             ("", INCIDENT.format(h=0.3), "h"),
    "h30_cache_coalesce": ("", INCIDENT.format(h=0.3) + " --coalesce --cache", "h"),
    "h90_v1":             ("", INCIDENT.format(h=0.9), "h"),
    "h90_cache_coalesce": ("", INCIDENT.format(h=0.9) + " --coalesce --cache", "h"),
}


def free_port():
    """Ask the operating system for an unused port, so a stand-in left over from an earlier run can never be reused."""
    with socket.socket() as sk:
        sk.bind(("127.0.0.1", 0))
        return sk.getsockname()[1]


def ready(port, tries=60):
    for _ in range(tries):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/stats", timeout=1).read()
            return True
        except Exception:
            time.sleep(0.25)
    return False


def job(name, seed, a):
    port = free_port()
    si_args, lt_args, _ = VARIANTS[name]
    cfg = ["--config", a.config] if os.path.exists(a.config) else []
    si = subprocess.Popen([sys.executable, os.path.join(HERE, "stand_in.py"), "--port", str(port)] + cfg +
                          shlex.split(si_args), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        if not ready(port):
            return name, seed, None, "stand-in did not start"
        part = os.path.join(a.parts_dir, f"{name}_s{seed}.csv")        # one file per run: no two programs share a file
        cmd = [sys.executable, os.path.join(HERE, "load_test.py"), "--scenario", name, "--seed", str(seed),
               "--base-url", f"http://127.0.0.1:{port}/v1", "--out", part, "--text-dir", a.text_dir] + shlex.split(lt_args)
        r = subprocess.run(cmd, capture_output=True, text=True)
        stats = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/stats", timeout=2).read())
        return name, seed, stats, (r.stdout.strip().splitlines() or ["(no output)"])[-3:] if r.returncode else ""
    finally:
        si.terminate()
        si.wait(timeout=5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--only", default="", help="comma list of groups (lh,bi,u20,h) or variant names")
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--out", default="results_v2.csv")
    ap.add_argument("--config", default="stand_in_config.json")
    ap.add_argument("--text-dir", default="papers/text")
    ap.add_argument("--append", action="store_true", help="add to existing result files instead of refusing")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.list:
        for n, (si, lt, g) in VARIANTS.items():
            print(f"{n:<20} [{g}] stand-in '{si}' | load_test {lt}")
        return
    a.parts_dir = os.path.splitext(a.out)[0] + "_parts"
    stale = [f for f in (a.out, "stand_in_stats_v2.jsonl") if os.path.exists(f) and os.path.getsize(f) > 0]
    if os.path.isdir(a.parts_dir) and os.listdir(a.parts_dir):
        stale.append(a.parts_dir)
    if stale and not a.append:
        raise SystemExit(f"{', '.join(stale)} already exist(s). Mixing two runs gives wrong counts. Move or delete "
                         "them first (or pass --append if you really mean it).")
    want = [w for w in a.only.split(",") if w]
    names = [n for n, v in VARIANTS.items() if not want or n in want or v[2] in want]
    jobs = [(n, s) for n in names for s in range(1, a.seeds + 1)]
    print(f"{len(jobs)} runs ({len(names)} variants x {a.seeds} seeds), {a.parallel} at a time. Free: stand-in only.")
    os.makedirs(a.parts_dir, exist_ok=True)
    stats_log = open("stand_in_stats_v2.jsonl", "a", encoding="utf-8")
    t0 = time.time()
    with cf.ThreadPoolExecutor(a.parallel) as ex:
        futs = [ex.submit(job, n, s, a) for (n, s) in jobs]
        for f in cf.as_completed(futs):
            n, s, stats, err = f.result()
            if stats is not None:
                stats_log.write(json.dumps({"scenario": n, "seed": s, "stand_in_stats": stats}) + "\n")
                stats_log.flush()
            print(f"  done {n} seed {s} ({time.time() - t0:.0f}s){'  ' + str(err) if err else ''}")
    from results_log import COLUMNS
    rows = []
    if a.append and os.path.exists(a.out):
        rows += list(csv.DictReader(open(a.out, newline="", encoding="utf-8")))
    for f in sorted(glob.glob(os.path.join(a.parts_dir, "*.csv"))):
        rows += list(csv.DictReader(open(f, newline="", encoding="utf-8")))
    with open(a.out, "w", newline="", encoding="utf-8") as f:       # the only writer of the final file
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    print(f"\nMerged {len(rows)} request rows into {a.out}.")
    print("All done. Now:  python v2_report.py")


if __name__ == "__main__":
    main()