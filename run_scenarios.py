"""Run all load scenarios against the stand-in, one after another. For each one it starts a FRESH stand-in
(so no budget is left over from the previous scenario), runs load_test.py, saves the server-side counters, and
stops the stand-in. Uses no Groq tokens.

    python run_scenarios.py                      # everything (about 25 minutes)
    python run_scenarios.py --only steady,burst  # just some
    python run_scenarios.py --list
    python run_scenarios.py --scale 0.25         # shorter runs (quarter of each duration) for a quick look

Every request lands in results.csv (source=stand-in); per-request detail in load_timeline.jsonl.
"""
import argparse
import json
import os
import shlex
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))

# name: (stand-in switches, load_test switches, what it shows)
SCENARIOS = {
    "steady": ("", "--shape steady --rate 3 --duration 240",
               "below capacity (the limit allows about 4.5 questions per minute)"),
    "burst": ("", "--shape burst --burst-n 30 --burst-s 10 --patience-s 60",
              "30 people arrive within 10 seconds, then nobody"),
    "overload": ("", "--shape overload --rate 12 --duration 180",
                 "about 2.7 times the capacity for 3 minutes, pacing + retry-after (the default policy)"),
    "limit_halved": ("--tpm 4000 --rpm 15", "--shape steady --rate 4 --duration 180",
                     "the provider silently halves the per-minute limit; our pacing still thinks it is 8,000"),
    "daily_gone": ("--rpd-used 1000", "--shape steady --rate 3 --duration 60 --patience-s 10",
                   "the daily request budget is already used up"),
    "overload_noretry": ("", "--shape overload --rate 12 --duration 180 --pace off --max-retries 0",
                         "same overload, no pacing and no retries (compare with overload)"),
    "overload_naive": ("", "--shape overload --rate 12 --duration 180 --pace off --retry-mode naive --max-retries 8",
                       "same overload, retry at once, up to 8 times (compare with overload)"),
    "overload_degrade": ("", "--shape overload --rate 12 --duration 180 --degrade-at 1",
                         "same overload, but when 1 is already waiting answer in the cheaper mode (3 chunks)"),
    "slow_retry_on": ("--p-slow 0.3 --slow-factor 6 --slow-knee 3 --slow-alpha 1.0",
                      "--shape steady --rate 4 --duration 240 --call-timeout-s 4 --retry-on-timeout --patience-s 30",
                      "a slow service + a short timeout + retrying timeouts (duplicates work on the server)"),
    "slow_retry_off": ("--p-slow 0.3 --slow-factor 6 --slow-knee 3 --slow-alpha 1.0",
                       "--shape steady --rate 4 --duration 240 --call-timeout-s 4 --patience-s 30",
                       "the same slow service and timeout, but timeouts are NOT retried"),
}


def ready(port, tries=40):
    for _ in range(tries):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/stats", timeout=1).read()
            return True
        except Exception:
            time.sleep(0.25)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--scale", type=float, default=1.0, help="multiply every --duration by this")
    ap.add_argument("--config", default="stand_in_config.json")
    ap.add_argument("--lt-args", default="", help="extra switches for load_test.py, e.g. '--text-dir X --k 3'")
    ap.add_argument("--base-port", type=int, default=8140)
    a = ap.parse_args()
    if a.list:
        for n, (_, lt, why) in SCENARIOS.items():
            print(f"{n:<18} {why}\n{'':<18} load_test {lt}")
        return
    names = [n for n in a.only.split(",") if n] or list(SCENARIOS)
    cfg = ["--config", a.config] if os.path.exists(a.config) else []
    if not cfg:
        print(f"NOTE: {a.config} not found, so the stand-in uses its built-in defaults (run calibrate_stand_in.py first).")
    stats_log = open("stand_in_stats.jsonl", "a", encoding="utf-8")
    for i, name in enumerate(names):
        si_args, lt_args, why = SCENARIOS[name]
        lt = shlex.split(lt_args)
        for j, tok in enumerate(lt):
            if tok == "--duration":
                lt[j + 1] = str(float(lt[j + 1]) * a.scale)
        port = a.base_port + i
        print(f"\n===== {name}: {why}")
        si = subprocess.Popen([sys.executable, os.path.join(HERE, "stand_in.py"), "--port", str(port)] + cfg +
                              shlex.split(si_args), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            if not ready(port):
                print("stand-in did not start; skipping")
                continue
            subprocess.run([sys.executable, os.path.join(HERE, "load_test.py"), "--scenario", name,
                            "--base-url", f"http://127.0.0.1:{port}/v1"] + lt + shlex.split(a.lt_args))
            stats = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/stats", timeout=2).read())
            stats_log.write(json.dumps({"scenario": name, "stand_in_stats": stats}) + "\n")
            stats_log.flush()
            print("stand-in saw:", json.dumps(stats))
        finally:
            si.terminate()
            si.wait(timeout=5)
    print("\nDone. Now:  python make_tables.py --table3 t3_k5,t3_k3,t3_k5_stem --load " + ",".join(names))


if __name__ == "__main__":
    main()
