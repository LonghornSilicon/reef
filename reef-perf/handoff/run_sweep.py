#!/usr/bin/env python3
"""Runs the sweep in sweeps.py, keeping the whole machine under a CPU cap.

./build_sims.sh
python3 run_sweep.py                 # everything not already in results/
python3 run_sweep.py --only ID ...   # specific run ids from the spreadsheet
python3 run_sweep.py --group frontend --group memory
python3 run_sweep.py --verify 0.05   # rerun 5% of finished runs and compare
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import sweeps

HERE = sweeps.HERE
RESULTS = HERE / "results"


def fmt(value: object) -> str:
    """A value as reef_perf's -p option takes it."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, list):
        return "[" + ",".join(str(v) for v in value) + "]"
    return str(value)


def command(run: dict) -> list[str]:
    """The reef_perf command for a run, with paths relative to here."""
    build = f"build/{run['build']}"
    cmd = [
        f"{build}/obj/bin/reef_perf",
        "--elf",
        sweeps.WORKLOADS[run["workload"]]["elf"],
    ]
    for config in run["configs"]:
        cmd += ["-c", f"{build}/reef-perf/configs/{config}"]
    for path, value in sweeps.lists_to_paths(run["settings"]).items():
        cmd += ["-p", path, fmt(value)]
    return cmd + run["flags"]


def parse_output(text: str) -> dict:
    """Parses reef_perf's JSON, which repeats keys under "pools".

    The second "alu", "mul" and so on are the vector unit's.
    """

    def hook(pairs: list[tuple]) -> dict:
        out: dict = {}
        for key, value in pairs:
            out[f"vec_{key}" if key in out else key] = value
        return out

    return json.loads(text, object_pairs_hook=hook)


def simulate(run: dict, timeout: float) -> dict:
    """Runs one simulation and returns its result record."""
    out = RESULTS / f"tmp-{run['id']}-{threading.get_ident()}.json"
    start = time.time()
    try:
        proc = subprocess.run(
            ["nice", "-n", "10", *command(run), "--json", str(out)],
            cwd=HERE,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if proc.returncode != 0 or not out.exists():
            tail = (proc.stdout + proc.stderr).strip().splitlines()[-6:]
            return {
                "status": "failed",
                "error": f"exit {proc.returncode}: " + " | ".join(tail),
            }
        data = parse_output(out.read_text())
        data.pop("program", None)
        return {
            "status": "ok",
            "seconds": round(time.time() - start, 2),
            "data": data,
        }
    except subprocess.TimeoutExpired:
        return {"status": "failed", "error": f"timeout after {timeout:.0f}s"}
    finally:
        out.unlink(missing_ok=True)
        (HERE / "error-dump.dbg").unlink(missing_ok=True)


class Governor:
    """Caps concurrent runs to keep total machine CPU use under `target`."""

    def __init__(self, target: float, max_jobs: int) -> None:
        """Starts watching /proc/stat."""
        self.cpus = os.cpu_count() or 1
        self.target = target
        self.max_jobs = max_jobs
        self.limit = min(16, max_jobs)
        self.running = 0
        self.peak_busy = 0.0
        self.samples: list[float] = []
        self.cond = threading.Condition()
        self.stop = False
        threading.Thread(target=self._watch, daemon=True).start()

    @staticmethod
    def _stat() -> tuple[int, int]:
        with open("/proc/stat") as f:
            v = [int(x) for x in f.readline().split()[1:9]]
        return sum(v), v[3] + v[4]

    def _watch(self) -> None:
        total, idle = self._stat()
        while not self.stop:
            time.sleep(3)
            total2, idle2 = self._stat()
            busy = 1 - (idle2 - idle) / max(1, total2 - total)
            total, idle = total2, idle2
            with self.cond:
                self.samples.append(busy)
                self.peak_busy = max(self.peak_busy, busy)
                room = (self.target - busy) * self.cpus
                # Grow gently, back off at once.
                step = min(room * 0.5, 24) if room > 0 else room
                self.limit = int(
                    max(
                        1,
                        min(
                            self.max_jobs,
                            min(self.limit, self.running + 8) + step,
                        ),
                    )
                )
                self.cond.notify_all()

    def __enter__(self) -> None:
        """Waits for a free slot."""
        with self.cond:
            while self.running >= self.limit:
                self.cond.wait(1)
            self.running += 1

    def __exit__(self, *exc: object) -> None:
        """Frees the slot."""
        with self.cond:
            self.running -= 1
            self.cond.notify_all()


def main() -> None:
    """Runs the sweep, or verifies part of it."""
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--only", nargs="+", help="run ids")
    ap.add_argument("--group", action="append", help="sweep group (repeatable)")
    ap.add_argument(
        "--cpu",
        type=float,
        default=0.78,
        help="cap on total machine CPU use (default 0.78)",
    )
    ap.add_argument("--max-jobs", type=int, default=180)
    ap.add_argument("--timeout", type=float, default=1800)
    ap.add_argument(
        "--verify",
        type=float,
        help="rerun this fraction of finished runs and compare",
    )
    ap.add_argument(
        "--list", action="store_true", help="count the runs and exit"
    )
    args = ap.parse_args()

    runs = sweeps.build_runs()
    if args.only:
        runs = [r for r in runs if r["id"] in set(args.only)]
    if args.group:
        runs = [r for r in runs if set(r["groups"]) & set(args.group)]
    if args.list:
        counts: dict = {}
        for r in runs:
            counts[r["groups"][0]] = counts.get(r["groups"][0], 0) + 1
        print(len(runs), counts)
        return
    RESULTS.mkdir(exist_ok=True)

    def done(r: dict) -> bool:
        path = RESULTS / f"{r['id']}.json"
        return path.exists() and json.loads(path.read_text())["status"] == "ok"

    if args.verify:
        finished = [r for r in runs if done(r)]
        todo = random.Random(1).sample(
            finished, max(1, int(len(finished) * args.verify))
        )
    else:
        todo = [r for r in runs if not done(r)]
        random.Random(0).shuffle(todo)  # so the ETA is representative
    print(f"{len(todo)} of {len(runs)} runs to do", flush=True)

    gov = Governor(args.cpu, args.max_jobs)
    lock = threading.Lock()
    count = {"done": 0, "failed": 0, "mismatch": 0}
    start = time.time()

    def work(run: dict) -> None:
        with gov:
            result = simulate(run, args.timeout)
        if args.verify:
            old = json.loads((RESULTS / f"{run['id']}.json").read_text())
            same = result["status"] == "ok" and all(
                result["data"][k] == old["data"][k]
                for k in ("cycles", "roi_cycles", "instructions")
            )
        else:
            (RESULTS / f"{run['id']}.json").write_text(json.dumps(result))
        with lock:
            count["done"] += 1
            count["failed"] += result["status"] != "ok"
            if args.verify and not same:
                count["mismatch"] += 1
                print("MISMATCH", run["id"], flush=True)
            if count["done"] % 500 == 0 or count["done"] == len(todo):
                rate = count["done"] / (time.time() - start)
                recent = gov.samples[-20:] or [0]
                eta = (len(todo) - count["done"]) / rate / 60
                busy = sum(recent) / len(recent)
                print(
                    f"{count['done']}/{len(todo)} failed={count['failed']} "
                    f"mismatch={count['mismatch']} {rate:.1f} runs/s "
                    f"eta={eta:.1f} min jobs={gov.running} "
                    f"machine_busy={busy:.0%} peak={gov.peak_busy:.0%}",
                    flush=True,
                )

    with ThreadPoolExecutor(args.max_jobs) as pool:
        list(pool.map(work, todo))
    gov.stop = True
    sys.exit(1 if count["mismatch"] else 0)


if __name__ == "__main__":
    main()
