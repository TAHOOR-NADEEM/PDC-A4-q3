"""End-to-end runner:  python src/main.py

Workload (Option 3): Monte-Carlo estimation of pi with n samples.
  * serial   : chunked, vectorised NumPy kernel (T_S)
  * parallel : p worker processes (multiprocessing.Pool), each doing n/p samples
               with an independent RNG stream; pool start-up/teardown is INCLUDED
               in T_P because it is a genuine parallel overhead.
Steps: benchmark -> results/raw_timings.csv -> metrics.py -> plot.py

Options:  --quick (tiny sizes, 2 repeats, for a smoke test)   --skip-bench
"""
import argparse
import csv
import multiprocessing as mp
import os
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics  # noqa: E402
import plot     # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = ROOT / "results" / "raw_timings.csv"
SIZES = [10**6, 10**7, 10**8]
PROCS = [1, 2, 4, 8]
REPEATS = 5
CHUNK = 1_000_000        # samples per NumPy batch (keeps arrays cache-friendly)
BASE_SEED = 20240601


def count_hits(n, seed):
    """Number of random points in the unit square that fall inside the quarter circle."""
    rng = np.random.default_rng(seed)
    hits, remaining = 0, n
    while remaining > 0:
        m = min(CHUNK, remaining)
        x = rng.random(m)
        y = rng.random(m)
        x *= x
        y *= y
        x += y                                   # in-place: no extra temporaries
        hits += int(np.count_nonzero(x <= 1.0))
        remaining -= m
    return hits


def serial_pi(n):
    return 4.0 * count_hits(n, np.random.SeedSequence(BASE_SEED)) / n


def parallel_pi(n, p):
    base, extra = divmod(n, p)
    parts = [base + (1 if i < extra else 0) for i in range(p)]
    seeds = np.random.SeedSequence(BASE_SEED).spawn(p)      # independent streams
    ctx = mp.get_context("fork") if "fork" in mp.get_all_start_methods() else mp.get_context()
    with ctx.Pool(processes=p) as pool:
        hits = pool.starmap(count_hits, list(zip(parts, seeds)))
    return 4.0 * sum(hits) / n


def timed(fn, *args):
    t0 = time.perf_counter()
    val = fn(*args)
    return time.perf_counter() - t0, val


def run_benchmark(sizes, procs, repeats):
    RAW_CSV.parent.mkdir(exist_ok=True)
    total = len(sizes) * (1 + len(procs)) * repeats
    done = 0
    parallel_pi(10_000, 2)                       # warm-up (imports, page faults)
    with open(RAW_CSV, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["workload", "n", "p", "run", "time_sec"])
        for n in sizes:
            for run in range(1, repeats + 1):
                t, est = timed(serial_pi, n)
                w.writerow([metrics.SERIAL, n, 1, run, f"{t:.6f}"]); fh.flush()
                done += 1
                print(f"[{done:3d}/{total}] serial   n={n:>11,} run={run} {t:8.3f}s pi~{est:.5f}")
            for p in procs:
                for run in range(1, repeats + 1):
                    t, est = timed(parallel_pi, n, p)
                    w.writerow([metrics.PARALLEL, n, p, run, f"{t:.6f}"]); fh.flush()
                    done += 1
                    print(f"[{done:3d}/{total}] parallel n={n:>11,} p={p} run={run} {t:8.3f}s pi~{est:.5f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--skip-bench", action="store_true")
    args = ap.parse_args()
    print(f"Machine: {platform.platform()} | logical CPUs: {os.cpu_count()} | "
          f"Python {platform.python_version()} | NumPy {np.__version__}")
    if not args.skip_bench:
        sizes, repeats = ([10**5, 10**6], 2) if args.quick else (SIZES, REPEATS)
        run_benchmark(sizes, PROCS, repeats)
    metrics.main()
    plot.main()


if __name__ == "__main__":
    main()
