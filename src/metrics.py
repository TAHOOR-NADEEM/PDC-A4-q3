"""Metrics engine: reads results/raw_timings.csv and computes the PDC metrics.

    Speedup          S   = T_S / T_P
    Efficiency       E   = S / p
    Cost             C   = p * T_P
    Total overhead   T_o = p * T_P - T_S
    Serial fraction  f   = (1/S - 1/p) / (1 - 1/p)      (Karp-Flatt / Amdahl)

T_S and T_P are medians of the repeated runs.
"""
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = ROOT / "results" / "raw_timings.csv"
METRICS_CSV = ROOT / "results" / "metrics.csv"
SERIAL = "mc_pi_serial"
PARALLEL = "mc_pi_parallel"


# ---------------------------------------------------------------- the 5 metrics
def speedup(t_s, t_p):
    return t_s / t_p


def efficiency(s, p):
    return s / p


def cost(p, t_p):
    return p * t_p


def total_overhead(p, t_p, t_s):
    return p * t_p - t_s


def serial_fraction(s, p):
    """Amdahl serial fraction; undefined for p = 1 (returns NaN)."""
    if p == 1:
        return float("nan")
    return (1.0 / s - 1.0 / p) / (1.0 - 1.0 / p)


# ------------------------------------------------------------------- pipeline
def compute_metrics(raw: pd.DataFrame) -> pd.DataFrame:
    t_s = raw[raw.workload == SERIAL].groupby("n").time_sec.median()
    t_p = (raw[raw.workload == PARALLEL].groupby(["n", "p"]).time_sec
           .median().reset_index())
    rows = []
    for _, r in t_p.sort_values(["n", "p"]).iterrows():
        n, p, tp = int(r.n), int(r.p), float(r.time_sec)
        ts = float(t_s[n])
        s = speedup(ts, tp)
        rows.append(dict(n=n, p=p, T_S=ts, T_P=tp, speedup=s,
                         efficiency=efficiency(s, p), cost=cost(p, tp),
                         overhead=total_overhead(p, tp, ts),
                         serial_fraction=serial_fraction(s, p)))
    return pd.DataFrame(rows)


def format_table(m: pd.DataFrame) -> str:
    head = (f"{'n':>12} {'p':>3} {'T_S(s)':>10} {'T_P(s)':>10} {'Speedup':>8} "
            f"{'Effic.':>7} {'Cost(s)':>10} {'T_o(s)':>10} {'f':>7}")
    lines = [head, "-" * len(head)]
    prev_n = None
    for _, r in m.iterrows():
        if prev_n is not None and r.n != prev_n:
            lines.append("")
        prev_n = r.n
        f = "   n/a" if math.isnan(r.serial_fraction) else f"{r.serial_fraction:7.4f}"
        lines.append(f"{int(r.n):>12,} {int(r.p):>3} {r.T_S:10.4f} {r.T_P:10.4f} "
                     f"{r.speedup:8.3f} {r.efficiency:7.3f} {r.cost:10.4f} "
                     f"{r.overhead:10.4f} {f}")
    return "\n".join(lines)


def isoefficiency(m: pd.DataFrame, target=0.6):
    """Bonus: n needed to keep E >= target for each p > 1.

    E = T_S / (T_S + T_o)  =>  E >= target  <=>  T_o / T_S <= 1/target - 1.
    For each p we fit log(T_o/T_S) = a + b*log(n) on the measured sizes and solve
    for n (an extrapolation - treat it as an estimate)."""
    limit = 1.0 / target - 1.0
    out = {}
    for p, g in m[m.p > 1].groupby("p"):
        g = g.sort_values("n")
        n = g.n.to_numpy(float)
        ratio = (g.overhead / g.T_S).to_numpy()
        if np.all(ratio <= limit):
            out[int(p)] = (float(n.min()), "already met at the smallest measured n")
            continue
        ok = ratio > 0
        if ok.sum() < 2:
            out[int(p)] = (None, "not enough data to fit")
            continue
        b, a = np.polyfit(np.log(n[ok]), np.log(ratio[ok]), 1)
        if b >= 0:
            out[int(p)] = (None, "overhead ratio does not shrink with n: E>=target not reachable")
        else:
            out[int(p)] = (float(math.exp((math.log(limit) - a) / b)), "extrapolated from fit")
    return out


def report_isoefficiency(m, target=0.6):
    res = iso = isoefficiency(m, target)
    print(f"\nBonus - problem size needed for E >= {target} as p doubles:")
    print(f"{'p':>3} {'n required':>16} {'growth vs previous p':>22}  note")
    prev = None
    for p in sorted(res):
        n, note = res[p]
        if n is None:
            print(f"{p:>3} {'-':>16} {'-':>22}  {note}")
        else:
            g = f"x{n / prev:.2f}" if prev else "-"
            print(f"{p:>3} {n:16,.0f} {g:>22}  {note}")
            prev = n


def main():
    raw = pd.read_csv(RAW_CSV)
    m = compute_metrics(raw)
    METRICS_CSV.parent.mkdir(exist_ok=True)
    m.to_csv(METRICS_CSV, index=False)
    print("\n=== Performance metrics (median of repeated runs) ===")
    print(format_table(m))
    report_isoefficiency(m)
    print(f"\nSaved {METRICS_CSV}")
    return m


if __name__ == "__main__":
    main()
