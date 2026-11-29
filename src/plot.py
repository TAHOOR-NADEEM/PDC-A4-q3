"""Reads results/metrics.csv and writes all figures to figures/."""
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # no display needed
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
METRICS_CSV = ROOT / "results" / "metrics.csv"
FIG_DIR = ROOT / "figures"


def n_label(n):
    e = math.log10(n)
    return f"n = $10^{{{int(round(e))}}}$" if abs(e - round(e)) < 1e-9 else f"n = {n:,}"


def _lines(ax, m, col):
    for n, g in m.groupby("n"):
        g = g.sort_values("p")
        ax.plot(g.p, g[col], marker="o", label=n_label(n))
    ax.set_xscale("log", base=2)
    ax.set_xticks(sorted(m.p.unique()))
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("Number of processes p (count)")
    ax.grid(True, alpha=0.3)


def plot_time(ax, m):
    _lines(ax, m, "T_P")
    ax.set_yscale("log")
    ax.set_ylabel("Execution time T_P (seconds)")
    ax.set_title("Execution time vs. p")
    ax.legend()


def plot_speedup(ax, m):
    _lines(ax, m, "speedup")
    ps = sorted(m.p.unique())
    ax.plot(ps, ps, "k--", label="Ideal linear speedup (S = p)")
    ax.set_ylabel("Speedup S = T_S / T_P (dimensionless)")
    ax.set_title("Speedup vs. p")
    ax.legend()


def plot_eff(ax, m):
    _lines(ax, m, "efficiency")
    ax.axhline(1.0, color="k", ls=":", lw=1, label="Ideal E = 1")
    ax.set_ylabel("Efficiency E = S / p (dimensionless)")
    ax.set_title("Efficiency vs. p")
    ax.legend()


def plot_overhead(ax, m):
    _lines(ax, m, "overhead")
    ax.axhline(0.0, color="k", ls=":", lw=1, label="No overhead")
    ax.set_ylabel("Total overhead T_o = p*T_P - T_S (seconds)")
    ax.set_title("Total overhead vs. p")
    ax.legend()


PLOTS = [("1_time_vs_p.png", plot_time), ("2_speedup_vs_p.png", plot_speedup),
         ("3_efficiency_vs_p.png", plot_eff), ("4_overhead_vs_p.png", plot_overhead)]


def main():
    m = pd.read_csv(METRICS_CSV)
    FIG_DIR.mkdir(exist_ok=True)
    for name, fn in PLOTS:
        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        fn(ax, m)
        fig.tight_layout()
        fig.savefig(FIG_DIR / name, dpi=150)
        plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, (_, fn) in zip(axes.ravel(), PLOTS):
        fn(ax, m)
    fig.suptitle("Parallel Monte-Carlo pi: performance dashboard", fontsize=14)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "5_dashboard.png", dpi=150)
    plt.close(fig)
    print(f"Saved 5 figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
