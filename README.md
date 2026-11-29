# PDC-A4- Parallel Performance Analyzer

A serial vs. parallel benchmark of **Monte-Carlo estimation of pi**, with a metrics engine
(speedup, efficiency, cost, total overhead, Amdahl serial fraction) and automated plots.

**Chosen workload: Option 3 - Monte-Carlo estimation of pi with n samples.**

* **Serial (T_S):** chunked, vectorised NumPy kernel (1,000,000 samples per batch, in-place operations).
* **Parallel (T_P):** Python `multiprocessing.Pool` with p workers; each worker does n/p samples with an
  independent RNG stream (`SeedSequence.spawn`). Pool start-up and teardown are *included* in T_P because
  they are genuine parallel overhead.
* **Experiment:** p = 1, 2, 4, 8 and n = 10^6, 10^7, 10^8; every configuration repeated 5 times, the
  **median** is used.

## Machine specs

| Item | Value |
|---|---|
| CPU model | Intel(R) Core(TM) i7-8650U @ 1.90 GHz |
| Cores / threads | 4 physical cores / 8 logical threads (`nproc` = 8) |
| RAM | 3.7 GiB visible inside Ubuntu (WSL) |
| OS | Ubuntu 24.04 (WSL) |
| Python | 3.12.3 |

## Install and run (one command)

```bash
pip install -r requirements.txt
python src/main.py
```

`main.py` runs the benchmark, writes `results/raw_timings.csv`, computes `results/metrics.csv`
(printing the table below) and saves all plots to `figures/`.
(`python src/main.py --quick` is a fast smoke test.)

## Results

```
=== Performance metrics (median of repeated runs) ===
           n   p     T_S(s)     T_P(s)  Speedup  Effic.    Cost(s)     T_o(s)       f
-------------------------------------------------------------------------------------
   1,000,000   1     0.0487     0.0852    0.572   0.572     0.0852     0.0365    n/a
   1,000,000   2     0.0487     0.1062    0.459   0.229     0.2124     0.1637 3.3600
   1,000,000   4     0.0487     0.0929    0.524   0.131     0.3716     0.3228 2.2093
   1,000,000   8     0.0487     0.1324    0.368   0.046     1.0589     1.0102 2.9626

  10,000,000   1     0.3430     0.3576    0.959   0.959     0.3576     0.0146    n/a
  10,000,000   2     0.3430     0.2705    1.268   0.634     0.5410     0.1980 0.5772
  10,000,000   4     0.3430     0.2130    1.610   0.403     0.8522     0.5092 0.4948
  10,000,000   8     0.3430     0.2399    1.430   0.179     1.9191     1.5761 0.6564

 100,000,000   1     3.2081     3.2101    0.999   0.999     3.2101     0.0020    n/a
 100,000,000   2     3.2081     1.9529    1.643   0.821     3.9059     0.6978 0.2175
 100,000,000   4     3.2081     1.4896    2.154   0.538     5.9585     2.7504 0.2858
 100,000,000   8     3.2081     1.3529    2.371   0.296    10.8231     7.6150 0.3391

Bonus - problem size needed for E >= 0.6 as p doubles:
  p       n required   growth vs previous p  note
  2       12,190,673                      -  extrapolated from fit
  4      123,476,449                  x10.13  extrapolated from fit
  8    1,100,487,200                   x8.91  extrapolated from fit
```

## Figures

![Execution time vs p](figures/1_time_vs_p.png)

![Speedup vs p](figures/2_speedup_vs_p.png)

![Efficiency vs p](figures/3_efficiency_vs_p.png)

![Total overhead vs p](figures/4_overhead_vs_p.png)

![Dashboard](figures/5_dashboard.png)

## Analysis

**Overhead sources.** The parallel program is slower than the serial one for the smallest problem
(n = 10^6): even with p = 1 the parallel run takes 0.0852 s against T_S = 0.0487 s, giving a speedup of
only 0.572. That gap (T_o = 0.0365 s at p = 1) is a fixed cost of creating the process pool, pickling the
arguments and results, and tearing the pool down. Because this cost does not shrink with n, it is
negligible at n = 10^8 (T_o = 0.002 s at p = 1), where p = 1 matches the serial time (speedup 0.999).
Total overhead T_o = p*T_P - T_S then grows with p at every problem size, for example from 0.70 s at p = 2
to 7.62 s at p = 8 for n = 10^8, which shows that every extra worker adds cost on top of the useful work.

**Efficiency trends.** Efficiency falls as p grows for a fixed n and rises as n grows for a fixed p.
At p = 4 it is 0.131 for n = 10^6, 0.403 for n = 10^7 and 0.538 for n = 10^8. The best result is
E = 0.821 at p = 2 and n = 10^8; at p = 8 efficiency drops to 0.296. Small problems are dominated by
start-up cost, so the work per process is too small to amortise it.

**Scalability limits.** The best speedup is 2.371 at p = 8 for n = 10^8, far below the ideal linear
value of 8. Going from p = 4 to p = 8 gives only a small gain (2.154 to 2.371) at n = 10^8 and a loss at
n = 10^7 (1.610 to 1.430). This is consistent with the hardware: the i7-8650U has only 4 physical cores,
and its 8 logical threads share execution units and caches, so the extra four workers do not behave like
four more cores. The chunks of random numbers are also larger than the cache, which likely makes the
workload limited by memory bandwidth, and a low-power laptop chip may lower its clock under sustained load.
The bonus estimate says n must grow by roughly 9x to 10x each time p doubles to keep E >= 0.6
(about 1.2e7 at p = 2, 1.2e8 at p = 4, 1.1e9 at p = 8), i.e. the problem size must grow much faster than p.
These are extrapolations from three measured sizes and should be treated as estimates. The program is
therefore weakly scalable on this machine.

**Parallel fraction.** Amdahl's serial fraction f = (1/S - 1/p)/(1 - 1/p) is not constant: for n = 10^8 it
rises from 0.2175 (p = 2) to 0.2858 (p = 4) and 0.3391 (p = 8). A truly fixed serial part would give a
constant f, so the increase shows that the loss comes from overhead that grows with p (process management,
contention for memory and shared cores), not from serial code in the algorithm. Monte-Carlo sampling is
almost perfectly parallel, so its inherent serial fraction is near zero. Taking f ~ 0.22-0.34 literally
would cap speedup at about 1/f ~ 3 to 4.6, which agrees with the flattening speedup curve (2.37 at p = 8).
Larger problems have lower f (0.22 at n = 10^8 against 0.58 at n = 10^7 for p = 2), confirming that
the useful parallel fraction improves as n grows.