"""Monte Carlo study behind the accuracy/run-time figure.

Model: the AR(4) process of Percival and Walden,
    phi = (2.7607, -3.8106, 2.6535, -0.9238),  sigma2 = 1,
whose spectrum spans more than 60 dB, so periodogram leakage matters.

For each record length n and each estimator (exact ML, Whittle, debiased
Whittle, and debiased Whittle with a Hann taper) the script
  * fits R independent records (in parallel) and records the estimation error;
  * separately times a few fits one after another on an otherwise idle process,
    so that the run times are not distorted by the parallel accuracy runs.

Output: ../results/fig6_results.csv and ../results/fig6_estimates.npz

Run:  python run_simulation.py            (about 6 minutes on 10 cores)
"""

import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import numpy as np

import whittle_tools as wt

PHI = np.array([2.7607, -3.8106, 2.6535, -0.9238])
SIGMA2 = 1.0
NS = (128, 256, 512, 1024, 2048, 4096)
REPLICATES = 200          # records per (n, method) for accuracy
TIMED_FITS = 10           # sequential fits per (n, method) for run time
SEED = 20261122
OUT = Path(__file__).resolve().parent.parent / "results"


def record(n, r):
    """Record r of length n; the same records are used by every method."""
    rng = np.random.default_rng([SEED, n, r])
    return wt.simulate_ar(PHI, SIGMA2, n, rng)


def fit_error(args):
    n, r, method = args
    phi_hat, _ = wt.fit_ar(record(n, r), PHI.size, method)
    return phi_hat - PHI


def main():
    OUT.mkdir(exist_ok=True)
    errors = {}
    with ProcessPoolExecutor() as pool:
        for n in NS:
            for method in wt.METHODS:
                jobs = [(n, r, method) for r in range(REPLICATES)]
                errors[(n, method)] = np.array(list(pool.map(fit_error, jobs, chunksize=4)))
                e = errors[(n, method)]
                print(f"n={n:5d} {method:9s} rmse={np.sqrt((e ** 2).sum(1).mean()):.4f}", flush=True)

    times = {}
    for n in NS:
        for method in wt.METHODS:
            elapsed = []
            for r in range(TIMED_FITS):
                x = record(n, REPLICATES + r)
                start = time.perf_counter()
                wt.fit_ar(x, PHI.size, method)
                elapsed.append(time.perf_counter() - start)
            times[(n, method)] = float(np.median(elapsed))
            print(f"n={n:5d} {method:9s} median time={times[(n, method)]:.4f} s", flush=True)

    rows = ["n,method,rmse,rmse_se,bias_norm,sd_norm,median_time_s,replicates"]
    for n in NS:
        for method in wt.METHODS:
            e = errors[(n, method)]
            sq = (e ** 2).sum(1)
            rmse = np.sqrt(sq.mean())
            rmse_se = sq.std(ddof=1) / np.sqrt(sq.size) / (2 * rmse)   # delta method
            bias = np.linalg.norm(e.mean(0))
            sd = np.sqrt(e.var(0, ddof=1).sum())
            rows.append(f"{n},{method},{rmse:.6g},{rmse_se:.3g},{bias:.6g},{sd:.6g},"
                        f"{times[(n, method)]:.6g},{e.shape[0]}")
    (OUT / "fig6_results.csv").write_text("\n".join(rows) + "\n")
    np.savez(OUT / "fig6_estimates.npz", phi=PHI, ns=np.array(NS),
             **{f"{m}_{n}": errors[(n, m)] for n in NS for m in wt.METHODS})
    print("wrote", OUT / "fig6_results.csv")


if __name__ == "__main__":
    main()
