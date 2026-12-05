"""Theory vs measurement for the exact Mann-Whitney test: dynamic programme vs brute-force enumeration.

For two samples of equal size n:
    stats.u_counts (DP)              O(n^2 * m^2) = O(n^4) cells      -> slope ~4 on a log-log plot
    enumeration of all splits        O(C(2n, n) * n^2) ~ 4^n n^1.5    -> straight line on a log-*linear* plot
The DP cache is cleared before every timing, so each run builds its whole table.
Writes results/stats_scaling.csv and docs/img/stats_scaling.png.

usage: python scripts/stats_scaling.py
"""
import csv, time
import _paths  # noqa: F401  (src/ on the path, repository root as working directory)
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import stats


def timed(fn, repeat=3):
    best = float("inf")
    for _ in range(repeat):
        t = time.perf_counter(); fn(); best = min(best, time.perf_counter() - t)
    return best


def dp_once(n):
    stats.u_counts.cache_clear()
    stats.u_counts(n, n)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    rows = []
    for n in [4, 6, 8, 12, 16, 24, 32, 48]:
        rows.append(("dp", n, timed(lambda: dp_once(n))))
    for n in [3, 4, 5, 6, 7, 8, 9]:
        a, b = rng.normal(0, 1, n), rng.normal(0, 1, n)
        rows.append(("enumeration", n, timed(lambda: stats._mann_whitney_p_enumerate(a, b), 1)))
    with open("results/stats_scaling.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["method", "n", "seconds"]); w.writerows(rows)

    dp = np.array([(r[1], r[2]) for r in rows if r[0] == "dp"])
    en = np.array([(r[1], r[2]) for r in rows if r[0] == "enumeration"])
    big = dp[:, 0] >= 12                                  # small n: interpreter overhead dominates
    slope = np.polyfit(np.log(dp[big, 0]), np.log(dp[big, 1]), 1)[0]
    growth = np.exp(np.polyfit(en[2:, 0], np.log(en[2:, 1]), 1)[0])
    print(f"DP: log-log slope {slope:.2f} (theory 4)")
    print(f"enumeration: time grows by x{growth:.2f} per +1 in n (C(2n, n) grows towards x4)")
    for n, t in en:
        print(f"  n = {int(n)}: enumeration {t:.4f} s")

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].loglog(dp[:, 0], dp[:, 1], "o-", label=f"DP (slope {slope:.2f})")
    ax[0].loglog(en[:, 0], en[:, 1], "s-", label="enumeration")
    ax[0].set_xlabel("n = m (runs per method)"); ax[0].set_ylabel("seconds"); ax[0].set_title("log-log")
    ax[0].set_xticks([3, 5, 8, 12, 24, 48]); ax[0].set_xticklabels(["3", "5", "8", "12", "24", "48"])
    ax[0].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax[1].semilogy(dp[:, 0], dp[:, 1], "o-", label="DP")
    ax[1].semilogy(en[:, 0], en[:, 1], "s-", label=f"enumeration (x{growth:.1f} per n)")
    ax[1].set_xlabel("n = m"); ax[1].set_title("log-linear: exponential = straight line")
    for a in ax:
        a.grid(True, which="both", alpha=0.3); a.legend(fontsize=8)
    fig.suptitle("Exact Mann-Whitney p-value: dynamic programme vs enumeration")
    fig.tight_layout(); fig.savefig("docs/img/stats_scaling.png", dpi=120)
