"""
Thompson Sampling — Local Bit Growth Comparison
Parallelized: each (config, seed) pair runs as an independent worker.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.stats import beta as beta_dist
from multiprocessing import Pool, cpu_count

# ── Problem setup ──────────────────────────────────────────────────────────────
TRUE_MEANS = [0.4, 0.2]
T          = 10000
N_RUNS     = 200
SEED       = 42

# ── h(n) functions — must be top-level for pickle ──────────────────────────────

#def h_01n(n):    return max(1, int(0.1*(n**1.2)))
#def h_n(n):      return max(1, 0.1*n)
def h_sqrt(n):   return max(1, int( (n ** 0.5)))
#def h_n2(n):     return max(1, int(0.1*(n ** 2)))
def h_log2(n):   return max(1, int((np.log2(n + 1))))
def h_const(n):  return 8
#def h_exact(n):  return 64   # 2^64 grid points ≈ exact Beta

CONFIGS = [
    # (h_01n,  r"h(n) = $n^{1.2}$"),
    # (h_n,    r"h(n) = $n$"),
    (h_sqrt, r"h(n) = $\sqrt{n}$"),
    # (h_n2,   r"h(n) = $n^2$"),
    (h_log2, r"h(n) = $\log_2 n$"),
    (h_const,r"h(n) = 8"),
    # (h_exact,"h(n) = ∞  [exact TS]"),
 ]

COLORS = [
    "#185FA5", "#0F6E56", "#D85A30",
    "#993556", "#BA7517", "#5F5E5A", "#000000",
]
LINESTYLES = ["-", "-", "-", "-", "--", "--", ":"]

# ── Core algorithm ─────────────────────────────────────────────────────────────

def quantize(u, bits):
    bits = min(bits, 50)  # float64 has 52 mantissa bits; beyond this quantization is exact
    return np.ceil(u * (2 ** bits)) / (2 ** bits)


def sample_index(successes, failures, h_func):
    n     = successes + failures
    bits  = h_func(n)
    u     = np.random.uniform()
    u_hat = quantize(u, bits)
    return beta_dist.ppf(u_hat, successes + 1, failures + 1)


def run_thompson(args):
    """
    Worker function. Accepts a single tuple so Pool.map can call it.
    args: (true_means, T, h_func, seed)
    Returns: 1-D regret array of length T.
    """
    true_means, T, h_func, seed = args
    np.random.seed(seed)
    K       = len(true_means)
    mu_star = max(true_means)
    S       = np.zeros(K, dtype=int)
    F       = np.zeros(K, dtype=int)
    regret  = np.zeros(T)
    total   = 0.0
    for t in range(T):
        idx    = [sample_index(S[a], F[a], h_func) for a in range(K)]
        a      = int(np.argmax(idx))
        reward = int(np.random.random() < true_means[a])
        total += mu_star - true_means[a]
        if reward: S[a] += 1
        else:      F[a] += 1
        regret[t] = total
    return regret


def run_averaged_parallel(true_means, T, h_func, n_runs, pool):
    """
    Dispatches n_runs independent seeds to the pool for one h(n) config.
    Returns (mean_regret, std_regret) arrays of length T.
    """
    args = [(true_means, T, h_func, SEED + i) for i in range(n_runs)]
    runs = np.array(pool.map(run_thompson, args))
    return runs.mean(axis=0), runs.std(axis=0)


# ── Run ────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    n_workers = cpu_count()
    print(f"Running {len(CONFIGS)} configurations × {N_RUNS} trials "
          f"on {n_workers} workers...")

    results = []
    # One pool shared across all configs — avoids repeated fork overhead
    with Pool(processes=n_workers) as pool:
        for h_func, label in CONFIGS:
            mean_r, std_r = run_averaged_parallel(TRUE_MEANS, T, h_func, N_RUNS, pool)
            results.append((label, mean_r, std_r))
            print(f"  {label:22s}  R(T) = {mean_r[-1]:.1f}")

    # ── Plot ───────────────────────────────────────────────────────────────────

    t_vals = np.arange(1, T + 1)
    log_t  = np.log(t_vals)

    fig = plt.figure(figsize=(10, 6))
    fig.patch.set_facecolor("#FAFAFA")
    gs  = gridspec.GridSpec(1, 2, wspace=0.35)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    for ax in [ax1, ax2]:
        ax.set_facecolor("#FFFFFF")
        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)
        for spine in ["left", "bottom"]:
            ax.spines[spine].set_color("#CCCCCC")
        ax.tick_params(colors="#555555", labelsize=10)

    # Left: cumulative regret
    for i, (label, mean_r, std_r) in enumerate(results):
        c, ls = COLORS[i], LINESTYLES[i]
        ax1.plot(t_vals, mean_r, color=c, lw=1.8, ls=ls, label=label, zorder=2 + i)
        ax1.fill_between(t_vals,
                         mean_r - 0.5 * std_r,
                         mean_r + 0.5 * std_r,
                         color=c, alpha=0.08)
    ax1.set_xlabel("Timestep t", fontsize=11)
    ax1.set_ylabel("Cumulative regret", fontsize=11)
    ax1.set_title("Cumulative regret", fontsize=12)
    ax1.legend(fontsize=8, framealpha=0.9, loc="lower right")
    ax1.set_xlim(1, T)

    # Right: regret / log(t)
    for i, (label, mean_r, std_r) in enumerate(results):
        c, ls = COLORS[i], LINESTYLES[i]

        ratio_mean = mean_r / log_t
        ratio_std  = std_r / log_t

        ax2.plot(
            t_vals[10:],
            ratio_mean[10:],
            color=c,
            lw=1.8,
            ls=ls,
            label=label,
            zorder=2 + i
        )

        ax2.fill_between(
            t_vals[10:],
            (ratio_mean - 0.5 * ratio_std)[10:],
            (ratio_mean + 0.5 * ratio_std)[10:],
            color=c,
            alpha=0.08
        )
    ax2.set_xlabel("Timestep t", fontsize=11)
    ax2.set_ylabel("Regret / log(t)", fontsize=11)
    ax2.set_title("Regret / log(t)", fontsize=12)
    ax2.legend(fontsize=8, framealpha=0.9, loc="lower right")
    ax2.set_xlim(1, T)

    mu_star = max(TRUE_MEANS)
    arm_str = "  ".join(
        f"arm {a+1}: μ={m:.2f}" + (" ✓" if m == mu_star else f"  Δ={mu_star - m:.2f}")
        for a, m in enumerate(TRUE_MEANS)
    )
    fig.text(0.5, 0.01, arm_str, ha="center", fontsize=9, color="#888888")
    plt.suptitle("Thompson Sampling · Local Bit Growth Model",
                 fontsize=14, fontweight="medium", y=0.96)
    plt.tight_layout()
    #plt.savefig("/mnt/user-data/outputs/ts_parallel.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("Done. Plot saved to ts_parallel.png")