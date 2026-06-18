"""
OSLB-Clus: OSLB(epsilon) from Magureanu et al. (2014) with the Lipschitz
index b_k(n) replaced by the Clus-UCB index from main3.py.

The cluster-aware LP replaces the Lipschitz LP for computing exploration ratios.
Compares KL-UCB, Clus-UCB, and OSLB-Clus(epsilon) on the same bandit instances.
"""

import numpy as np
import matplotlib.pyplot as plt
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import cpu_count
import time


# ─────────────────────────────────────────────────────────────
# KL utilities
# ─────────────────────────────────────────────────────────────

def _kl(p, q):
    """KL(Ber(p) || Ber(q))."""
    p = min(max(float(p), 1e-15), 1 - 1e-15)
    q = min(max(float(q), 1e-15), 1 - 1e-15)
    return p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))


def _kl_plus(p, q):
    """I+(p, q) = KL(p, q) if p < q, else 0."""
    return _kl(p, q) if p < q else 0.0


# ─────────────────────────────────────────────────────────────
# KL-UCB index
# ─────────────────────────────────────────────────────────────

def _klucb(p_hat, n_pulls, log_term, prec=1e-4):
    """sup{q in [p_hat, 1] : n_pulls * KL(p_hat, q) <= log_term}."""
    if n_pulls == 0:
        return 1.0
    lo, hi = p_hat, 1.0
    while hi - lo > prec:
        mid = (lo + hi) / 2
        if n_pulls * _kl(p_hat, mid) > log_term:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


# ─────────────────────────────────────────────────────────────
# Clus-UCB index (identical to main3.py but f_n is explicit)
# ─────────────────────────────────────────────────────────────

def clus_indices(emp, pulls, clusters, betas, f_n, prec=1e-4):
    """
    For arm i in cluster x:
      b_i = sup{q in [emp[i], 1] :
        pulls[i]*KL(emp[i], q)
        + sum_{j in C_x, j!=i} pulls[j]*I+(emp[j], q - betas[x])  <=  f_n}
    """
    n = len(emp)
    b = np.zeros(n)
    for x, cl in enumerate(clusters):
        bx = betas[x]
        for i in cl:
            if pulls[i] == 0:
                b[i] = 1.0
                continue
            lo, hi = emp[i], 1.0
            while hi - lo > prec:
                mid = (lo + hi) / 2
                s = pulls[i] * _kl(emp[i], mid)
                for j in cl:
                    if j != i:
                        s += pulls[j] * _kl_plus(emp[j], mid - bx)
                if s > f_n:
                    hi = mid
                else:
                    lo = mid
            b[i] = (lo + hi) / 2
    return b


# ─────────────────────────────────────────────────────────────
# Cluster-aware LP  (OSLB exploration ratios)
# ─────────────────────────────────────────────────────────────

def _exploration_ratios(emp, clusters, betas, n_arms):
    """
    Analytical exploration ratios from Gore & Chaporkar Clus-UCB paper, Theorem 1.

    For arm k in cluster c:
        c_hat_k = 1 / (alpha_c^k * L_c)

    where (using empirical means as plug-in estimates):
        alpha_c^k = I+(emp[k], theta*) - I+(emp[k], theta* - beta_c)
        b_c^k     = I+(emp[k], theta* - beta_c)
        L_c       = 1 + sum_{j in C_c} b_c^j / alpha_c^j   (cluster-level, same for all k in c)
    """
    theta_star = float(np.max(emp))
    c_hat = np.zeros(n_arms)

    for x, cl in enumerate(clusters):
        bx = betas[x]
        confuse = theta_star - bx

        # Per-arm alpha and b for every arm in this cluster
        alpha = {}
        b = {}
        for j in cl:
            b[j]     = _kl_plus(emp[j], confuse)
            alpha[j] = _kl_plus(emp[j], theta_star) - b[j]

        # L_c is cluster-level: 1 + sum_{j in C_c} b_c^j / alpha_c^j
        L_c = 1.0
        for j in cl:
            if alpha[j] > 1e-15:
                L_c += b[j] / alpha[j]

        # c_hat_k = 1 / (alpha_c^k * L_c) for each suboptimal arm k
        for k in cl:
            if emp[k] >= theta_star - 1e-10:
                continue
            if alpha[k] > 1e-15:
                c_hat[k] = 1.0 / (alpha[k] * L_c)

    return c_hat


# ─────────────────────────────────────────────────────────────
# Single simulation
# ─────────────────────────────────────────────────────────────

def single_simulation(seed, T, true_means_nested, betas, upd_freq=10):
    """
    Run one trial and return cumulative regret for all algorithms.

    Algorithms compared:
      - KL-UCB
      - Clus-UCB      (same index, argmax selection)
      - OSLB-Clus     uses sqrt exploration: pull k_bar if t_{k_bar} < sqrt(t_{k_ul})
    """
    # Build cluster index lists and flat arm list
    clusters, flat = [], []
    pos = 0
    for cl in true_means_nested:
        clusters.append(list(range(pos, pos + len(cl))))
        flat.extend(cl)
        pos += len(cl)
    n_arms = pos
    opt = max(flat)

    np.random.seed(seed)
    # Pre-generate all rewards
    rew_mat = np.column_stack([
        np.random.binomial(1, flat[a], T) for a in range(n_arms)
    ])

    alg_names = ['KL-UCB', 'Clus-UCB', 'OSLB-Clus']

    pulls  = {a: np.zeros(n_arms) for a in alg_names}
    sumr   = {a: np.zeros(n_arms) for a in alg_names}
    emp    = {a: np.zeros(n_arms) for a in alg_names}
    regret = {a: [0.0]            for a in alg_names}

    # Per-algorithm state
    cached  = {a: 0               for a in alg_names}
    c_hat   = np.zeros(n_arms)   # exploration ratios for OSLB-Clus

    C_KL = 3   # KL-UCB constant (matches main3.py)

    for t in range(1, T + 1):
        update = (t <= n_arms) or (t % upd_freq == 0)

        # f(n) matching main3.py: log(t) + C_KL * log(log(t))
        f_n = (np.log(t) + C_KL * np.log(np.log(t))) if t >= 3 else np.log(max(t, 2))

        for alg in alg_names:
            em = emp[alg]
            p  = pulls[alg]

            # ── Initial round-robin pulls ──────────────────────
            if t <= n_arms:
                arm = t - 1

            # ── Cached (no update this round; OSLB always recomputes) ─
            elif not update and 'OSLB' not in alg:
                arm = cached[alg]

            # ── KL-UCB ─────────────────────────────────────────
            elif alg == 'KL-UCB':
                lt = np.log(t) + C_KL * np.log(np.log(t)) if t >= 3 else f_n
                arm = int(np.argmax([_klucb(em[i], p[i], lt) for i in range(n_arms)]))

            # ── Clus-UCB ───────────────────────────────────────
            elif alg == 'Clus-UCB':
                arm = int(np.argmax(clus_indices(em, p, clusters, betas, f_n)))

            # ── OSLB-Clus ──────────────────────────────────────
            else:
                # Step 1: analytical exploration ratios (Gore & Chaporkar)
                c_hat = _exploration_ratios(em, clusters, betas, n_arms)

                # Step 2: Clus-UCB indexes (replacing paper's b_k(n))
                b = clus_indices(em, p, clusters, betas, f_n)

                # Step 3: leader = arm with highest empirical mean
                L = int(np.argmax(em))
                theta_hat_star = em[L]
                max_other_b = max((b[k] for k in range(n_arms) if k != L),
                                  default=0.0)

                # Step 4: if leader dominates all indexes → exploit
                if theta_hat_star >= max_other_b:
                    arm = L

                else:
                    # Step 5: LP-guided exploration (sqrt rule)
                    log_t = np.log(t)
                    K_minus = [k for k in range(n_arms)
                               if em[k] < theta_hat_star - 1e-10]

                    # Under-explored set Ke: suboptimal arms with pulls < c_hat * log(t)
                    Ke = [k for k in K_minus if p[k] <= c_hat[k] * log_t]

                    # k_underline: overall least-played arm
                    k_ul = int(np.argmin(p))

                    if not Ke:
                        arm = k_ul
                    else:
                        # k_bar: least-played among under-explored (LP-guided)
                        k_bar = min(Ke, key=lambda k: p[k])

                        # sqrt rule: pull k_bar if it lags behind sqrt(t_{k_ul})
                        if p[k_bar] < np.sqrt(p[k_ul]):
                            arm = k_bar
                        else:
                            arm = k_ul

            # Cache chosen arm for non-update steps (applies to all algorithms)
            if update:
                cached[alg] = arm

            # ── Pull arm & update statistics ───────────────────
            r = rew_mat[t - 1, arm]
            sumr[alg][arm]  += r
            pulls[alg][arm] += 1
            emp[alg][arm]    = sumr[alg][arm] / pulls[alg][arm]
            regret[alg].append(regret[alg][-1] + opt - flat[arm])

    return {a: regret[a] for a in alg_names}


# ─────────────────────────────────────────────────────────────
# Parallel runner
# ─────────────────────────────────────────────────────────────

def _worker(args):
    return single_simulation(*args)


def run_simulations(n_sims, T, true_means, betas, upd_freq=10):
    seeds = np.random.randint(0, 2**31, n_sims)
    arg_list = [(s, T, true_means, betas, upd_freq) for s in seeds]

    alg_names = ['KL-UCB', 'Clus-UCB', 'OSLB-Clus']
    all_res = {a: [] for a in alg_names}
    done = 0

    with ProcessPoolExecutor(max_workers=min(cpu_count(), n_sims)) as ex:
        futs = {ex.submit(_worker, args): args[0] for args in arg_list}
        for fut in as_completed(futs):
            try:
                res = fut.result()
                for a in alg_names:
                    all_res[a].append(res[a])
                done += 1
                if done % 20 == 0:
                    print(f"    {done}/{n_sims} sims complete")
            except Exception as e:
                print(f"    Sim failed: {e}")

    return all_res


# ─────────────────────────────────────────────────────────────
# Analysis
# ─────────────────────────────────────────────────────────────

def _ttest_rel(a, b):
    """Paired t-test (two-tailed), numpy-only. Returns (t_stat, p_value)."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    n = len(d)
    t = np.mean(d) / (np.std(d, ddof=1) / np.sqrt(n))
    # For n >= 30, normal approximation is accurate to 3 decimal places
    p = 2.0 * (1.0 - 0.5 * (1.0 + np.sign(t) * np.sqrt(1.0 - np.exp(-2.0 * t * t / np.pi))))
    # Clamp to [0, 1]
    p = float(np.clip(p, 0.0, 1.0))
    return float(t), p


def analyze(all_res, n_sims, label):
    alg_names = ['KL-UCB', 'Clus-UCB', 'OSLB-Clus']
    print(f"\n{'='*70}")
    print(f"  {label}")
    print(f"{'='*70}")

    finals = {a: np.array(all_res[a])[:, -1] for a in alg_names}

    print("\n  Mean final regret (mean +/- 95% CI):")
    for a in alg_names:
        m  = np.mean(finals[a])
        se = np.std(finals[a], ddof=1) / np.sqrt(n_sims)
        print(f"    {a:32s}: {m:8.2f} +/- {1.96*se:6.2f}")

    print("\n  vs KL-UCB:")
    kl = finals['KL-UCB']
    for a in alg_names[1:]:
        diff = kl - finals[a]
        pct  = np.mean(diff) / np.mean(kl) * 100
        _, p = _ttest_rel(kl, finals[a])
        sig  = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'
        print(f"    {a:32s}: {pct:+6.1f}%  p={p:.4f} {sig}")

    print("\n  vs Clus-UCB:")
    cl = finals['Clus-UCB']
    for a in alg_names[2:]:
        diff = cl - finals[a]
        pct  = np.mean(diff) / np.mean(cl) * 100
        _, p = _ttest_rel(cl, finals[a])
        sig  = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'
        print(f"    {a:32s}: {pct:+6.1f}%  p={p:.4f} {sig}")

    # Final ranking
    ranked = sorted(alg_names, key=lambda a: np.mean(finals[a]))
    print(f"\n  Ranking (lowest regret first):")
    for rank, a in enumerate(ranked, 1):
        print(f"    {rank}. {a}: {np.mean(finals[a]):.2f}")


# ─────────────────────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────────────────────

def plot_all(all_res_dict, n_sims, beta_configs):
    alg_names = ['KL-UCB', 'Clus-UCB', 'OSLB-Clus']
    colors    = ['royalblue', 'crimson', 'seagreen']
    lstyles   = ['-', '-', '--']
    lwidths   = [2.5, 2.5, 1.8]

    n_cfg = len(beta_configs)
    fig, axes = plt.subplots(n_cfg, 1, figsize=(14, 6 * n_cfg))
    if n_cfg == 1:
        axes = [axes]

    for idx, (betas, label) in enumerate(beta_configs):
        ax  = axes[idx]
        res = all_res_dict[label]

        for ai, alg in enumerate(alg_names):
            arr  = np.array(res[alg])
            mean = np.mean(arr, axis=0)
            se   = np.std(arr, axis=0, ddof=1) / np.sqrt(n_sims)
            T    = len(mean)
            step = max(1, T // 20)
            ts   = np.arange(T)

            ax.plot(mean, label=alg, color=colors[ai],
                    linestyle=lstyles[ai], linewidth=lwidths[ai])
            ax.fill_between(ts,
                            mean - 1.96 * se,
                            mean + 1.96 * se,
                            color=colors[ai], alpha=0.12)

        ax.set_title(label, fontsize=14, fontweight='bold')
        ax.set_xlabel("Time Step",          fontsize=12)
        ax.set_ylabel("Cumulative Regret",  fontsize=12)
        ax.legend(fontsize=10, loc='upper left', framealpha=0.9)
        ax.grid(True, alpha=0.3)
        ax.tick_params(labelsize=11)

    fig.suptitle(
        "OSLB-Clus(sqrt) vs KL-UCB vs Clus-UCB\n"
        "(OSLB with Clus-UCB index + sqrt exploration rule)",
        fontsize=15, fontweight='bold', y=1.01
    )
    plt.tight_layout()
    plt.savefig('oslb_clus_comparison.png', dpi=150, bbox_inches='tight')
    print("\nFigure saved: oslb_clus_comparison.png")
    plt.show()


# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────

if __name__ == '__main__':
    # ── Same bandit instances as main3.py ──────────────────────────────────
    true_means = [[0.3, 0.7], [0.1, 0.2, 0.8]]
    beta_configs = [
        ([0.4, 0.7], "β=[0.4, 0.7]  Moderate clusters"),
        ([0.0, 0.7], "β=[0.0, 0.7]  Tight first cluster"),
        ([0.4, 0.2], "β=[0.4, 0.2]  Tight second cluster"),
    ]

    T          = int(1e5)
    n_sims     = 200
    upd_freq   = 10

    n_arms = sum(len(c) for c in true_means)
    opt    = max(arm for cl in true_means for arm in cl)

    print("=" * 70)
    print("OSLB-Clus(sqrt)  vs  KL-UCB  vs  Clus-UCB")
    print("=" * 70)
    print(f"  Arms:         {[arm for cl in true_means for arm in cl]}")
    print(f"  Clusters:     {true_means}")
    print(f"  Optimal mean: {opt}")
    print(f"  Exploration:  sqrt rule  (pull k_bar if t_k_bar < sqrt(t_k_ul))")
    print(f"  T={T:,}   sims={n_sims}   upd_freq={upd_freq}   cores={cpu_count()}")
    print("=" * 70)

    all_res_dict = {}

    for betas, label in beta_configs:
        print(f"\n── {label} ──")
        t0  = time.time()
        res = run_simulations(n_sims, T, true_means, betas, upd_freq)
        print(f"  Done in {time.time() - t0:.1f}s")
        all_res_dict[label] = res
        analyze(res, n_sims, label)

    print("\n" + "=" * 70)
    print("GENERATING PLOTS")
    print("=" * 70)
    plot_all(all_res_dict, n_sims, beta_configs)

    print("\n" + "=" * 70)
    print("CROSS-CONFIGURATION SUMMARY")
    print("=" * 70)
    alg_names = ['KL-UCB', 'Clus-UCB', 'OSLB-Clus']
    for label in all_res_dict:
        res    = all_res_dict[label]
        finals = {a: np.mean(np.array(res[a])[:, -1]) for a in alg_names}
        best   = min(finals, key=finals.get)
        print(f"\n  {label}")
        print(f"    Best: {best}  (regret={finals[best]:.2f})")
        kl_r = finals['KL-UCB']
        for a in alg_names[1:]:
            imp = (kl_r - finals[a]) / kl_r * 100
            tag = f"{imp:+.1f}% vs KL-UCB"
            print(f"    {a:32s}: {finals[a]:8.2f}   {tag}")
