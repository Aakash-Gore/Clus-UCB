import numpy as np
import matplotlib.pyplot as plt
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import cpu_count
import time

# ─────────────────────────────────────────────────────────────────────────────
# KL helpers
# ─────────────────────────────────────────────────────────────────────────────

def kl_divergence_plus(p, q):
    if p == 1: p = 1 - 1e-15
    if q == 1: q = 1 - 1e-15
    if p == 0: p = 1e-15
    if q == 0: q = 1e-15
    if p >= q:
        return 0
    return p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))

def kl_divergence(p, q):
    if p == 1: p = 1 - 1e-15
    if q == 1: q = 1 - 1e-15
    if p == 0: p = 1e-15
    if q == 0: q = 1e-15
    return p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))

def kl_ucb(p_hat, t, n_pulls, c=3, precision=1e-4):
    if n_pulls == 0:
        return 1.0
    bound = np.log(t) / n_pulls + c * np.log(np.log(t)) / n_pulls
    low, high = p_hat, 1.0
    while high - low > precision:
        mid = (low + high) / 2
        if kl_divergence(p_hat, mid) > bound:
            high = mid
        else:
            low = mid
    return (low + high) / 2

def compute_clus_index(empirical_means, pulls, clusters, betas, t, precision=1e-4, c=3):
    n_arms = len(empirical_means)
    clus_indices = np.zeros(n_arms)
    log_term = np.log(t) + c * np.log(np.log(t))

    for x in range(len(clusters)):
        for i in clusters[x]:
            low, high = empirical_means[i], 1.0
            while high - low > precision:
                mid = (low + high) / 2
                kl_sum = pulls[i] * kl_divergence(empirical_means[i], mid) + \
                         sum(pulls[j] * kl_divergence_plus(empirical_means[j], mid - betas[x])
                             for j in clusters[x] if j != i)
                if kl_sum > log_term:
                    high = mid
                else:
                    low = mid
            clus_indices[i] = (low + high) / 2

    return clus_indices

def compute_kl_ucb_indices(empirical_means, pulls, t, c=3):
    n_arms = len(empirical_means)
    indices = np.zeros(n_arms)
    for i in range(n_arms):
        indices[i] = kl_ucb(empirical_means[i], t, pulls[i], c=c)
    return indices

# ─────────────────────────────────────────────────────────────────────────────
# Reward sequence (shared across all algorithms for fairness)
# ─────────────────────────────────────────────────────────────────────────────

def generate_rewards_sequence(seed, time_horizon, all_arms):
    np.random.seed(seed)
    n_arms = len(all_arms)
    reward_matrix = np.zeros((time_horizon, n_arms))
    for arm in range(n_arms):
        reward_matrix[:, arm] = np.random.binomial(1, all_arms[arm], time_horizon)
    return reward_matrix

# ─────────────────────────────────────────────────────────────────────────────
# Single simulation — all 4 algorithms
# ─────────────────────────────────────────────────────────────────────────────

def single_simulation_all_algorithms(seed, time_horizon, true_means, betas, update_frequency=50):
    clusters = [list(range(sum(len(true_means[i_]) for i_ in range(i)),
                           sum(len(true_means[i_]) for i_ in range(i + 1))))
                for i in range(len(true_means))]

    n_arms    = sum(len(c) for c in true_means)
    all_arms  = [arm for cluster in true_means for arm in cluster]
    optimal_mean = max(all_arms)

    reward_matrix = generate_rewards_sequence(seed, time_horizon, all_arms)

    progress_points = [int(time_horizon * p) for p in [0.1, 0.2, 0.3, 0.4, 0.5,
                                                        0.6, 0.7, 0.8, 0.9, 1.0]]

    algorithms = ['KL-UCB', 'Clus-UCB', 'Clus-UCB-V1', 'Clus-UCB-V2']

    # Per-algorithm state
    results = {alg: {
        'n_pulls':          np.zeros(n_arms),
        'rewards':          np.zeros(n_arms),
        'empirical_means':  np.zeros(n_arms),
        'regrets':          []
    } for alg in algorithms}

    # Cached decisions
    cached = {
        'KL-UCB':      {'indices': np.ones(n_arms), 'last_update': 0},
        'Clus-UCB':    {'indices': np.ones(n_arms), 'last_update': 0},
        'Clus-UCB-V1': {'indices': np.ones(n_arms), 'best_cluster': 0,
                        'chosen_arm': n_arms - 1, 'last_update': 0},
        'Clus-UCB-V2': {'indices': np.ones(n_arms), 'best_cluster': 0,
                        'chosen_arm': n_arms - 1, 'last_update': 0},
    }

    for t in range(1, time_horizon + 1):
        chosen_arms = {}
        should_update = (t % update_frequency == 0) or (t <= n_arms + 1)

        # ── Initialisation: pull each arm once ────────────────────────────────
        if t <= n_arms:
            for alg in algorithms:
                chosen_arms[alg] = t - 1
        else:
            # ── KL-UCB ────────────────────────────────────────────────────────
            if should_update:
                kl_indices = compute_kl_ucb_indices(
                    results['KL-UCB']['empirical_means'],
                    results['KL-UCB']['n_pulls'], t)
                cached['KL-UCB']['indices']     = kl_indices
                cached['KL-UCB']['last_update'] = t
            chosen_arms['KL-UCB'] = int(np.argmax(cached['KL-UCB']['indices']))

            # ── Clus-UCB (original) ───────────────────────────────────────────
            if should_update:
                c_indices = compute_clus_index(
                    results['Clus-UCB']['empirical_means'],
                    results['Clus-UCB']['n_pulls'], clusters, betas, t)
                cached['Clus-UCB']['indices']     = c_indices
                cached['Clus-UCB']['last_update'] = t
            chosen_arms['Clus-UCB'] = int(np.argmax(cached['Clus-UCB']['indices']))

            # ── Variant 1: best cluster via Clus-UCB, then KL-UCB (global t) ─
            if should_update:
                c_indices_v1 = compute_clus_index(
                    results['Clus-UCB-V1']['empirical_means'],
                    results['Clus-UCB-V1']['n_pulls'], clusters, betas, t)
                best_arm_v1  = int(np.argmax(c_indices_v1))
                best_clus_v1 = 0
                for cx, cl in enumerate(clusters):
                    if best_arm_v1 in cl:
                        best_clus_v1 = cx
                        break
                # KL-UCB within best cluster using global t
                kl_in_clus_v1 = compute_kl_ucb_indices(
                    results['Clus-UCB-V1']['empirical_means'],
                    results['Clus-UCB-V1']['n_pulls'], t)
                best_in_clus_v1 = clusters[best_clus_v1][
                    int(np.argmax([kl_in_clus_v1[k] for k in clusters[best_clus_v1]]))]
                cached['Clus-UCB-V1']['indices']      = c_indices_v1
                cached['Clus-UCB-V1']['best_cluster'] = best_clus_v1
                cached['Clus-UCB-V1']['chosen_arm']   = best_in_clus_v1
                cached['Clus-UCB-V1']['last_update']  = t
            chosen_arms['Clus-UCB-V1'] = cached['Clus-UCB-V1']['chosen_arm']

            # ── Variant 2: best cluster via Clus-UCB, then KL-UCB (cluster t) ─
            if should_update:
                c_indices_v2 = compute_clus_index(
                    results['Clus-UCB-V2']['empirical_means'],
                    results['Clus-UCB-V2']['n_pulls'], clusters, betas, t)
                best_arm_v2  = int(np.argmax(c_indices_v2))
                best_clus_v2 = 0
                for cx, cl in enumerate(clusters):
                    if best_arm_v2 in cl:
                        best_clus_v2 = cx
                        break
                # KL-UCB within best cluster using cluster pull count tau_c
                tau_c = max(int(sum(results['Clus-UCB-V2']['n_pulls'][k]
                                    for k in clusters[best_clus_v2])), 2)
                kl_in_clus_v2 = {k: kl_ucb(
                    results['Clus-UCB-V2']['empirical_means'][k],
                    tau_c,
                    results['Clus-UCB-V2']['n_pulls'][k])
                    for k in clusters[best_clus_v2]}
                best_in_clus_v2 = max(kl_in_clus_v2, key=kl_in_clus_v2.get)
                cached['Clus-UCB-V2']['indices']      = c_indices_v2
                cached['Clus-UCB-V2']['best_cluster'] = best_clus_v2
                cached['Clus-UCB-V2']['chosen_arm']   = best_in_clus_v2
                cached['Clus-UCB-V2']['last_update']  = t
            chosen_arms['Clus-UCB-V2'] = cached['Clus-UCB-V2']['chosen_arm']

        # ── Update statistics for all algorithms ──────────────────────────────
        for alg in algorithms:
            arm    = chosen_arms[alg]
            reward = reward_matrix[t - 1, arm]

            results[alg]['rewards'][arm]         += reward
            results[alg]['n_pulls'][arm]         += 1
            results[alg]['empirical_means'][arm]  = (results[alg]['rewards'][arm] /
                                                     results[alg]['n_pulls'][arm])
            instant_regret = optimal_mean - all_arms[arm]
            prev = results[alg]['regrets'][-1] if results[alg]['regrets'] else 0
            results[alg]['regrets'].append(prev + instant_regret)

        # ── Progress reporting ────────────────────────────────────────────────
        if t in progress_points:
            pct = int(t / time_horizon * 100)
            regret_str = "  |  ".join(
                f"{alg}: {results[alg]['regrets'][-1]:.1f}" for alg in algorithms)
            print(f"  [Seed {seed}] {pct:3d}% — step {t:,}  |  {regret_str}")

    return {alg: results[alg]['regrets'] for alg in algorithms}

# ─────────────────────────────────────────────────────────────────────────────
# Parallel runner
# ─────────────────────────────────────────────────────────────────────────────

def run_parallel_simulations(n_simulations, time_horizon, true_means, betas, update_frequency=50):
    print(f"\nRunning {n_simulations} simulations in parallel across {min(cpu_count(), n_simulations)} cores")
    print(f"Update frequency: every {update_frequency} steps")

    seeds = np.random.randint(0, 2**31, n_simulations)
    print(f"Seeds: {seeds}\n")

    algorithms = ['KL-UCB', 'Clus-UCB', 'Clus-UCB-V1', 'Clus-UCB-V2']
    all_results = {alg: [] for alg in algorithms}

    start = time.time()
    with ProcessPoolExecutor(max_workers=min(cpu_count(), n_simulations)) as executor:
        futures = {
            executor.submit(single_simulation_all_algorithms,
                            seed, time_horizon, true_means, betas, update_frequency): seed
            for seed in seeds
        }
        completed = 0
        for future in as_completed(futures):
            seed = futures[future]
            try:
                sim_results = future.result()
                for alg in algorithms:
                    all_results[alg].append(sim_results[alg])
                completed += 1
                print(f"✓ Simulation {completed}/{n_simulations} complete (seed {seed})")
            except Exception as exc:
                print(f"✗ Simulation seed {seed} failed: {exc}")

    print(f"\nAll done in {time.time() - start:.1f}s")
    return all_results

# ─────────────────────────────────────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────────────────────────────────────

def plot_results(all_results, n_simulations, true_means, betas):
    algorithms = ['KL-UCB', 'Clus-UCB', 'Clus-UCB-V1', 'Clus-UCB-V2']
    colors     = ['#e41a1c', '#377eb8', '#4daf4a', '#ff7f00']
    labels     = ['KL-UCB', 'Clus-UCB (original)',
                  'Clus-UCB V1 (global time)', 'Clus-UCB V2 (cluster time)']

    plt.figure(figsize=(12, 6))

    for alg, color, label in zip(algorithms, colors, labels):
        arr        = np.array(all_results[alg])
        mean_reg   = np.mean(arr, axis=0)
        std_reg    = np.std(arr, axis=0)
        ci         = 1.96 * std_reg / np.sqrt(n_simulations)
        steps      = np.arange(len(mean_reg))

        plt.plot(steps, mean_reg, label=label, color=color, linewidth=2)
        plt.fill_between(steps, mean_reg - ci, mean_reg + ci, alpha=0.15, color=color)

    plt.xlabel("Timestep", fontsize=12)
    plt.ylabel("Cumulative Expected Regret", fontsize=12)
    plt.title(f"KL-UCB vs Clus-UCB Variants  ({n_simulations} simulations, 95% CI shaded)", fontsize=13)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("bandit_comparison.png", dpi=150, bbox_inches="tight")
    print("Plot saved to bandit_comparison.png")
    plt.show()

def print_final_stats(all_results, n_simulations):
    algorithms = ['KL-UCB', 'Clus-UCB', 'Clus-UCB-V1', 'Clus-UCB-V2']
    print("\nFinal Regret (mean ± 95% CI)")
    print("=" * 55)
    final = {}
    for alg in algorithms:
        arr   = np.array(all_results[alg])
        mean  = np.mean(arr[:, -1])
        ci    = 1.96 * np.std(arr[:, -1]) / np.sqrt(n_simulations)
        final[alg] = mean
        print(f"  {alg:<20}: {mean:8.2f} ± {ci:.2f}")

    print("\nImprovement over KL-UCB")
    print("=" * 55)
    for alg in algorithms[1:]:
        imp = (final['KL-UCB'] - final[alg]) / final['KL-UCB'] * 100
        print(f"  {alg:<20}: {imp:+.1f}%")

# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    true_means = [[0.40, 0.41, 0.42], [0.60, 0.61, 0.62]]
    betas      = [0.02, 0.02]

    time_horizon      = 1000000
    n_simulations     = 100
    update_frequency  = 50

    all_arms     = [arm for cluster in true_means for arm in cluster]
    n_arms       = len(all_arms)
    n_clusters   = len(true_means)
    optimal_mean = max(all_arms)

    print("=" * 60)
    print("Bandit Algorithm Comparison")
    print("=" * 60)
    print(f"Time horizon    : {time_horizon:,}")
    print(f"Simulations     : {n_simulations}")
    print(f"Update frequency: {update_frequency}")
    print(f"Arms per cluster: {[len(c) for c in true_means]}")
    print(f"True means      : {true_means}")
    print(f"Betas           : {betas}")
    print(f"Optimal mean    : {optimal_mean}")
    print(f"CPU cores       : {cpu_count()}")
    print("=" * 60)

    all_results = run_parallel_simulations(
        n_simulations, time_horizon, true_means, betas, update_frequency)

    if all(len(v) > 0 for v in all_results.values()):
        print_final_stats(all_results, n_simulations)
        plot_results(all_results, n_simulations, true_means, betas)
    else:
        print("Some simulations failed — check errors above.")
