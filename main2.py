import numpy as np
import matplotlib.pyplot as plt
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import cpu_count
import time
import warnings
from scipy.stats import beta, ttest_rel, norm, t as t_dist

def kl_divergence_plus(p, q):
    if p == 1:
        p = 1 - 1e-15
    if q == 1:
        q = 1 - 1e-15
    if p == 0:
        p = 1e-15
    if q == 0:
        q = 1e-15
    if p >= q:
        return 0
    return p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))

def kl_divergence(p, q):
    if p == 1:
        p = 1 - 1e-15
    if q == 1:
        q = 1 - 1e-15
    if p == 0:
        p = 1e-15
    if q == 0:
        q = 1e-15
    return p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))

def kl_ucb(p_hat, t, n_pulls, c=3, precision=1e-4):
    if n_pulls == 0:
        return 1
    bound = np.log(t) / n_pulls + c * np.log(np.log(t)) / n_pulls
    low, high = p_hat, 1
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
    n_clus = len(clusters)

    for x in range(n_clus):
        for i in clusters[x]:
            low, high = empirical_means[i], 1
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

def compute_oslb_lp_solution(empirical_means, clusters, betas, theta_star):
    """Analytical LP solution for each arm k in cluster c.

    alpha_c^k = I+(theta_k, theta*)  -  I+(theta_k, theta* - beta_c)
    L_c       = 1 + sum_{k in cluster_c} I+(theta_k, theta* - beta_c) / alpha_c^k
    c_k       = 1 / (alpha_c^k * L_c)

    Returns array of c_k values (inf when alpha_k = 0, meaning no forced exploration needed).
    """
    n_arms = len(empirical_means)
    c_vals = np.full(n_arms, np.inf)

    for c_idx, cluster in enumerate(clusters):
        beta_c = betas[c_idx]
        theta_star_minus_beta = theta_star - beta_c

        # alpha_k for every arm in cluster c
        alpha_vals = {}
        for k in cluster:
            theta_k = empirical_means[k]
            alpha_k = (kl_divergence_plus(theta_k, theta_star) -
                       kl_divergence_plus(theta_k, theta_star_minus_beta))
            alpha_vals[k] = alpha_k

        # L_c = 1 + sum over ALL arms in cluster c
        L_c = 1.0
        for k in cluster:
            if alpha_vals[k] > 0:
                L_c += kl_divergence_plus(empirical_means[k], theta_star_minus_beta) / alpha_vals[k]

        # c_k = 1 / (alpha_k * L_c)
        for k in cluster:
            if alpha_vals[k] > 0:
                c_vals[k] = 1.0 / (alpha_vals[k] * L_c)
            # else: remains inf — near-optimal arm, no forced exploration

    return c_vals

# OSLB variants: three epsilon values and one sqrt condition
OSLB_VARIANTS = ['OSLB-e1', 'OSLB-e01', 'OSLB-e001', 'OSLB-sqrt']
OSLB_PARAMS = {
    'OSLB-e1':   {'epsilon': 1.0,  'use_sqrt': False},
    'OSLB-e01':  {'epsilon': 0.1,  'use_sqrt': False},
    'OSLB-e001': {'epsilon': 0.01, 'use_sqrt': False},
    'OSLB-sqrt': {'epsilon': None, 'use_sqrt': True},
}

def tlp_mean_policy(empirical_means, n_pulls, clusters, t, c=3):
    """TLP Mean Policy with KL-UCB"""
    if t <= len(empirical_means):
        return t - 1

    cluster_rewards = []
    cluster_pulls = []

    for cluster in clusters:
        if not cluster:
            continue
        total_successes = sum(empirical_means[i] * n_pulls[i] for i in cluster)
        total_pulls = sum(n_pulls[i] for i in cluster)

        if total_pulls == 0:
            cluster_reward = 0.5
        else:
            cluster_reward = total_successes / total_pulls

        cluster_rewards.append(cluster_reward)
        cluster_pulls.append(total_pulls)

    cluster_kl_ucb_values = []
    for i, (reward, pulls) in enumerate(zip(cluster_rewards, cluster_pulls)):
        if pulls == 0:
            cluster_kl_ucb_values.append(float('inf'))
        else:
            cluster_kl_ucb_values.append(kl_ucb(reward, t, pulls, c))

    selected_cluster_idx = np.argmax(cluster_kl_ucb_values)
    selected_cluster = clusters[selected_cluster_idx]

    cluster_kl_ucb_values = []
    for i in selected_cluster:
        if n_pulls[i] == 0:
            cluster_kl_ucb_values.append(float('inf'))
        else:
            cluster_kl_ucb_values.append(kl_ucb(empirical_means[i], t, n_pulls[i], c))

    selected_arm_idx = np.argmax(cluster_kl_ucb_values)
    return selected_cluster[selected_arm_idx]

def tlp_max_policy(empirical_means, n_pulls, clusters, t, c=3):
    """TLP Max Policy with KL-UCB"""
    if t <= len(empirical_means):
        return t - 1

    cluster_rewards = []
    cluster_pulls = []

    for cluster in clusters:
        if not cluster:
            continue

        best_arm_idx = -1
        best_reward = -1
        best_pulls = 0

        for i in cluster:
            if n_pulls[i] == 0:
                best_arm_idx = i
                best_reward = 1.0
                best_pulls = 0
                break
            elif empirical_means[i] > best_reward:
                best_arm_idx = i
                best_reward = empirical_means[i]
                best_pulls = n_pulls[i]

        if best_arm_idx == -1:
            best_reward = 0.5
            best_pulls = 1

        cluster_rewards.append(best_reward)
        cluster_pulls.append(best_pulls)

    cluster_kl_ucb_values = []
    for i, (reward, pulls) in enumerate(zip(cluster_rewards, cluster_pulls)):
        if pulls == 0:
            cluster_kl_ucb_values.append(float('inf'))
        else:
            cluster_kl_ucb_values.append(kl_ucb(reward, t, pulls, c))

    selected_cluster_idx = np.argmax(cluster_kl_ucb_values)
    selected_cluster = clusters[selected_cluster_idx]

    cluster_kl_ucb_values = []
    for i in selected_cluster:
        if n_pulls[i] == 0:
            cluster_kl_ucb_values.append(float('inf'))
        else:
            cluster_kl_ucb_values.append(kl_ucb(empirical_means[i], t, n_pulls[i], c))

    selected_arm_idx = np.argmax(cluster_kl_ucb_values)
    return selected_cluster[selected_arm_idx]

def generate_rewards_sequence(seed, time_horizon, all_arms):
    """Pre-generate reward sequences for reproducible comparisons"""
    np.random.seed(seed)
    n_arms = len(all_arms)
    reward_matrix = np.zeros((time_horizon, n_arms))
    for arm in range(n_arms):
        reward_matrix[:, arm] = np.random.binomial(1, all_arms[arm], time_horizon)
    return reward_matrix

def single_simulation_comparison(seed, time_horizon, true_means, betas, update_frequency=10, verbose=True):
    """Run all algorithms with the same seed and reward sequence"""
    clusters = [list(range(sum(len(cluster) for cluster in true_means[:i]),
                          sum(len(cluster) for cluster in true_means[:i+1])))
                for i in range(len(true_means))]

    n_arms = sum(len(cluster) for cluster in true_means)
    all_arms = [arm for cluster in true_means for arm in cluster]
    optimal_mean = max(all_arms)

    reward_matrix = generate_rewards_sequence(seed, time_horizon, all_arms)
    burn_in_period = int(0.0 * time_horizon)
    progress_points = [int(time_horizon * p) for p in [0.2, 0.4, 0.6, 0.8]]

    base_algorithms = ['KL-UCB', 'Clus-UCB', 'TLP-Mean-KL', 'TLP-Max-KL']
    algorithms = base_algorithms + OSLB_VARIANTS
    results = {}

    for alg in algorithms:
        results[alg] = {
            'n_pulls': np.zeros(n_arms),
            'rewards': np.zeros(n_arms),
            'empirical_means': np.zeros(n_arms),
            'regrets': []
        }

    cached_decisions = {alg: {'arm': 0} for alg in algorithms}

    if verbose:
        print(f"    Simulation seed {seed} started")

    for t in range(1, time_horizon + 1):
        chosen_arms = {}
        should_update = (t % update_frequency == 0) or (t <= n_arms)

        if t > 2:
            loglog_threshold = np.log(np.log(t))
        else:
            loglog_threshold = 0

        # ── KL-UCB ──────────────────────────────────────────────────────────
        if t <= n_arms:
            chosen_arms['KL-UCB'] = t - 1
        else:
            if should_update:
                kl_indices = np.array([kl_ucb(results['KL-UCB']['empirical_means'][i], t,
                                               results['KL-UCB']['n_pulls'][i])
                                       for i in range(n_arms)])
                cached_decisions['KL-UCB']['arm'] = int(np.argmax(kl_indices))
            chosen_arms['KL-UCB'] = cached_decisions['KL-UCB']['arm']

        # ── Clus-UCB (with forced exploration) ──────────────────────────────
        if t <= n_arms:
            chosen_arms['Clus-UCB'] = t - 1
        else:
            underexplored = [i for i in range(n_arms)
                             if results['Clus-UCB']['n_pulls'][i] < loglog_threshold]
            if underexplored:
                chosen_arms['Clus-UCB'] = underexplored[0]
            else:
                if should_update:
                    clus_indices = compute_clus_index(results['Clus-UCB']['empirical_means'],
                                                      results['Clus-UCB']['n_pulls'],
                                                      clusters, betas, t)
                    cached_decisions['Clus-UCB']['arm'] = int(np.argmax(clus_indices))
                chosen_arms['Clus-UCB'] = cached_decisions['Clus-UCB']['arm']

        # ── TLP-Mean-KL ──────────────────────────────────────────────────────
        if t <= n_arms:
            chosen_arms['TLP-Mean-KL'] = t - 1
        else:
            if should_update:
                cached_decisions['TLP-Mean-KL']['arm'] = tlp_mean_policy(
                    results['TLP-Mean-KL']['empirical_means'],
                    results['TLP-Mean-KL']['n_pulls'], clusters, t)
            chosen_arms['TLP-Mean-KL'] = cached_decisions['TLP-Mean-KL']['arm']

        # ── TLP-Max-KL ───────────────────────────────────────────────────────
        if t <= n_arms:
            chosen_arms['TLP-Max-KL'] = t - 1
        else:
            if should_update:
                cached_decisions['TLP-Max-KL']['arm'] = tlp_max_policy(
                    results['TLP-Max-KL']['empirical_means'],
                    results['TLP-Max-KL']['n_pulls'], clusters, t)
            chosen_arms['TLP-Max-KL'] = cached_decisions['TLP-Max-KL']['arm']

        # ── OSLB variants ────────────────────────────────────────────────────
        for alg_name in OSLB_VARIANTS:
            if t <= n_arms:
                chosen_arms[alg_name] = t - 1
            else:
                if should_update:
                    em    = results[alg_name]['empirical_means']
                    pulls = results[alg_name]['n_pulls']

                    # Step 1: leader arm and its Clus indices
                    leader         = int(np.argmax(em))
                    theta_star_hat = em[leader]
                    clus_indices   = compute_clus_index(em, pulls, clusters, betas, t)

                    # Step 2: analytical LP solution — c_k per arm
                    c_vals = compute_oslb_lp_solution(em, clusters, betas, theta_star_hat)

                    # Step 3: suboptimal arms and exploration set
                    K_minus   = [k for k in range(n_arms) if em[k] < theta_star_hat]
                    log_n     = np.log(t)
                    K_explore = [k for k in K_minus if pulls[k] <= c_vals[k] * log_n]

                    # Step 4: t_low — globally least-played arm k̲
                    k_underbar = int(np.argmin(pulls))
                    t_low      = pulls[k_underbar]

                    # Step 5: arm selection
                    other_clus = [clus_indices[k] for k in range(n_arms) if k != leader]

                    if not other_clus or theta_star_hat >= max(other_clus):
                        # Leader dominates all Clus indices → play leader
                        selected = leader
                    elif K_explore:
                        # k̄: least-played arm in exploration set, t_up its pull count
                        k_bar = min(K_explore, key=lambda k: pulls[k])
                        t_up  = pulls[k_bar]

                        params = OSLB_PARAMS[alg_name]
                        if params['use_sqrt']:
                            cond = t_low < np.sqrt(t_up)
                        else:
                            cond = t_low < (params['epsilon'] / n_arms) * t_up

                        selected = k_underbar if cond else k_bar
                    else:
                        # All suboptimal arms are sufficiently explored → play leader
                        selected = leader

                    cached_decisions[alg_name]['arm'] = selected

                chosen_arms[alg_name] = cached_decisions[alg_name]['arm']

        # ── Update all algorithms ────────────────────────────────────────────
        for alg in algorithms:
            chosen_arm = chosen_arms[alg]
            reward     = reward_matrix[t - 1, chosen_arm]

            results[alg]['rewards'][chosen_arm]       += reward
            results[alg]['n_pulls'][chosen_arm]       += 1
            results[alg]['empirical_means'][chosen_arm] = (
                results[alg]['rewards'][chosen_arm] /
                results[alg]['n_pulls'][chosen_arm]
            )

            if t == burn_in_period + 1:
                results[alg]['regrets'] = [0]
            elif t > burn_in_period:
                inst_regret = optimal_mean - all_arms[chosen_arm]
                results[alg]['regrets'].append(results[alg]['regrets'][-1] + inst_regret)

        if verbose and t in progress_points:
            print(f"    [Seed {seed}] {(t / time_horizon) * 100:3.0f}% complete")

    if verbose:
        regret_str = ", ".join(
            [f"{alg}: {results[alg]['regrets'][-1]:.1f}" for alg in algorithms])
        print(f"    [Seed {seed}] Complete - Final regrets: {regret_str}")

    return {alg: results[alg]['regrets'] for alg in algorithms}

def run_parallel_simulations(n_simulations, time_horizon, true_means, betas, update_frequency=10, verbose=True):
    """Run multiple simulations of all algorithms in parallel"""
    all_algorithms = ['KL-UCB', 'Clus-UCB', 'TLP-Mean-KL', 'TLP-Max-KL'] + OSLB_VARIANTS

    if verbose:
        print(f"\nRunning {n_simulations} simulations in parallel...")
        print(f"Algorithms: {', '.join(all_algorithms)}")

    seeds = np.random.randint(0, 2**31, n_simulations)
    start_time = time.time()

    with ProcessPoolExecutor(max_workers=min(cpu_count(), n_simulations)) as executor:
        futures = {executor.submit(single_simulation_comparison, seed, time_horizon,
                                   true_means, betas, update_frequency, False): seed
                   for seed in seeds}

        all_results = {alg: [] for alg in all_algorithms}
        completed = 0

        for future in as_completed(futures):
            seed = futures[future]
            try:
                simulation_results = future.result()
                for alg in all_results.keys():
                    all_results[alg].append(simulation_results[alg])
                completed += 1
                if verbose and completed % 10 == 0:
                    print(f"✓ {completed}/{n_simulations} simulations completed")
            except Exception as exc:
                print(f"✗ Simulation {seed} failed: {exc}")

    elapsed_time = time.time() - start_time
    if verbose:
        print(f"✓ All {n_simulations} simulations completed in {elapsed_time:.2f} seconds")

    return all_results

def plot_comparison(all_results, n_simulations):
    """Plot comparison with error bars"""
    plt.figure(figsize=(18, 12))

    algorithms  = ['KL-UCB', 'Clus-UCB', 'TLP-Mean-KL', 'TLP-Max-KL'] + OSLB_VARIANTS
    colors      = ['blue', 'red', 'green', 'orange', 'purple', 'brown', 'deeppink', 'gray']
    linestyles  = ['-', '-', '--', '-.', '-', '--', ':', '-.']

    for i, alg in enumerate(algorithms):
        results_array  = np.array(all_results[alg])
        mean_regret    = np.mean(results_array, axis=0)
        std_regret     = np.std(results_array, axis=0)
        stderr_regret  = std_regret / np.sqrt(n_simulations)

        time_steps         = np.arange(len(mean_regret))
        error_bar_interval = max(1, len(mean_regret) // 20)
        error_indices      = time_steps[::error_bar_interval]

        label = f"{alg}" if alg != 'Clus-UCB' else f"{alg} (forced exploration)"
        plt.plot(mean_regret, label=label, linewidth=2,
                 color=colors[i], linestyle=linestyles[i])
        plt.errorbar(error_indices, mean_regret[error_indices],
                     yerr=1.96 * stderr_regret[error_indices],
                     fmt='none', ecolor=colors[i], alpha=0.3,
                     capsize=4, capthick=2)

    plt.xlabel("Time Step", fontsize=18)
    plt.ylabel("Cumulative Expected Regret", fontsize=18)
    plt.title(f"Multi-Armed Bandit Algorithm Comparison ({n_simulations} Simulations)", fontsize=20)
    plt.legend(fontsize=13, loc='best', framealpha=0.9)
    plt.tick_params(axis='both', which='major', labelsize=14)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

def comprehensive_analysis(all_results, n_simulations):
    """Comprehensive pairwise statistical analysis"""
    print("\n" + "="*80)
    print("COMPREHENSIVE STATISTICAL ANALYSIS")
    print("="*80)

    algorithms    = ['KL-UCB', 'Clus-UCB', 'TLP-Mean-KL', 'TLP-Max-KL'] + OSLB_VARIANTS
    comparisons   = []
    final_regrets = {alg: np.array(all_results[alg])[:, -1] for alg in algorithms}

    print("\nMean Final Regrets:")
    print("-" * 80)
    for alg in algorithms:
        mean_val  = np.mean(final_regrets[alg])
        std_val   = np.std(final_regrets[alg], ddof=1)
        ci_margin = 1.96 * std_val / np.sqrt(n_simulations)
        label     = alg if alg != 'Clus-UCB' else f"{alg} (forced)"
        print(f"  {label:25}: {mean_val:8.2f} ± {ci_margin:6.2f} (95% CI)")

    print("\n" + "="*80)
    print("PAIRWISE COMPARISONS")
    print("="*80)

    for i in range(len(algorithms)):
        for j in range(i + 1, len(algorithms)):
            alg1, alg2 = algorithms[i], algorithms[j]

            final1 = final_regrets[alg1]
            final2 = final_regrets[alg2]
            mean1, mean2 = np.mean(final1), np.mean(final2)

            diff      = final1 - final2
            mean_diff = np.mean(diff)
            std_diff  = np.std(diff, ddof=1)
            cohens_d  = mean_diff / std_diff if std_diff > 0 else 0.0
            pct_diff  = (mean_diff / mean1) * 100 if mean1 != 0 else 0.0

            se_diff  = std_diff / np.sqrt(n_simulations)
            ci_lower = mean_diff - 1.96 * se_diff
            ci_upper = mean_diff + 1.96 * se_diff

            t_stat, p_value = ttest_rel(final1, final2)
            prob_2_better   = np.mean(final2 < final1)

            if abs(cohens_d) < 0.2:
                effect_label, effect_symbol = "Negligible", "○"
            elif abs(cohens_d) < 0.5:
                effect_label, effect_symbol = "Small", "◔"
            elif abs(cohens_d) < 0.8:
                effect_label, effect_symbol = "Medium", "◑"
            elif abs(cohens_d) < 1.2:
                effect_label, effect_symbol = "Large", "◕"
            else:
                effect_label, effect_symbol = "Very Large", "●"

            winner = "No clear winner"
            if p_value < 0.05:
                winner = alg2 if mean2 < mean1 else alg1
                if abs(pct_diff) > 5 and abs(cohens_d) > 0.5:
                    verdict = f"✓ {winner} is SIGNIFICANTLY and PRACTICALLY better"
                elif abs(cohens_d) > 0.5:
                    verdict = f"✓ {winner} is significantly better (moderate/large effect)"
                else:
                    verdict = f"⚠ {winner} is significant but small effect"
            else:
                verdict = "✗ No significant difference"

            print(f"\n{alg1} vs {alg2}")
            print("-" * 80)
            print(f"  Mean Regret: {alg1}={mean1:.2f}, {alg2}={mean2:.2f}")
            print(f"  Difference: {mean_diff:+.2f} (95% CI: [{ci_lower:+.2f}, {ci_upper:+.2f}])")
            print(f"  Effect size: Cohen's d = {cohens_d:+.3f} {effect_symbol} [{effect_label}]")
            print(f"  Percentage: {pct_diff:+.2f}%")
            print(f"  Win rate: {alg2} better in {prob_2_better*100:.1f}% of simulations")
            print(f"  Statistical test: t={t_stat:+.3f}, p={p_value:.4f} "
                  f"{'***' if p_value < 0.001 else '**' if p_value < 0.01 else '*' if p_value < 0.05 else 'ns'}")
            print(f"  Conclusion: {verdict}")

            comparisons.append({
                'pair':      f"{alg1} vs {alg2}",
                'mean_diff': mean_diff,
                'cohens_d':  cohens_d,
                'p_value':   p_value,
                'pct_diff':  pct_diff,
                'winner':    winner
            })

    print("\n" + "="*80)
    print("SUMMARY TABLE")
    print("="*80)
    cohens_header = "Cohen's d"
    print(f"{'Comparison':<30} {'Δ Regret':>12} {cohens_header:>12} {'% Diff':>10} {'p-value':>10} {'Winner':<20}")
    print("-" * 80)
    for comp in comparisons:
        print(f"{comp['pair']:<30} {comp['mean_diff']:+12.2f} {comp['cohens_d']:+12.3f} "
              f"{comp['pct_diff']:+9.2f}% {comp['p_value']:10.4f} {comp['winner']:<20}")

    print("\n" + "="*80)
    print("Effect Size Guide: ○ Negligible | ◔ Small | ◑ Medium | ◕ Large | ● Very Large")
    print("Practical Significance: |d| > 0.5 AND |%| > 5% AND p < 0.05")
    print("="*80)

    return comparisons

def check_cond(true_means, betas):
    """Check clustering condition"""
    mx  = max([arm for cluster in true_means for arm in cluster])
    ans = []
    print(f"Optimal mean: {mx}")

    for c in range(len(true_means)):
        s = 0
        m = min(true_means[c])
        for i in true_means[c]:
            term = kl_divergence(i, mx) + sum(kl_divergence_plus(j, mx - betas[c])
                                               for j in true_means[c] if j != i)
            if term > 0:
                s += (mx - i) / term

        if (kl_divergence_plus(m, mx - betas[c]) != 0) and \
           (s > ((mx - m) / kl_divergence_plus(m, mx - betas[c]))):
            ans.append(0)
        else:
            ans.append(1)

    print(f"Condition check for clusters: {ans}")
    return ans

if __name__ == "__main__":
    # =========================================================================
    # CONFIGURATION
    # =========================================================================
    true_means = [
        [0.40,0.41,0.42], [0.60,0.61,0.62]
    ]

    betas = [
        0.02,
        0.02
    ]

    time_horizon      = int(1e6)
    update_frequency  = 50
    n_simulations     = 50

    all_algorithms = ['KL-UCB', 'Clus-UCB', 'TLP-Mean-KL', 'TLP-Max-KL'] + OSLB_VARIANTS

    print("="*80)
    print("ALGORITHM COMPARISON: " + ", ".join(all_algorithms))
    print("="*80)
    print(f"Simulations:       {n_simulations}")
    print(f"Time horizon:      {time_horizon:,}")
    print(f"Update frequency:  {update_frequency}")
    print(f"CPU cores:         {cpu_count()}")
    print(f"True means:        {true_means}")
    print(f"Betas:             {betas}")
    print(f"NOTE: Clus-UCB includes forced exploration (log log t)")
    print(f"NOTE: OSLB variants use Clus index + analytical LP solution")
    print(f"      e1/e01/e001: t_low < (eps/K)*t_up;  sqrt: t_low < sqrt(t_up)")
    print("="*80)

    check_cond(true_means, betas)
    print("="*80)

    # =========================================================================
    # RUN SIMULATIONS
    # =========================================================================
    results = run_parallel_simulations(
        n_simulations=n_simulations,
        time_horizon=time_horizon,
        true_means=true_means,
        betas=betas,
        update_frequency=update_frequency,
        verbose=True
    )

    # =========================================================================
    # VISUALIZATION
    # =========================================================================
    print("\n" + "="*80)
    print("GENERATING VISUALIZATION")
    print("="*80)
    plot_comparison(results, n_simulations)

    # =========================================================================
    # STATISTICAL ANALYSIS
    # =========================================================================
    comparisons = comprehensive_analysis(results, n_simulations)

    # =========================================================================
    # FINAL SUMMARY
    # =========================================================================
    print("\n" + "="*80)
    print("FINAL SUMMARY")
    print("="*80)

    final_means = {alg: np.mean(np.array(results[alg])[:, -1]) for alg in all_algorithms}
    sorted_algs = sorted(final_means.items(), key=lambda x: x[1])

    print(f"\nRanking by Final Regret:")
    for rank, (alg, regret) in enumerate(sorted_algs, 1):
        label = alg if alg != 'Clus-UCB' else f"{alg} (forced exploration)"
        print(f"  {rank}. {label:35}: {regret:.2f}")

    best_alg = sorted_algs[0][0]
    print(f"\nBest Algorithm: {best_alg}")

    print(f"\nSignificant Improvements (p < 0.05, |d| > 0.5):")
    sig_found = False
    for comp in comparisons:
        if comp['p_value'] < 0.05 and abs(comp['cohens_d']) > 0.5:
            sig_found = True
            print(f"  • {comp['pair']}: {abs(comp['pct_diff']):.1f}% improvement "
                  f"(d={abs(comp['cohens_d']):.2f}, p={comp['p_value']:.4f})")
    if not sig_found:
        print(f"  • No large practical differences detected")

    print("\n" + "="*80)
    print("STUDY COMPLETE - Results ready for reporting")
    print("="*80)
