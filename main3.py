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
                         sum(pulls[j] * kl_divergence_plus(empirical_means[j], mid - betas[x]) for j in clusters[x] if j != i)
                if kl_sum > log_term:
                    high = mid
                else:
                    low = mid
            clus_indices[i] = (low + high) / 2

    return clus_indices

def tlp_mean_policy(empirical_means, n_pulls, clusters, t, c=3):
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
            kl_ucb_value = kl_ucb(reward, t, pulls, c)
            cluster_kl_ucb_values.append(kl_ucb_value)
    
    selected_cluster_idx = np.argmax(cluster_kl_ucb_values)
    selected_cluster = clusters[selected_cluster_idx]
    
    cluster_kl_ucb_values = []
    for i in selected_cluster:
        if n_pulls[i] == 0:
            cluster_kl_ucb_values.append(float('inf'))
        else:
            kl_ucb_value = kl_ucb(empirical_means[i], t, n_pulls[i], c)
            cluster_kl_ucb_values.append(kl_ucb_value)
    
    selected_arm_idx = np.argmax(cluster_kl_ucb_values)
    return selected_cluster[selected_arm_idx]

def tlp_max_policy(empirical_means, n_pulls, clusters, t, c=3):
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
            kl_ucb_value = kl_ucb(reward, t, pulls, c)
            cluster_kl_ucb_values.append(kl_ucb_value)
    
    selected_cluster_idx = np.argmax(cluster_kl_ucb_values)
    selected_cluster = clusters[selected_cluster_idx]
    
    cluster_kl_ucb_values = []
    for i in selected_cluster:
        if n_pulls[i] == 0:
            cluster_kl_ucb_values.append(float('inf'))
        else:
            kl_ucb_value = kl_ucb(empirical_means[i], t, n_pulls[i], c)
            cluster_kl_ucb_values.append(kl_ucb_value)
    
    selected_arm_idx = np.argmax(cluster_kl_ucb_values)
    return selected_cluster[selected_arm_idx]

def generate_rewards_sequence(seed, time_horizon, all_arms):
    np.random.seed(seed)
    n_arms = len(all_arms)
    
    reward_matrix = np.zeros((time_horizon, n_arms))
    for arm in range(n_arms):
        reward_matrix[:, arm] = np.random.binomial(1, all_arms[arm], time_horizon)
    
    return reward_matrix

def single_simulation_comparison(seed, time_horizon, true_means, betas, update_frequency=10):
    clusters = [list(range(sum(len(cluster) for cluster in true_means[:i]), 
                          sum(len(cluster) for cluster in true_means[:i+1])))
                for i in range(len(true_means))]
    
    n_arms = sum(len(cluster) for cluster in true_means)
    all_arms = [arm for cluster in true_means for arm in cluster]
    optimal_mean = max(all_arms)
    
    reward_matrix = generate_rewards_sequence(seed, time_horizon, all_arms)
    
    algorithms = ['KL-UCB', 'Clus-UCB', 'TLP-Mean-KL', 'TLP-Max-KL']
    results = {}
    
    for alg in algorithms:
        results[alg] = {
            'n_pulls': np.zeros(n_arms),
            'rewards': np.zeros(n_arms),
            'empirical_means': np.zeros(n_arms),
            'regrets': []
        }
    
    cached_decisions = {alg: {'arm': 0} for alg in algorithms}
    
    for t in range(1, time_horizon + 1):
        chosen_arms = {}
        should_update = (t % update_frequency == 0) or (t <= n_arms)
        
        # KL-UCB
        if t <= n_arms:
            chosen_arms['KL-UCB'] = t - 1
        else:
            if should_update:
                kl_ucb_indices = np.array([kl_ucb(results['KL-UCB']['empirical_means'][i], t, 
                                                  results['KL-UCB']['n_pulls'][i]) for i in range(n_arms)])
                cached_decisions['KL-UCB']['arm'] = np.argmax(kl_ucb_indices)
            chosen_arms['KL-UCB'] = cached_decisions['KL-UCB']['arm']
        
        # Clus-UCB
        if t <= n_arms:
            chosen_arms['Clus-UCB'] = t - 1
        else:
            if should_update:
                clus_ucb_indices = compute_clus_index(results['Clus-UCB']['empirical_means'], 
                                                     results['Clus-UCB']['n_pulls'], clusters, betas, t)
                cached_decisions['Clus-UCB']['arm'] = np.argmax(clus_ucb_indices)
            chosen_arms['Clus-UCB'] = cached_decisions['Clus-UCB']['arm']
        
        # TLP-Mean-KL
        if t <= n_arms:
            chosen_arms['TLP-Mean-KL'] = t - 1
        else:
            if should_update:
                cached_decisions['TLP-Mean-KL']['arm'] = tlp_mean_policy(
                    results['TLP-Mean-KL']['empirical_means'],
                    results['TLP-Mean-KL']['n_pulls'], clusters, t)
            chosen_arms['TLP-Mean-KL'] = cached_decisions['TLP-Mean-KL']['arm']
        
        # TLP-Max-KL
        if t <= n_arms:
            chosen_arms['TLP-Max-KL'] = t - 1
        else:
            if should_update:
                cached_decisions['TLP-Max-KL']['arm'] = tlp_max_policy(
                    results['TLP-Max-KL']['empirical_means'],
                    results['TLP-Max-KL']['n_pulls'], clusters, t)
            chosen_arms['TLP-Max-KL'] = cached_decisions['TLP-Max-KL']['arm']
        
        # Update all algorithms
        for alg in algorithms:
            chosen_arm = chosen_arms[alg]
            reward = reward_matrix[t-1, chosen_arm]
            
            results[alg]['rewards'][chosen_arm] += reward
            results[alg]['n_pulls'][chosen_arm] += 1
            results[alg]['empirical_means'][chosen_arm] = (results[alg]['rewards'][chosen_arm] / 
                                                          results[alg]['n_pulls'][chosen_arm])
            
            if t == 1:
                results[alg]['regrets'] = [0]
            else:
                instantaneous_regret = optimal_mean - all_arms[chosen_arm]
                results[alg]['regrets'].append(results[alg]['regrets'][-1] + instantaneous_regret)
    
    return {alg: results[alg]['regrets'] for alg in algorithms}

def run_parallel_simulations(n_simulations, time_horizon, true_means, betas, update_frequency=10):
    seeds = np.random.randint(0, 2**31, n_simulations)
    
    with ProcessPoolExecutor(max_workers=min(cpu_count(), n_simulations)) as executor:
        futures = {executor.submit(single_simulation_comparison, seed, time_horizon, 
                                   true_means, betas, update_frequency): seed 
                  for seed in seeds}
        
        all_results = {alg: [] for alg in ['KL-UCB', 'Clus-UCB', 'TLP-Mean-KL', 'TLP-Max-KL']}
        completed = 0
        
        for future in as_completed(futures):
            try:
                simulation_results = future.result()
                for alg in all_results.keys():
                    all_results[alg].append(simulation_results[alg])
                completed += 1
                if completed % 20 == 0:
                    print(f"  Progress: {completed}/{n_simulations} simulations")
            except Exception as exc:
                print(f"  ✗ Simulation failed: {exc}")
    
    return all_results

def plot_comparison_subplot(ax, all_results, n_simulations, beta_label):
    algorithms = ['KL-UCB', 'Clus-UCB', 'TLP-Mean-KL', 'TLP-Max-KL']
    colors = ['blue', 'red', 'green', 'orange']
    linestyles = ['-', '-', '--', '-.']
    
    for i, alg in enumerate(algorithms):
        results_array = np.array(all_results[alg])
        mean_regret = np.mean(results_array, axis=0)
        std_regret = np.std(results_array, axis=0)
        stderr_regret = std_regret / np.sqrt(n_simulations)
        
        time_steps = np.arange(len(mean_regret))
        error_bar_interval = max(1, len(mean_regret) // 20)
        error_indices = time_steps[::error_bar_interval]
        
        ax.plot(mean_regret, label=f"{alg}", linewidth=2.5,
                color=colors[i], linestyle=linestyles[i])
        
        ax.errorbar(error_indices, mean_regret[error_indices], 
                    yerr=1.96 * stderr_regret[error_indices],
                    fmt='none', ecolor=colors[i], alpha=0.25, 
                    capsize=3, capthick=1.5)
    
    ax.set_xlabel("Time Step", fontsize=14)
    ax.set_ylabel("Cumulative Regret", fontsize=14)
    ax.set_title(f"{beta_label}", fontsize=15, fontweight='bold')
    ax.legend(fontsize=11, loc='best', framealpha=0.9)
    ax.tick_params(axis='both', which='major', labelsize=12)
    ax.grid(True, alpha=0.3)

def plot_all_comparisons(all_results_dict, n_simulations, beta_configs):
    fig, axes = plt.subplots(len(beta_configs), 1, figsize=(16, 6*len(beta_configs)))
    
    if len(beta_configs) == 1:
        axes = [axes]
    
    for idx, (beta_label, results) in enumerate(all_results_dict.items()):
        plot_comparison_subplot(axes[idx], results, n_simulations, beta_label)
    
    plt.tight_layout()
    plt.show()

def comprehensive_analysis(all_results, n_simulations, beta_label):
    print("\n" + "="*80)
    print(f"ANALYSIS FOR {beta_label}")
    print("="*80)
    
    algorithms = ['KL-UCB', 'Clus-UCB', 'TLP-Mean-KL', 'TLP-Max-KL']
    final_regrets = {alg: np.array(all_results[alg])[:, -1] for alg in algorithms}
    
    print("\nMean Final Regrets:")
    print("-" * 80)
    for alg in algorithms:
        mean_val = np.mean(final_regrets[alg])
        std_val = np.std(final_regrets[alg], ddof=1)
        se_val = std_val / np.sqrt(n_simulations)
        ci_margin = 1.96 * se_val
        print(f"  {alg:15}: {mean_val:8.2f} ± {ci_margin:6.2f}")
    
    print("\nKey Pairwise Comparisons:")
    print("-" * 80)
    
    key_pairs = [
        ('KL-UCB', 'Clus-UCB'),
        ('KL-UCB', 'TLP-Mean-KL'),
        ('KL-UCB', 'TLP-Max-KL'),
        ('Clus-UCB', 'TLP-Mean-KL'),
        ('Clus-UCB', 'TLP-Max-KL')
    ]
    
    results_summary = []
    
    for alg1, alg2 in key_pairs:
        final1 = final_regrets[alg1]
        final2 = final_regrets[alg2]
        
        mean1, mean2 = np.mean(final1), np.mean(final2)
        
        diff = final1 - final2
        mean_diff = np.mean(diff)
        std_diff = np.std(diff, ddof=1)
        
        cohens_d = mean_diff / std_diff if std_diff > 0 else 0.0
        pct_diff = (mean_diff / mean1) * 100 if mean1 != 0 else 0.0
        
        t_stat, p_value = ttest_rel(final1, final2)
        
        if abs(cohens_d) < 0.2:
            effect_label = "○"
        elif abs(cohens_d) < 0.5:
            effect_label = "◔"
        elif abs(cohens_d) < 0.8:
            effect_label = "◑"
        elif abs(cohens_d) < 1.2:
            effect_label = "◕"
        else:
            effect_label = "●"
        
        sig = '***' if p_value < 0.001 else '**' if p_value < 0.01 else '*' if p_value < 0.05 else 'ns'
        
        winner = alg2 if mean2 < mean1 else alg1 if p_value < 0.05 else "Tie"
        
        print(f"\n{alg1} vs {alg2}:")
        print(f"  Δ = {mean_diff:+.2f} ({pct_diff:+.1f}%), d = {cohens_d:+.3f} {effect_label}, p = {p_value:.4f} {sig}")
        print(f"  Winner: {winner}")
        
        results_summary.append({
            'pair': f"{alg1} vs {alg2}",
            'winner': winner,
            'mean_diff': mean_diff,
            'pct_diff': pct_diff,
            'cohens_d': cohens_d,
            'p_value': p_value
        })
    
    # Ranking
    final_means = {alg: np.mean(final_regrets[alg]) for alg in algorithms}
    sorted_algs = sorted(final_means.items(), key=lambda x: x[1])
    
    print("\nRanking:")
    print("-" * 80)
    for rank, (alg, regret) in enumerate(sorted_algs, 1):
        print(f"  {rank}. {alg:15}: {regret:.2f}")
    
    return results_summary

def check_cond(true_means, betas):
    mx = max([arm for cluster in true_means for arm in cluster])
    ans = []
    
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
    
    return ans

if __name__ == "__main__":
    # =========================================================================
    # CONFIGURATION
    # =========================================================================
    true_means = [[0.3, 0.7], [0.1, 0.2, 0.8]]
    beta_configs = [
        ([0.4, 0.7], "β = [0.4, 0.7] - Moderate clusters"),
        ([0.0, 0.7], "β = [0.0, 0.7] - Tight first cluster"),
        ([0.4, 0.2], "β = [0.4, 0.2] - Tight second cluster")
    ]
    
    time_horizon = int(1e5)
    update_frequency = 10
    n_simulations = 200
    
    print("="*80)
    print("MULTI-BETA COMPARISON: 4 ALGORITHMS × 3 BETA CONFIGURATIONS")
    print("="*80)
    print(f"Algorithms: KL-UCB, Clus-UCB, TLP-Mean-KL, TLP-Max-KL")
    print(f"Simulations per configuration: {n_simulations}")
    print(f"Time horizon: {time_horizon:,}")
    print(f"Update frequency: {update_frequency}")
    print(f"CPU cores: {cpu_count()}")
    print(f"True means: {true_means}")
    print(f"Optimal arm mean: {max([arm for cluster in true_means for arm in cluster])}")
    print("="*80)
    
    # =========================================================================
    # RUN SIMULATIONS FOR EACH BETA CONFIGURATION
    # =========================================================================
    all_results_dict = {}
    all_summaries = {}
    
    for betas, beta_label in beta_configs:
        print(f"\n{'='*80}")
        print(f"RUNNING: {beta_label}")
        print(f"{'='*80}")
        
        # Check clustering condition
        print(f"\nClustering condition check:")
        cond_result = check_cond(true_means, betas)
        print(f"  Condition satisfied: {cond_result}")
        
        # Run simulations
        print(f"\nRunning {n_simulations} simulations...")
        start_time = time.time()
        
        results = run_parallel_simulations(
            n_simulations=n_simulations,
            time_horizon=time_horizon,
            true_means=true_means,
            betas=betas,
            update_frequency=update_frequency
        )
        
        elapsed = time.time() - start_time
        print(f"✓ Completed in {elapsed:.2f} seconds")
        
        all_results_dict[beta_label] = results
        
        # Analyze results
        summary = comprehensive_analysis(results, n_simulations, beta_label)
        all_summaries[beta_label] = summary
    
    # =========================================================================
    # VISUALIZATION
    # =========================================================================
    print(f"\n{'='*80}")
    print("GENERATING COMBINED VISUALIZATION")
    print(f"{'='*80}")
    
    plot_all_comparisons(all_results_dict, n_simulations, beta_configs)
    
    # =========================================================================
    # CROSS-BETA SUMMARY
    # =========================================================================
    print(f"\n{'='*80}")
    print("CROSS-BETA SUMMARY")
    print(f"{'='*80}")
    
    for beta_label in all_results_dict.keys():
        print(f"\n{beta_label}:")
        results = all_results_dict[beta_label]
        algorithms = ['KL-UCB', 'Clus-UCB', 'TLP-Mean-KL', 'TLP-Max-KL']
        final_means = {alg: np.mean(np.array(results[alg])[:, -1]) for alg in algorithms}
        best = min(final_means, key=final_means.get)
        print(f"  🏆 Best: {best} (regret: {final_means[best]:.2f})")
        
        # Show significant improvements over KL-UCB
        kl_regret = final_means['KL-UCB']
        for alg in ['Clus-UCB', 'TLP-Mean-KL', 'TLP-Max-KL']:
            improvement = ((kl_regret - final_means[alg]) / kl_regret) * 100
            if improvement > 0:
                print(f"  • {alg}: {improvement:+.1f}% vs KL-UCB")
    
    print(f"\n{'='*80}")
    print("STUDY COMPLETE")
    print(f"{'='*80}")