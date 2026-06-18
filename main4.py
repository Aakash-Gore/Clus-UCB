import numpy as np
import matplotlib.pyplot as plt
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import cpu_count
import time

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

def kl_ucb(p_hat, t, n_pulls, c=3, precision=1e-4):
    if n_pulls == 0:
        return 1  # Optimistic initialization
    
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
    """TLP Mean Policy with KL-UCB"""
    n_arms = len(empirical_means)
    if t <= n_arms:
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

def generate_rewards_sequence(seed, time_horizon, all_arms):
    """Pre-generate reward sequences for reproducible comparisons"""
    np.random.seed(seed)
    n_arms = len(all_arms)
    
    reward_matrix = np.zeros((time_horizon, n_arms))
    for arm in range(n_arms):
        reward_matrix[:, arm] = np.random.binomial(1, all_arms[arm], time_horizon)
    
    return reward_matrix

def single_simulation_comparison(seed, time_horizon, true_means, betas):
    """Run both algorithms with freq=1"""
    clusters = [list(range(sum(len(cluster) for cluster in true_means[:i]), 
                          sum(len(cluster) for cluster in true_means[:i+1])))
                for i in range(len(true_means))]
    
    n_arms = sum(len(cluster) for cluster in true_means)
    all_arms = [arm for cluster in true_means for arm in cluster]
    optimal_mean = max(all_arms)
    
    reward_matrix = generate_rewards_sequence(seed, time_horizon, all_arms)
    
    # Store results for each algorithm
    results = {}
    
    # Run Clus-UCB
    results['Clus-UCB'] = run_single_algorithm(
        'clus', reward_matrix, all_arms, optimal_mean, clusters, betas, 
        true_means, time_horizon
    )
    
    # Run TLP-Mean
    results['TLP-Mean'] = run_single_algorithm(
        'tlp', reward_matrix, all_arms, optimal_mean, clusters, betas,
        true_means, time_horizon
    )
    
    return results

def run_single_algorithm(alg_type, reward_matrix, all_arms, optimal_mean, 
                         clusters, betas, true_means, time_horizon):
    """Run a single algorithm with freq=1 (recompute every step)"""
    n_arms = len(all_arms)
    
    n_pulls = np.zeros(n_arms)
    rewards = np.zeros(n_arms)
    empirical_means = np.zeros(n_arms)
    regrets = []
    cluster_pulls = [0] * len(clusters)
    arm_pulls = np.zeros(n_arms)
    
    for t in range(1, time_horizon + 1):
        if t <= n_arms:
            chosen_arm = t - 1
        else:
            # Always recompute (freq=1)
            if alg_type == 'clus':
                clus_indices = compute_clus_index(empirical_means, n_pulls, 
                                                 clusters, betas, t)
                chosen_arm = np.argmax(clus_indices)
            elif alg_type == 'tlp':
                chosen_arm = tlp_mean_policy(empirical_means, n_pulls, clusters, t)
        
        # Track cluster
        for cluster_idx, cluster in enumerate(clusters):
            if chosen_arm in cluster:
                cluster_pulls[cluster_idx] += 1
                break
        
        # Track individual arm
        arm_pulls[chosen_arm] += 1
        
        # Update statistics
        reward = reward_matrix[t-1, chosen_arm]
        rewards[chosen_arm] += reward
        n_pulls[chosen_arm] += 1
        empirical_means[chosen_arm] = rewards[chosen_arm] / n_pulls[chosen_arm]
        
        # Track regret
        instantaneous_regret = optimal_mean - all_arms[chosen_arm]
        if t == 1:
            regrets.append(instantaneous_regret)
        else:
            regrets.append(regrets[-1] + instantaneous_regret)
    
    return {
        'regrets': regrets, 
        'cluster_pulls': cluster_pulls,
        'arm_pulls': arm_pulls
    }

def run_parallel_simulations(n_simulations, time_horizon, true_means, betas):
    """Run multiple simulations in parallel"""
    print(f"\nRunning {n_simulations} simulations in parallel...")
    print(f"Both algorithms use update frequency = 1 (recompute every step)")
    
    seeds = np.random.randint(0, 2**31, n_simulations)
    start_time = time.time()
    
    with ProcessPoolExecutor(max_workers=min(cpu_count(), n_simulations)) as executor:
        futures = {executor.submit(single_simulation_comparison, seed, time_horizon, 
                                   true_means, betas): seed 
                  for seed in seeds}
        
        all_results = {}
        completed = 0
        
        for future in as_completed(futures):
            seed = futures[future]
            try:
                simulation_results = future.result()
                
                # Initialize storage on first result
                if not all_results:
                    for config_name in simulation_results.keys():
                        all_results[config_name] = {
                            'regrets': [], 
                            'cluster_pulls': [],
                            'arm_pulls': []
                        }
                
                # Store results
                for config_name, data in simulation_results.items():
                    all_results[config_name]['regrets'].append(data['regrets'])
                    all_results[config_name]['cluster_pulls'].append(data['cluster_pulls'])
                    all_results[config_name]['arm_pulls'].append(data['arm_pulls'])
                
                completed += 1
                if completed % 5 == 0:
                    print(f"✓ {completed}/{n_simulations} simulations completed")
            except Exception as exc:
                print(f"✗ Simulation {seed} failed: {exc}")
    
    elapsed_time = time.time() - start_time
    print(f"✓ All {n_simulations} simulations completed in {elapsed_time:.2f} seconds")
    
    return all_results

def plot_comparison(all_results, n_simulations):
    """Plot comparison of both algorithms"""
    plt.figure(figsize=(16, 10))
    
    colors = {'Clus-UCB': 'red', 'TLP-Mean': 'green'}
    linestyles = {'Clus-UCB': '-', 'TLP-Mean': '--'}
    
    for alg in ['Clus-UCB', 'TLP-Mean']:
        results_array = np.array(all_results[alg]['regrets'])
        mean_regret = np.mean(results_array, axis=0)
        std_regret = np.std(results_array, axis=0)
        stderr_regret = std_regret / np.sqrt(n_simulations)
        
        time_steps = np.arange(len(mean_regret))
        error_bar_interval = max(1, len(mean_regret) // 20)
        error_indices = time_steps[::error_bar_interval]
        
        plt.plot(mean_regret, label=alg, linewidth=3,
                color=colors[alg], linestyle=linestyles[alg])
        
        plt.errorbar(error_indices, mean_regret[error_indices], 
                    yerr=1.96 * stderr_regret[error_indices],
                    fmt='none', ecolor=colors[alg], alpha=0.3, 
                    capsize=4, capthick=2)
    
    plt.xlabel("Time Step", fontsize=16)
    plt.ylabel("Cumulative Expected Regret", fontsize=16)
    plt.title(f"Clus-UCB vs TLP-Mean (freq=1, {n_simulations} Simulations)", fontsize=18)
    plt.legend(fontsize=14, loc='best', framealpha=0.9)
    plt.tick_params(axis='both', which='major', labelsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

def analyze_results(all_results, n_simulations, true_means):
    """Comprehensive analysis"""
    print("\n" + "="*80)
    print("COMPREHENSIVE ANALYSIS: CLUS-UCB vs TLP-MEAN (freq=1)")
    print("="*80)
    
    algorithms = ['Clus-UCB', 'TLP-Mean']
    
    # Final regret comparison
    print("\n" + "-"*80)
    print("FINAL REGRET COMPARISON")
    print("-"*80)
    print(f"{'Algorithm':<20} {'Mean Regret':>15} {'Std Dev':>12} {'95% CI':>15}")
    print("-"*80)
    
    final_regrets = {}
    for alg in algorithms:
        regrets_array = np.array(all_results[alg]['regrets'])
        final = regrets_array[:, -1]
        final_regrets[alg] = final
        
        mean_val = np.mean(final)
        std_val = np.std(final, ddof=1)
        se_val = std_val / np.sqrt(n_simulations)
        ci_margin = 1.96 * se_val
        
        print(f"{alg:<20} {mean_val:15.2f} {std_val:12.2f} ±{ci_margin:14.2f}")
    
    # Statistical test
    from scipy.stats import ttest_rel
    t_stat, p_value = ttest_rel(final_regrets['Clus-UCB'], final_regrets['TLP-Mean'])
    diff = np.mean(final_regrets['Clus-UCB']) - np.mean(final_regrets['TLP-Mean'])
    
    print(f"\nPaired t-test: t={t_stat:.3f}, p={p_value:.4f}")
    print(f"Mean difference (Clus-UCB - TLP-Mean): {diff:+.2f}")
    if p_value < 0.05:
        winner = 'TLP-Mean' if diff > 0 else 'Clus-UCB'
        print(f"✓ {winner} is significantly better (p < 0.05)")
    else:
        print(f"✗ No significant difference")
    
    # Cluster pull analysis
    print("\n" + "-"*80)
    print("CLUSTER PULL ANALYSIS")
    print("-"*80)
    
    for alg in algorithms:
        cluster_pulls_array = np.array(all_results[alg]['cluster_pulls'])
        
        print(f"\n{alg}:")
        print(f"{'Cluster':<12} {'Mean Pulls':>12} {'Std Dev':>12} {'% of Total':>12}")
        print("-"*50)
        
        total_pulls_per_sim = np.sum(cluster_pulls_array, axis=1)
        mean_total = np.mean(total_pulls_per_sim)
        
        for cluster_idx in range(len(true_means)):
            pulls = cluster_pulls_array[:, cluster_idx]
            mean_pulls = np.mean(pulls)
            std_pulls = np.std(pulls, ddof=1)
            pct = (mean_pulls / mean_total) * 100
            
            cluster_means = true_means[cluster_idx]
            print(f"C{cluster_idx+1} {cluster_means} {mean_pulls:12.1f} {std_pulls:12.1f} {pct:11.2f}%")
    
    # Individual arm pull analysis
    print("\n" + "-"*80)
    print("INDIVIDUAL ARM PULL ANALYSIS")
    print("-"*80)
    
    all_arms = [arm for cluster in true_means for arm in cluster]
    optimal_arm = max(all_arms)
    
    for alg in algorithms:
        arm_pulls_array = np.array(all_results[alg]['arm_pulls'])
        
        print(f"\n{alg}:")
        print(f"{'Arm (mean)':<15} {'Avg Pulls':>12} {'Std Dev':>12} {'% of Total':>12}")
        print("-"*55)
        
        total_pulls = np.sum(arm_pulls_array, axis=1)
        mean_total = np.mean(total_pulls)
        
        for arm_idx, arm_mean in enumerate(all_arms):
            pulls = arm_pulls_array[:, arm_idx]
            mean_pulls = np.mean(pulls)
            std_pulls = np.std(pulls, ddof=1)
            pct = (mean_pulls / mean_total) * 100
            
            marker = " ⭐" if arm_mean == optimal_arm else ""
            print(f"Arm {arm_idx} ({arm_mean:.2f}){marker:<4} {mean_pulls:12.1f} {std_pulls:12.1f} {pct:11.2f}%")
    
    print("\n" + "="*80)

if __name__ == "__main__":
    # Configuration - YOUR EXTREME TEST CASE
    true_means = [
        [0.05, 0.05, 0.05, 0.05, 0.05, 0.7],  # Cluster 1: 5 terrible arms + 1 excellent
        [0.69, 0.68]                      # Cluster 2: 2 good arms
    ]
    
    betas = [0.65, 0.01]  # Large beta for heterogeneous cluster, small for homogeneous
    
    time_horizon = int(1e5)
    n_simulations = 16
    
    print("="*80)
    print("EXTREME TEST: CLUS-UCB vs TLP-MEAN (both with freq=1)")
    print("="*80)
    print(f"Simulations: {n_simulations}")
    print(f"Time horizon: {time_horizon:,}")
    print(f"Update frequency: 1 (recompute every step)")
    print(f"CPU cores: {cpu_count()}")
    print(f"\nCluster 1: {true_means[0]} (β={betas[0]})")
    print(f"  - Mean: {np.mean(true_means[0]):.3f}")
    print(f"  - Best arm: {max(true_means[0]):.2f}")
    print(f"\nCluster 2: {true_means[1]} (β={betas[1]})")
    print(f"  - Mean: {np.mean(true_means[1]):.3f}")
    print(f"  - Best arm: {max(true_means[1]):.2f}")
    print(f"\nOptimal arm overall: {max([arm for cluster in true_means for arm in cluster]):.2f}")
    print("="*80)
    
    # Run simulations
    all_results = run_parallel_simulations(
        n_simulations=n_simulations,
        time_horizon=time_horizon,
        true_means=true_means,
        betas=betas
    )
    
    # Visualization
    print("\n" + "="*80)
    print("GENERATING VISUALIZATION")
    print("="*80)
    plot_comparison(all_results, n_simulations)
    
    # Analysis
    analyze_results(all_results, n_simulations, true_means)
    
    print("\n" + "="*80)
    print("ANALYSIS COMPLETE")
    print("="*80)