import numpy as np
import matplotlib.pyplot as plt
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import cpu_count
import time
import warnings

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

def thompson_sampling_select_arm(successes, failures):
    """
    Thompson Sampling arm selection for Bernoulli bandits
    
    Args:
        successes: Array of success counts for each arm
        failures: Array of failure counts for each arm
    
    Returns:
        selected_arm: Index of selected arm
    """
    n_arms = len(successes)
    theta_samples = np.zeros(n_arms)
    
    # Sample from Beta posterior for each arm
    for i in range(n_arms):
        # Beta(alpha, beta) where alpha = successes + 1, beta = failures + 1 (uniform prior)
        alpha = successes[i] + 1
        beta = failures[i] + 1
        theta_samples[i] = np.random.beta(alpha, beta)
    
    # Select arm with highest sampled theta
    return np.argmax(theta_samples)

def is_valid_cluster_configuration(theta_samples, cluster_arms, beta_constraint):
    """
    Check if sampled means satisfy the clustering constraint for a cluster.
    
    Args:
        theta_samples: Dictionary of sampled means for arms
        cluster_arms: List of arm indices in the cluster
        beta_constraint: Maximum allowed difference between arms in cluster
    
    Returns:
        bool: True if constraint is satisfied
    """
    if len(cluster_arms) <= 1:
        return True
    
    cluster_means = [theta_samples[arm] for arm in cluster_arms]
    max_diff = max(cluster_means) - min(cluster_means)
    return max_diff <= beta_constraint

def constrained_thompson_sampling_select_arm(successes, failures, clusters, betas, max_iterations=50):
    """
    Constrained Thompson Sampling using truncated sampling (primary method)
    with optional rejection sampling for loose constraints.
    
    Args:
        successes: Array of success counts for each arm
        failures: Array of failure counts for each arm
        clusters: List of lists, each containing arm indices for a cluster
        betas: Beta constraint values for each cluster
        max_iterations: Maximum rejection sampling iterations (only for loose constraints)
    
    Returns:
        selected_arm: Index of selected arm
    """
    n_arms = len(successes)
    
    # Determine if we should use rejection sampling (only for very loose constraints)
    use_rejection = all(beta >= 0.3 for beta in betas)  # Only if all constraints are very loose
    
    if use_rejection:
        # Try rejection sampling for loose constraints
        for iteration in range(max_iterations):
            theta_samples = {}
            for i in range(n_arms):
                alpha = successes[i] + 1
                beta_param = failures[i] + 1
                theta_samples[i] = np.random.beta(alpha, beta_param)
            
            # Check constraints for all clusters
            all_constraints_satisfied = True
            for cluster_idx, cluster_arms in enumerate(clusters):
                if not is_valid_cluster_configuration(theta_samples, cluster_arms, betas[cluster_idx]):
                    all_constraints_satisfied = False
                    break
            
            if all_constraints_satisfied:
                return max(theta_samples.keys(), key=lambda arm: theta_samples[arm])
    
    # Use truncated sampling (primary method for tight constraints)
    return constrained_thompson_sampling_truncated(successes, failures, clusters, betas)

def constrained_thompson_sampling_truncated(successes, failures, clusters, betas):
    """
    Primary method: Constrained Thompson Sampling using truncated sampling.
    More efficient and reliable than rejection sampling, especially for tight constraints.
    """
    n_arms = len(successes)
    theta_samples = {}
    
    # Process each cluster separately using truncated sampling
    for cluster_idx, cluster_arms in enumerate(clusters):
        beta_constraint = betas[cluster_idx]
        
        if len(cluster_arms) == 1:
            # Single arm cluster - no constraint needed
            arm = cluster_arms[0]
            alpha = successes[arm] + 1
            beta_param = failures[arm] + 1
            theta_samples[arm] = np.random.beta(alpha, beta_param)
            
        else:
            # Multi-arm cluster - use systematic truncated sampling
            # Strategy: sample one "anchor" arm, then constrain others around it
            
            # Choose anchor arm (the one with most data or highest posterior mean)
            best_anchor = cluster_arms[0]
            best_score = -1
            
            for arm in cluster_arms:
                total_pulls = successes[arm] + failures[arm]
                posterior_mean = (successes[arm] + 1) / (total_pulls + 2)  # Beta mean
                # Score combines data amount and posterior mean
                score = total_pulls + 10 * posterior_mean
                if score > best_score:
                    best_score = score
                    best_anchor = arm
            
            # Sample anchor arm normally
            alpha_anchor = successes[best_anchor] + 1
            beta_anchor = failures[best_anchor] + 1
            anchor_sample = np.random.beta(alpha_anchor, beta_anchor)
            theta_samples[best_anchor] = anchor_sample
            
            # Constrain other arms in the cluster relative to anchor
            for arm in cluster_arms:
                if arm == best_anchor:
                    continue
                    
                alpha_arm = successes[arm] + 1
                beta_arm = failures[arm] + 1
                
                # Define truncation bounds around anchor
                lower_bound = max(0.0, anchor_sample - beta_constraint)
                upper_bound = min(1.0, anchor_sample + beta_constraint)
                
                # Sample from truncated Beta distribution
                if lower_bound >= upper_bound:
                    theta_samples[arm] = anchor_sample
                else:
                    # Use inverse CDF method for truncated Beta sampling
                    try:
                        # Try to use scipy if available
                        from scipy.stats import beta as scipy_beta
                        cdf_lower = scipy_beta.cdf(lower_bound, alpha_arm, beta_arm)
                        cdf_upper = scipy_beta.cdf(upper_bound, alpha_arm, beta_arm)
                        
                        if abs(cdf_upper - cdf_lower) < 1e-12:
                            # Numerical precision issue - use anchor value
                            theta_samples[arm] = anchor_sample
                        else:
                            u = np.random.uniform(cdf_lower, cdf_upper)
                            truncated_sample = scipy_beta.ppf(u, alpha_arm, beta_arm)
                            # Ensure the sample is within bounds (numerical safety)
                            theta_samples[arm] = np.clip(truncated_sample, lower_bound, upper_bound)
                            
                    except (ImportError, AttributeError):
                        # Fallback: simple uniform sampling within constraint window
                        # Weight toward the Beta posterior mean
                        beta_mean = alpha_arm / (alpha_arm + beta_arm)
                        constrained_mean = np.clip(beta_mean, lower_bound, upper_bound)
                        
                        # Add some randomness around the constrained mean
                        noise_scale = min(0.01, (upper_bound - lower_bound) / 4)
                        noisy_sample = constrained_mean + np.random.normal(0, noise_scale)
                        theta_samples[arm] = np.clip(noisy_sample, lower_bound, upper_bound)
                    
                    except:
                        # Ultimate fallback
                        theta_samples[arm] = np.random.uniform(lower_bound, upper_bound)
    
    # Select arm with highest sampled mean
    return max(theta_samples.keys(), key=lambda arm: theta_samples[arm])

def constrained_thompson_sampling_truncated_fallback(successes, failures, clusters, betas):
    """
    Fallback method using truncated sampling when rejection sampling fails.
    """
    n_arms = len(successes)
    theta_samples = {}
    
    # Process each cluster separately
    for cluster_idx, cluster_arms in enumerate(clusters):
        beta_constraint = betas[cluster_idx]
        
        if len(cluster_arms) == 1:
            # Single arm cluster - no constraint needed
            arm = cluster_arms[0]
            alpha = successes[arm] + 1
            beta_param = failures[arm] + 1
            theta_samples[arm] = np.random.beta(alpha, beta_param)
        else:
            # Multi-arm cluster - use truncated sampling
            # Sample first arm normally
            first_arm = cluster_arms[0]
            alpha_first = successes[first_arm] + 1
            beta_first = failures[first_arm] + 1
            first_mean = np.random.beta(alpha_first, beta_first)
            theta_samples[first_arm] = first_mean
            
            # Constrain other arms in the cluster
            for arm in cluster_arms[1:]:
                alpha_arm = successes[arm] + 1
                beta_arm = failures[arm] + 1
                
                # Define truncation bounds
                lower_bound = max(0.0, first_mean - beta_constraint)
                upper_bound = min(1.0, first_mean + beta_constraint)
                
                if lower_bound >= upper_bound:
                    theta_samples[arm] = first_mean
                else:
                    # Sample from truncated Beta distribution using inverse CDF
                    from scipy.stats import beta as scipy_beta
                    try:
                        cdf_lower = scipy_beta.cdf(lower_bound, alpha_arm, beta_arm)
                        cdf_upper = scipy_beta.cdf(upper_bound, alpha_arm, beta_arm)
                        
                        if cdf_upper - cdf_lower < 1e-10:
                            theta_samples[arm] = first_mean
                        else:
                            u = np.random.uniform(cdf_lower, cdf_upper)
                            theta_samples[arm] = scipy_beta.ppf(u, alpha_arm, beta_arm)
                    except:
                        # If scipy is not available, use simple uniform sampling in constraint window
                        theta_samples[arm] = np.random.uniform(lower_bound, upper_bound)
    
    # Select arm with highest sampled mean
    return max(theta_samples.keys(), key=lambda arm: theta_samples[arm])

def tlp_mean_cluster_estimate(cluster_arms, empirical_means, pulls, beta):
    """
    Compute MEAN strategy cluster estimate
    """
    total_successes = sum(empirical_means[arm] * pulls[arm] for arm in cluster_arms)
    total_pulls = sum(pulls[arm] for arm in cluster_arms)
    
    if total_pulls == 0:
        return 0.5  # Prior mean
    
    cluster_mean = total_successes / total_pulls
    cluster_variance = cluster_mean * (1 - cluster_mean) / max(total_pulls, 1)
    
    return cluster_mean, cluster_variance

def tlp_max_cluster_estimate(cluster_arms, empirical_means, pulls, beta):
    """
    Compute MAX strategy cluster estimate
    """
    if not cluster_arms:
        return 0.5, 0.25
    
    best_mean = 0
    best_variance = 0.25
    
    for arm in cluster_arms:
        if pulls[arm] > 0:
            arm_mean = empirical_means[arm]
            # Simple variance estimate for Bernoulli
            arm_variance = arm_mean * (1 - arm_mean) / max(pulls[arm], 1)
            
            if arm_mean > best_mean:
                best_mean = arm_mean
                best_variance = arm_variance
    
    return best_mean, best_variance

def tlp_thompson_cluster_sample(cluster_mean, cluster_variance, total_pulls):
    """
    Sample from cluster posterior using Thompson Sampling approach
    For cluster-level Thompson sampling, we model the cluster as having
    a Beta posterior based on the aggregated statistics
    """
    if total_pulls == 0:
        # Prior: Beta(1, 1) which is uniform
        return np.random.beta(1, 1)
    
    # Convert mean and variance back to Beta parameters
    # For Beta(alpha, beta): mean = alpha/(alpha+beta), var = alpha*beta/((alpha+beta)^2*(alpha+beta+1))
    # We use method of moments to estimate alpha and beta
    
    if cluster_variance <= 0 or cluster_mean <= 0 or cluster_mean >= 1:
        # Fallback for edge cases
        alpha = max(1, cluster_mean * total_pulls + 1)
        beta = max(1, (1 - cluster_mean) * total_pulls + 1)
    else:
        # Method of moments estimation
        common_factor = cluster_mean * (1 - cluster_mean) / cluster_variance - 1
        alpha = cluster_mean * common_factor + 1  # Add prior
        beta = (1 - cluster_mean) * common_factor + 1  # Add prior
        alpha = max(1, alpha)
        beta = max(1, beta)
    
    return np.random.beta(alpha, beta)

def tlp_select_arm(strategy, successes, failures, clusters, betas):
    """
    Two-Level Policy arm selection using Thompson Sampling as base policy
    
    Args:
        strategy: 'MEAN' or 'MAX'
        successes: Array of success counts for each arm
        failures: Array of failure counts for each arm
        clusters: List of lists, each containing arm indices for a cluster
        betas: Beta values for each cluster (not used in TS, kept for compatibility)
    
    Returns:
        selected_arm: Index of selected arm
    """
    n_clusters = len(clusters)
    
    # Step 1: Cluster selection using Thompson Sampling
    cluster_samples = []
    
    for c_idx, cluster_arms in enumerate(clusters):
        # Calculate empirical means and pulls for cluster estimation
        empirical_means = {}
        pulls = {}
        for arm in cluster_arms:
            total_arm_pulls = successes[arm] + failures[arm]
            empirical_means[arm] = successes[arm] / max(total_arm_pulls, 1)
            pulls[arm] = total_arm_pulls
        
        if strategy == 'MEAN':
            cluster_mean, cluster_var = tlp_mean_cluster_estimate(
                cluster_arms, empirical_means, pulls, betas[c_idx]
            )
            total_cluster_pulls = sum(pulls[arm] for arm in cluster_arms)
            cluster_sample = tlp_thompson_cluster_sample(cluster_mean, cluster_var, total_cluster_pulls)
            
        elif strategy == 'MAX':
            # For MAX strategy, sample from the best arm in the cluster
            best_sample = 0
            for arm in cluster_arms:
                alpha = successes[arm] + 1
                beta_param = failures[arm] + 1
                arm_sample = np.random.beta(alpha, beta_param)
                best_sample = max(best_sample, arm_sample)
            cluster_sample = best_sample
        
        cluster_samples.append(cluster_sample)
    
    # Select cluster with highest sampled value
    selected_cluster_idx = np.argmax(cluster_samples)
    selected_cluster = clusters[selected_cluster_idx]
    
    # Step 2: Arm selection within cluster using Thompson Sampling
    if len(selected_cluster) == 1:
        return selected_cluster[0]
    
    # Sample from Beta posterior for each arm in selected cluster
    arm_samples = []
    for arm in selected_cluster:
        alpha = successes[arm] + 1
        beta_param = failures[arm] + 1
        arm_sample = np.random.beta(alpha, beta_param)
        arm_samples.append(arm_sample)
    
    # Select arm with highest sampled value
    best_arm_idx = np.argmax(arm_samples)
    return selected_cluster[best_arm_idx]

def generate_rewards_sequence(seed, time_horizon, all_arms):
    """Pre-generate reward sequences for reproducible comparisons"""
    np.random.seed(seed)
    n_arms = len(all_arms)
    
    # Generate rewards for each arm at each time step
    reward_matrix = np.zeros((time_horizon, n_arms))
    for arm in range(n_arms):
        reward_matrix[:, arm] = np.random.binomial(1, all_arms[arm], time_horizon)
    
    return reward_matrix

def single_simulation_all_algorithms(seed, time_horizon, true_means, betas, update_frequency=10):
    """Run all algorithms with the same seed and reward sequence"""
    clusters = [list(range(sum(len(cluster) for cluster in true_means[:i]), 
                          sum(len(cluster) for cluster in true_means[:i+1])))
                for i in range(len(true_means))]
    print(clusters)
    
    n_arms = sum(len(cluster) for cluster in true_means)
    all_arms = [arm for cluster in true_means for arm in cluster]
    optimal_mean = max(all_arms)
    
    # Generate the same reward sequence for all algorithms
    reward_matrix = generate_rewards_sequence(seed, time_horizon, all_arms)
    
    # Define burn-in period (first 10% of horizon)
    burn_in_period = int(0.0 * time_horizon)
    
    # Progress tracking
    progress_points = [int(time_horizon * p) for p in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]]
    
    # Initialize variables for all algorithms (now including Constrained Thompson)
    algorithms = ['KL-UCB', 'Clus-UCB', 'TLP-MEAN', 'TLP-MAX', 'Thompson', 'Constrained-TS']
    results = {}
    
    for alg in algorithms:
        results[alg] = {
            'n_pulls': np.zeros(n_arms),
            'rewards': np.zeros(n_arms),
            'empirical_means': np.zeros(n_arms),
            'regrets': []  # Will start recording after burn-in
        }
    
    # Thompson Sampling specific tracking (for regular, constrained, and TLP variants)
    for ts_alg in ['Thompson', 'Constrained-TS', 'TLP-MEAN', 'TLP-MAX']:
        results[ts_alg]['successes'] = np.zeros(n_arms)
        results[ts_alg]['failures'] = np.zeros(n_arms)
    
    # Cache for indices/decisions to reduce computation
    cached_decisions = {
        'KL-UCB': {'indices': np.ones(n_arms), 'last_update': 0},
        'Clus-UCB': {'indices': np.ones(n_arms), 'last_update': 0},
        'TLP-MEAN': {'selected_arm': 0, 'last_update': 0},
        'TLP-MAX': {'selected_arm': 0, 'last_update': 0},
        'Thompson': {'selected_arm': 0, 'last_update': 0},
        'Constrained-TS': {'selected_arm': 0, 'last_update': 0}
    }
    
    print(f"    Starting simulation with seed {seed} (burn-in: {burn_in_period} steps, update_freq: {update_frequency})")
    
    # Set random seed for Thompson Sampling reproducibility within each simulation
    np.random.seed(seed + 12345)  # Different seed offset for Thompson sampling 
    
    for t in range(1, time_horizon + 1):
        chosen_arms = {}
        
        # Determine if we should update cached indices/decisions
        should_update = (t % update_frequency == 0) or (t <= n_arms) or (t <= burn_in_period and t % 5 == 0)
        
        # KL-UCB arm selection
        if t <= n_arms:
            chosen_arms['KL-UCB'] = t - 1
        else:
            if should_update:
                kl_ucb_indices = np.zeros(n_arms)
                for i in range(n_arms):
                    kl_ucb_indices[i] = kl_ucb(results['KL-UCB']['empirical_means'][i], t, 
                                             results['KL-UCB']['n_pulls'][i])
                cached_decisions['KL-UCB']['indices'] = kl_ucb_indices
                cached_decisions['KL-UCB']['last_update'] = t
            
            # Use cached indices
            max_kl_value = max(cached_decisions['KL-UCB']['indices'])
            chosen_arms['KL-UCB'] = next(i for i in range(n_arms) 
                                       if cached_decisions['KL-UCB']['indices'][i] == max_kl_value)
        
        # Clus-UCB arm selection
        if t <= n_arms:
            chosen_arms['Clus-UCB'] = t - 1
        else:
            if should_update:
                clus_ucb_indices = compute_clus_index(results['Clus-UCB']['empirical_means'], 
                                                    results['Clus-UCB']['n_pulls'], clusters, betas, t)
                cached_decisions['Clus-UCB']['indices'] = clus_ucb_indices
                cached_decisions['Clus-UCB']['last_update'] = t
            
            # Use cached indices
            max_clus_value = max(cached_decisions['Clus-UCB']['indices'])
            chosen_arms['Clus-UCB'] = next(i for i in range(n_arms) 
                                         if cached_decisions['Clus-UCB']['indices'][i] == max_clus_value)
        
        # TLP-MEAN arm selection (now using Thompson Sampling)
        if t <= n_arms:
            chosen_arms['TLP-MEAN'] = t - 1
        else:
            if should_update:
                selected_arm = tlp_select_arm('MEAN', 
                                           results['TLP-MEAN']['successes'],
                                           results['TLP-MEAN']['failures'], 
                                           clusters, betas)
                cached_decisions['TLP-MEAN']['selected_arm'] = selected_arm
                cached_decisions['TLP-MEAN']['last_update'] = t
            
            chosen_arms['TLP-MEAN'] = cached_decisions['TLP-MEAN']['selected_arm']
        
        # TLP-MAX arm selection (now using Thompson Sampling)
        if t <= n_arms:
            chosen_arms['TLP-MAX'] = t - 1
        else:
            if should_update:
                selected_arm = tlp_select_arm('MAX', 
                                           results['TLP-MAX']['successes'],
                                           results['TLP-MAX']['failures'], 
                                           clusters, betas)
                cached_decisions['TLP-MAX']['selected_arm'] = selected_arm
                cached_decisions['TLP-MAX']['last_update'] = t
            
            chosen_arms['TLP-MAX'] = cached_decisions['TLP-MAX']['selected_arm']
        
        # Thompson Sampling arm selection (regular, now cached!)
        if t <= n_arms:
            chosen_arms['Thompson'] = t - 1
        else:
            if should_update:
                # Generate fresh random samples only when updating cache
                selected_arm = thompson_sampling_select_arm(results['Thompson']['successes'], 
                                                          results['Thompson']['failures'])
                cached_decisions['Thompson']['selected_arm'] = selected_arm
                cached_decisions['Thompson']['last_update'] = t
            
            # Use cached selection
            chosen_arms['Thompson'] = cached_decisions['Thompson']['selected_arm']
        
        # Constrained Thompson Sampling arm selection (NEW!)
        if t <= n_arms:
            chosen_arms['Constrained-TS'] = t - 1
        else:
            if should_update:
                # Use constrained Thompson sampling with rejection sampling
                selected_arm = constrained_thompson_sampling_select_arm(
                    results['Constrained-TS']['successes'], 
                    results['Constrained-TS']['failures'],
                    clusters, betas, max_iterations=500
                )
                cached_decisions['Constrained-TS']['selected_arm'] = selected_arm
                cached_decisions['Constrained-TS']['last_update'] = t
            
            # Use cached selection
            chosen_arms['Constrained-TS'] = cached_decisions['Constrained-TS']['selected_arm']
        
        # Update all algorithms with their respective rewards
        for alg in algorithms:
            chosen_arm = chosen_arms[alg]
            reward = reward_matrix[t-1, chosen_arm]
            
            # Update statistics
            results[alg]['rewards'][chosen_arm] += reward
            results[alg]['n_pulls'][chosen_arm] += 1
            results[alg]['empirical_means'][chosen_arm] = (results[alg]['rewards'][chosen_arm] / 
                                                         results[alg]['n_pulls'][chosen_arm])
            
            # Only start accumulating regrets after burn-in period
            if t == burn_in_period + 1:
                # Initialize regret tracking at the start of evaluation period
                results[alg]['regrets'] = [0]
            elif t > burn_in_period:
                # Accumulate regrets only after burn-in
                instantaneous_regret = optimal_mean - all_arms[chosen_arm]
                results[alg]['regrets'].append(results[alg]['regrets'][-1] + instantaneous_regret)
            
            # Update Thompson Sampling specific statistics (all Thompson-based algorithms)
            if alg in ['Thompson', 'Constrained-TS', 'TLP-MEAN', 'TLP-MAX']:
                results[alg]['successes'][chosen_arm] += reward
                results[alg]['failures'][chosen_arm] += (1 - reward)
        
        # Progress tracking
        if t in progress_points:
            progress_pct = (t / time_horizon) * 100
            if t > burn_in_period:
                regret_str = ", ".join([f"{alg}: {results[alg]['regrets'][-1]:.1f}" for alg in algorithms])
                update_info = f"(last update: KL:{cached_decisions['KL-UCB']['last_update']}, CTS:{cached_decisions['Constrained-TS']['last_update']})"
                print(f"    [Seed {seed}] {progress_pct:3.0f}% complete - Step {t:,} - Regrets: {regret_str} {update_info}")
            else:
                print(f"    [Seed {seed}] {progress_pct:3.0f}% complete - Step {t:,} - Burn-in period")
    
    return {alg: results[alg]['regrets'] for alg in algorithms}

def run_parallel_simulations_all(n_simulations, time_horizon, true_means, betas, update_frequency=10):
    """
    Run multiple simulations of all algorithms in parallel with same seeds
    """
    print(f"Running {n_simulations} simulations of all 6 algorithms in parallel...")
    print(f"TLP algorithms now use Thompson Sampling as base policy (instead of KL-UCB)")
    print(f"Update frequency: every {update_frequency} steps (ALL algorithms now cached)")
    print(f"Burn-in period: First 10% of horizon (regrets not accumulated during burn-in)")
    
    # Generate seeds for reproducibility
    seeds = np.random.randint(0, 2**31, n_simulations)
    print(f"Using seeds: {seeds}")
    
    start_time = time.time()
    
    # Run simulations in parallel
    with ProcessPoolExecutor(max_workers=min(cpu_count(), n_simulations)) as executor:
        futures = {executor.submit(single_simulation_all_algorithms, seed, time_horizon, true_means, betas, update_frequency): seed 
                  for seed in seeds}
        
        all_results = {
            'KL-UCB': [],
            'Clus-UCB': [],
            'TLP-MEAN': [],
            'TLP-MAX': [],
            'Thompson': [],
            'Constrained-TS': []  # NEW!
        }
        completed = 0
        
        for future in as_completed(futures):
            seed = futures[future]
            try:
                simulation_results = future.result()
                for alg in all_results.keys():
                    all_results[alg].append(simulation_results[alg])
                completed += 1
                print(f"✓ Simulation {completed}/{n_simulations} completed (seed {seed})")
            except Exception as exc:
                print(f"✗ Simulation with seed {seed} failed: {exc}")
    
    elapsed_time = time.time() - start_time
    print(f"Completed {len(all_results['KL-UCB'])} simulations in {elapsed_time:.2f} seconds")
    
    return all_results

def theoretical_kl_ucb_regret(time_horizon, optimal_mean, suboptimal_means):
    regret = np.zeros(time_horizon)
    for t in range(1, time_horizon + 1):
        regret[t-1] = sum((optimal_mean - mu) * np.log(t) / kl_divergence(mu, optimal_mean) 
                         for mu in suboptimal_means if mu != optimal_mean)
    return regret

def plot_all_algorithms_comparison(all_results, theory_kl, n_simulations):
    """Plot comparison of all algorithms"""
    plt.figure(figsize=(16, 10))
    
    algorithms = ['KL-UCB', 'Clus-UCB', 'TLP-MEAN', 'TLP-MAX', 'Thompson', 'Constrained-TS']
    colors = ['blue', 'red', 'green', 'orange', 'purple', 'brown']
    
    # Convert to numpy arrays and calculate statistics
    for i, alg in enumerate(algorithms):
        results_array = np.array(all_results[alg])
        mean_regret = np.mean(results_array, axis=0)
        std_regret = np.std(results_array, axis=0)
        
        # Plot main curve
        plt.plot(mean_regret, label=f"{alg} Average Regret", linewidth=2, color=colors[i])

        # Add confidence intervals (95% CI)
        # time_steps = np.arange(len(mean_regret))
        # plt.fill_between(time_steps, 
        #                  mean_regret - 1.96 * std_regret / np.sqrt(n_simulations), 
        #                  mean_regret + 1.96 * std_regret / np.sqrt(n_simulations), 
        #                  alpha=0.15, color=colors[i])
    
    # Plot theoretical KL-UCB
    #plt.plot(theory_kl, label="Theoretical KL-UCB Regret", linestyle='dotted', linewidth=2, color='black')
    
    plt.xlabel("Time Step (Post Burn-in)", fontsize=12)
    plt.ylabel("Cumulative Expected Regret", fontsize=12)
    plt.title(f"Algorithm Comparison: TLP now uses Thompson Sampling base policy ({n_simulations} Simulations)\n[Regret tracking starts after 10% burn-in period]", fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
    
    return {alg: (np.mean(np.array(all_results[alg]), axis=0), 
                  np.std(np.array(all_results[alg]), axis=0)) for alg in algorithms}

def print_final_comparison(all_results, n_simulations):
    """Print final comparison statistics"""
    algorithms = ['KL-UCB', 'Clus-UCB', 'TLP-MEAN', 'TLP-MAX', 'Thompson', 'Constrained-TS']
    
    print(f"\nFinal Results (Average of {n_simulations} simulations):")
    print("="*70)
    
    final_regrets = {}
    for alg in algorithms:
        alg_results = np.array(all_results[alg])
        mean_final = np.mean(alg_results[:, -1])
        std_final = np.std(alg_results[:, -1])
        ci = 1.96 * std_final / np.sqrt(n_simulations)
        
        final_regrets[alg] = mean_final
        print(f"{alg:15}: {mean_final:8.2f} ± {ci:6.2f}")
    
    print("\nRelative Performance (% improvement over KL-UCB):")
    print("="*70)
    kl_regret = final_regrets['KL-UCB']
    
    for alg in algorithms[1:]:  # Skip KL-UCB
        improvement = ((kl_regret - final_regrets[alg]) / kl_regret) * 100
        print(f"{alg:15}: {improvement:+7.1f}%")
    
    # Find best algorithm
    best_alg = min(final_regrets, key=final_regrets.get)
    print(f"\nBest Algorithm: {best_alg} (Final Regret: {final_regrets[best_alg]:.2f})")

# Example usage

def check_cond(true_means,betas):
    mx = 0
    for c in true_means:
        for i in c:
            mx = max(mx,i)
    ans = [] 
    print(mx)
    for c in range(len(true_means)):
        s = 0
        m = min(true_means[c])
        for i in true_means[c]:
            term = kl_divergence(i,mx)+sum(kl_divergence_plus(j, mx - betas[c]) for j in true_means[c] if j != i)
            s = s + (mx-i)/term
        if (kl_divergence_plus(m,mx-betas[c])!=0) and (s > (mx-m)/kl_divergence_plus(m,mx-betas[c])):
            ans.append(0)
        else:
            ans.append(1)
        
    
    print(ans)

if __name__ == "__main__":  

    
    # Configuration
    true_means = [[0.40,0.41,0.42], [0.2,0.8,0.85], [0.2,0.25,0.3], [0.05,0.06,0.04], [0.1,0.2,0.9]]  # User-defined clusters
    betas = [0.02,0.65,0.1,0.02,0.8]
    time_horizon = int(1e5)  # Reduced for faster testing    
    n_simulations = 10  # Reduced for faster testing, increase as needed
    update_frequency = 50  # Update cached decisions every 50 steps
    
    check_cond(true_means,betas)

    # temp = single_simulation_all_algorithms(100, time_horizon, true_means, betas, update_frequency)
    # print("Final regrets:", {alg: regrets[-1] for alg, regrets in temp.items()})
    
    # Uncomment below to run full comparison
    print(f"Starting comprehensive bandit algorithm comparison...")
    print(f"Time horizon: {time_horizon:,}")
    print(f"Number of simulations: {n_simulations}")
    print(f"ALL algorithms now use caching (update frequency: {update_frequency})")
    print(f"Available CPU cores: {cpu_count()}")
    print(f"True means: {true_means}")
    print(f"Betas: {betas}")
    print("="*60)
    
    # Run all simulations
    all_results = run_parallel_simulations_all(n_simulations, time_horizon, true_means, betas, update_frequency)
    
    print("="*60)
    
    if all(len(results) > 0 for results in all_results.values()):
        # Calculate theoretical regret
        all_arms = [arm for cluster in true_means for arm in cluster]
        optimal_mean = max(all_arms)
        suboptimal_means = [arm for arm in all_arms if arm != optimal_mean]
        
        theory_kl = theoretical_kl_ucb_regret(time_horizon, optimal_mean, suboptimal_means)
        
        # Plot results
        algorithm_stats = plot_all_algorithms_comparison(all_results, theory_kl, n_simulations)
        
        # Print comprehensive comparison
        print_final_comparison(all_results, n_simulations)
        
        # Additional analysis
        print(f"\nProblem Configuration Analysis:")
        print(f"Total arms: {len(all_arms)}")
        print(f"Number of clusters: {len(true_means)}")
        print(f"Arms per cluster: {[len(cluster) for cluster in true_means]}")
        print(f"Optimal arm mean: {optimal_mean}")
        print(f"Cluster means: {[max(cluster) for cluster in true_means]}")
        print(f"Beta values (max intra-cluster difference): {betas}")
        
        clusters = [list(range(sum(len(cluster) for cluster in true_means[:i]), 
                              sum(len(cluster) for cluster in true_means[:i+1])))
                    for i in range(len(true_means))]
        print(f"Cluster structure: {clusters}")
        
        # Analyze Constrained Thompson Sampling performance
        print(f"\nConstrained Thompson Sampling Analysis:")
        cts_regrets = np.array(all_results['Constrained-TS'])
        regular_ts_regrets = np.array(all_results['Thompson'])
        
        cts_final = np.mean(cts_regrets[:, -1])
        ts_final = np.mean(regular_ts_regrets[:, -1])
        improvement = ((ts_final - cts_final) / ts_final) * 100
        
        print(f"Constrained TS vs Regular TS: {improvement:+.1f}% improvement")
        print(f"Constrained TS final regret: {cts_final:.2f}")
        print(f"Regular TS final regret: {ts_final:.2f}")
        
    else:
        print("Simulations failed - check error messages above")