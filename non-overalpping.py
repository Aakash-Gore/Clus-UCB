import numpy as np
import matplotlib.pyplot as plt
from scipy import optimize
from multiprocessing import Pool, cpu_count
import time
from typing import List, Tuple, Dict
import warnings
warnings.filterwarnings('ignore')

class BanditArm:
    """Bernoulli bandit arm"""
    def __init__(self, mean: float):
        self.mean = mean
    
    def pull(self) -> float:
        return np.random.binomial(1, self.mean)

def kl_divergence(p: float, q: float) -> float:
    """Compute KL divergence between two Bernoulli distributions"""
    if p == 0:
        return 0 if q == 0 else np.inf
    if p == 1:
        return 0 if q == 1 else np.inf
    if q == 0 or q == 1:
        return np.inf
    return p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))

def d_plus(p: float, q: float) -> float:
    """Compute d+(p,q) = d(p,q) if p < q, else 0"""
    if p >= q:
        return 0.0
    return kl_divergence(p, q)

def solve_ucb_bernoulli(emp_mean: float, n_pulls: int, confidence: float) -> float:
    """Solve for UCB using KL divergence for Bernoulli distributions"""
    if n_pulls == 0:
        return 1.0
    
    if emp_mean >= 1.0:
        return 1.0
    
    def objective(q):
        return n_pulls * d_plus(emp_mean, q) - confidence
    
    try:
        if objective(1.0) <= 0:
            return 1.0
        
        # Binary search for the solution
        low, high = emp_mean, 1.0
        while high - low > 1e-6:
            mid = (low + high) / 2
            if objective(mid) <= 0:
                low = mid
            else:
                high = mid
        return low
    except:
        return min(1.0, emp_mean + np.sqrt(2 * confidence / max(n_pulls, 1)))

def solve_lcb_bernoulli(emp_mean: float, n_pulls: int, confidence: float) -> float:
    """Solve for LCB using KL divergence for Bernoulli distributions"""
    if n_pulls == 0:
        return 0.0
    
    if emp_mean <= 0.0:
        return 0.0
    
    def objective(q):
        return n_pulls * d_plus(q, emp_mean) - confidence
    
    try:
        if objective(0.0) <= 0:
            return 0.0
        
        # Binary search for the solution
        low, high = 0.0, emp_mean
        while high - low > 1e-6:
            mid = (low + high) / 2
            if objective(mid) <= 0:
                high = mid
            else:
                low = mid
        return high
    except:
        return max(0.0, emp_mean - np.sqrt(2 * confidence / max(n_pulls, 1)))

class KLUCBAlgorithm:
    """KL-UCB Algorithm"""
    def __init__(self, arms: List[BanditArm]):
        self.arms = arms
        self.K = len(arms)
        self.reset()
    
    def reset(self):
        self.n_pulls = np.zeros(self.K, dtype=int)
        self.total_rewards = np.zeros(self.K)
        self.emp_means = np.zeros(self.K)
        self.ucbs = np.ones(self.K)
        self.t = 0
        
    def update_ucbs(self):
        """Update UCB values for all arms"""
        confidence = np.log(self.t) + 3 * np.log(np.log(max(self.t, 3)))
        for k in range(self.K):
            if self.n_pulls[k] > 0:
                self.ucbs[k] = solve_ucb_bernoulli(self.emp_means[k], self.n_pulls[k], confidence)
            else:
                self.ucbs[k] = 1.0
    
    def select_arm(self) -> int:
        return np.argmax(self.ucbs)
    
    def update(self, arm: int, reward: float):
        self.n_pulls[arm] += 1
        self.total_rewards[arm] += reward
        self.emp_means[arm] = self.total_rewards[arm] / self.n_pulls[arm]
        self.t += 1

class ClusUCBAlgorithm:
    """True Clus-UCB Algorithm as described in the paper"""
    def __init__(self, arms: List[BanditArm], clusters: List[List[int]]):
        self.arms = arms
        self.clusters = clusters
        self.K = len(arms)
        self.M = len(clusters)
        self.arm_to_cluster = {}
        for c, cluster_arms in enumerate(clusters):
            for arm in cluster_arms:
                self.arm_to_cluster[arm] = c
        self.reset()
    
    def reset(self):
        self.n_pulls = np.zeros(self.K, dtype=int)
        self.total_rewards = np.zeros(self.K)
        self.emp_means = np.zeros(self.K)
        self.ucbs = np.ones(self.K)
        self.lcbs = np.zeros(self.K)
        self.cluster_ucbs = np.ones(self.M)
        self.cluster_means = np.zeros(self.M)
        self.cluster_total_pulls = np.zeros(self.M, dtype=int)
        self.t = 0
        
    def f(self, n):
        """Confidence function f(n) = log(n) + c*log(log(n))"""
        if n <= 2:
            return 1.0
        # Using c = 3 as in the paper for theoretical guarantees
        return np.log(n) + 3 * np.log(np.log(n))
    
    def update_bounds(self):
        """Update UCB and LCB values for arms and clusters"""
        confidence = self.f(self.t)
        
        # Update arm-level bounds
        for k in range(self.K):
            if self.n_pulls[k] > 0:
                self.ucbs[k] = solve_ucb_bernoulli(self.emp_means[k], self.n_pulls[k], confidence)
                self.lcbs[k] = solve_lcb_bernoulli(self.emp_means[k], self.n_pulls[k], confidence)
            else:
                self.ucbs[k] = 1.0
                self.lcbs[k] = 0.0
        
        # Update cluster-level information
        for c, cluster_arms in enumerate(self.clusters):
            # Cluster estimated mean (weighted by pulls)
            total_pulls = sum(self.n_pulls[k] for k in cluster_arms)
            total_rewards = sum(self.total_rewards[k] for k in cluster_arms)
            
            self.cluster_total_pulls[c] = total_pulls
            if total_pulls > 0:
                self.cluster_means[c] = total_rewards / total_pulls
                
                # Cluster UCB: max δ such that Σ_k t_k * d+(μ̂_k, δ) ≤ f(n)
                self.cluster_ucbs[c] = self._compute_cluster_ucb(c, confidence)
            else:
                self.cluster_means[c] = 0.0
                self.cluster_ucbs[c] = 1.0
    
    def _compute_cluster_ucb(self, cluster_idx: int, confidence: float) -> float:
        """Compute cluster UCB: max δ such that Σ_k t_k * d+(μ̂_k, δ) ≤ f(n)"""
        cluster_arms = self.clusters[cluster_idx]
        
        def cluster_objective(delta):
            total = 0.0
            for k in cluster_arms:
                if self.n_pulls[k] > 0:
                    total += self.n_pulls[k] * d_plus(self.emp_means[k], delta)
            return total - confidence
        
        try:
            if cluster_objective(1.0) <= 0:
                return 1.0
            
            # Find the cluster empirical mean as starting point
            cluster_emp_mean = self.cluster_means[cluster_idx]
            
            # Binary search for cluster UCB
            low, high = max(0.0, cluster_emp_mean), 1.0
            while high - low > 1e-6:
                mid = (low + high) / 2
                if cluster_objective(mid) <= 0:
                    low = mid
                else:
                    high = mid
            return low
        except:
            # Fallback to simple UCB
            total_pulls = self.cluster_total_pulls[cluster_idx]
            if total_pulls > 0:
                return min(1.0, self.cluster_means[cluster_idx] + 
                          np.sqrt(2 * confidence / total_pulls))
            return 1.0
    
    def get_leader_cluster(self) -> int:
        """Leader cluster: L(n) = argmax_c μ̂^c"""
        return np.argmax(self.cluster_means)
    
    def select_arm(self) -> int:
        """Core Clus-UCB selection logic"""
        if self.t <= self.K:  # Initial exploration
            return self.t % self.K
        
        leader_cluster = self.get_leader_cluster()
        leader_arms = self.clusters[leader_cluster]
        
        # Check the condition: l_c(n)/(M+1) ∈ ℕ 
        # This is a periodic exploration condition
        # We'll use a simplified version: explore leader if t % (M+1) == 0
        if self.t % (self.M + 1) == 0:
            # Select arm with highest UCB in leader cluster
            best_arm_in_leader = -1
            best_ucb = -1
            for k in leader_arms:
                if self.ucbs[k] > best_ucb:
                    best_ucb = self.ucbs[k]
                    best_arm_in_leader = k
            return best_arm_in_leader
        
        # Main decision logic: compare UCBs of leader arms vs other cluster UCBs
        
        # Find best UCB in leader cluster
        best_leader_ucb = -1
        best_leader_arm = -1
        for k in leader_arms:
            if self.ucbs[k] > best_leader_ucb:
                best_leader_ucb = self.ucbs[k]
                best_leader_arm = k
        
        # Find best UCB among other clusters
        best_other_cluster_ucb = -1
        best_other_cluster = -1
        for c in range(self.M):
            if c != leader_cluster and self.cluster_ucbs[c] > best_other_cluster_ucb:
                best_other_cluster_ucb = self.cluster_ucbs[c]
                best_other_cluster = c
        
        # Decision: compare best leader arm UCB vs best other cluster UCB
        if best_other_cluster_ucb > best_leader_ucb:
            # Select from other cluster: choose arm with minimum LCB (most conservative)
            other_cluster_arms = self.clusters[best_other_cluster]
            best_arm_in_other = -1
            min_lcb = float('inf')
            for k in other_cluster_arms:
                if self.lcbs[k] < min_lcb:
                    min_lcb = self.lcbs[k]
                    best_arm_in_other = k
            return best_arm_in_other
        else:
            # Select from leader cluster: choose arm with highest UCB
            return best_leader_arm
    
    def update(self, arm: int, reward: float):
        self.n_pulls[arm] += 1
        self.total_rewards[arm] += reward
        self.emp_means[arm] = self.total_rewards[arm] / self.n_pulls[arm]
        self.t += 1

def run_single_simulation(args):
    """Run a single simulation of both algorithms"""
    arms, clusters, horizon, update_freq, sim_id = args
    
    print(f"Starting simulation {sim_id + 1}")
    
    # Initialize algorithms
    kl_ucb = KLUCBAlgorithm([BanditArm(arm.mean) for arm in arms])
    clus_ucb = ClusUCBAlgorithm([BanditArm(arm.mean) for arm in arms], clusters)
    
    # Find optimal arm
    optimal_arm = np.argmax([arm.mean for arm in arms])
    optimal_mean = arms[optimal_arm].mean
    
    # Storage for results
    kl_regret = np.zeros(horizon)
    clus_regret = np.zeros(horizon)
    kl_cumulative_regret = 0
    clus_cumulative_regret = 0
    
    for t in range(horizon):
        # Update bounds periodically
        if t % update_freq == 0 or t < len(arms):
            kl_ucb.update_ucbs()
            clus_ucb.update_bounds()
        
        # KL-UCB step
        if t < len(arms):
            kl_arm = t % len(arms)  # Initial exploration
        else:
            kl_arm = kl_ucb.select_arm()
        
        kl_reward = arms[kl_arm].pull()
        kl_ucb.update(kl_arm, kl_reward)
        kl_instantaneous_regret = optimal_mean - arms[kl_arm].mean
        kl_cumulative_regret += kl_instantaneous_regret
        kl_regret[t] = kl_cumulative_regret
        
        # Clus-UCB step
        clus_arm = clus_ucb.select_arm()
        clus_reward = arms[clus_arm].pull()
        clus_ucb.update(clus_arm, clus_reward)
        clus_instantaneous_regret = optimal_mean - arms[clus_arm].mean
        clus_cumulative_regret += clus_instantaneous_regret
        clus_regret[t] = clus_cumulative_regret
    
    print(f"Completed simulation {sim_id + 1}")
    return kl_regret, clus_regret, kl_ucb.n_pulls, clus_ucb.n_pulls

def main():
    # Problem setup based on the paper
    print("Setting up the bandit problem...")
    print("="*60)
    
    # Create arms with means as in the paper: (0.93, 0.76, 0.60), (0.55, 0.46, 0.51), (0.1, 0.2, 0.16, 0.23)
    arm_means = [0.8, 0.76, 0.60, 0.55, 0.46, 0.51, 0.1, 0.2, 0.16, 0.23]
    arms = [BanditArm(mean) for mean in arm_means]
    
    # Define clusters (non-overlapping)
    clusters = [
        [0, 1, 2],      # Cluster 1: high means (0.93, 0.76, 0.60)
        [3, 4, 5],      # Cluster 2: medium means (0.55, 0.46, 0.51)
        [6, 7, 8, 9]    # Cluster 3: low means (0.1, 0.2, 0.16, 0.23)
    ]
    
    print(f"Arms: {len(arms)} arms")
    for i, mean in enumerate(arm_means):
        cluster_id = next(c for c, cluster in enumerate(clusters) if i in cluster)
        print(f"  Arm {i}: mean = {mean:.3f} (Cluster {cluster_id + 1})")
    
    print(f"\nClusters:")
    for c, cluster in enumerate(clusters):
        cluster_means = [arm_means[k] for k in cluster]
        print(f"  Cluster {c+1}: arms {cluster}, means {cluster_means}")
    
    print(f"\nOptimal arm: {np.argmax(arm_means)} with mean {max(arm_means)}")
    
    # Simulation parameters
    horizon = int(1e6)
    update_freq = 50
    n_simulations = 20
    n_cores = min(4, cpu_count())
    
    print(f"\nSimulation Parameters:")
    print(f"  Horizon: {horizon:,} time steps")
    print(f"  Simulations: {n_simulations}")
    print(f"  Parallel cores: {n_cores}")
    print(f"  UCB update frequency: every {update_freq} steps")
    print("="*60)
    
    # Prepare arguments for parallel processing
    sim_args = [(arms, clusters, horizon, update_freq, i) for i in range(n_simulations)]
    
    # Run simulations in parallel
    start_time = time.time()
    print(f"Starting {n_simulations} parallel simulations...")
    
    with Pool(n_cores) as pool:
        results = pool.map(run_single_simulation, sim_args)
    
    end_time = time.time()
    print(f"\nAll simulations completed in {end_time - start_time:.2f} seconds")
    
    # Process results
    kl_regrets = np.array([result[0] for result in results])
    clus_regrets = np.array([result[1] for result in results])
    kl_pulls = np.array([result[2] for result in results])
    clus_pulls = np.array([result[3] for result in results])
    
    # Compute statistics
    kl_mean_regret = np.mean(kl_regrets, axis=0)
    kl_std_regret = np.std(kl_regrets, axis=0)
    clus_mean_regret = np.mean(clus_regrets, axis=0)
    clus_std_regret = np.std(clus_regrets, axis=0)
    
    kl_mean_pulls = np.mean(kl_pulls, axis=0)
    clus_mean_pulls = np.mean(clus_pulls, axis=0)
    
    # Progress report
    print("\n" + "="*80)
    print("FINAL RESULTS SUMMARY")
    print("="*80)
    
    print(f"\nFinal Regret (mean ± std over {n_simulations} simulations):")
    print(f"KL-UCB:   {kl_mean_regret[-1]:8.2f} ± {kl_std_regret[-1]:6.2f}")
    print(f"Clus-UCB: {clus_mean_regret[-1]:8.2f} ± {clus_std_regret[-1]:6.2f}")
    improvement = ((kl_mean_regret[-1] - clus_mean_regret[-1]) / kl_mean_regret[-1] * 100)
    print(f"Improvement: {improvement:6.1f}%")
    
    print(f"\nRegret at different time points:")
    checkpoints = [1000, 10000, 50000, 100000, 1000000]
    for cp in checkpoints:
        if cp <= horizon:
            idx = cp - 1
            print(f"  T={cp:6d}: KL-UCB={kl_mean_regret[idx]:7.1f}, Clus-UCB={clus_mean_regret[idx]:7.1f}, "
                  f"Ratio={clus_mean_regret[idx]/kl_mean_regret[idx]:.3f}")
    
    print(f"\nAverage arm pulls over {n_simulations} simulations:")
    print("Arm  | Mean    | Cluster | KL-UCB   | Clus-UCB | Difference | Ratio")
    print("-" * 70)
    for i, mean in enumerate(arm_means):
        cluster_id = next(c for c, cluster in enumerate(clusters) if i in cluster) + 1
        diff = kl_mean_pulls[i] - clus_mean_pulls[i]
        ratio = clus_mean_pulls[i] / kl_mean_pulls[i] if kl_mean_pulls[i] > 0 else 0
        print(f"{i:2d}   | {mean:.3f}   | {cluster_id:7d} | {kl_mean_pulls[i]:8.0f} | "
              f"{clus_mean_pulls[i]:8.0f} | {diff:10.0f} | {ratio:.3f}")
    
    print(f"\nCluster-wise analysis:")
    for c, cluster in enumerate(clusters):
        kl_cluster_pulls = sum(kl_mean_pulls[k] for k in cluster)
        clus_cluster_pulls = sum(clus_mean_pulls[k] for k in cluster)
        cluster_means = [arm_means[k] for k in cluster]
        min_mean = min(cluster_means)
        max_mean = max(cluster_means)
        
        print(f"Cluster {c+1}: arms {cluster}")
        print(f"  Means: min={min_mean:.3f}, max={max_mean:.3f}")
        print(f"  Total pulls - KL-UCB: {kl_cluster_pulls:.0f}, Clus-UCB: {clus_cluster_pulls:.0f}")
        print(f"  Ratio: {clus_cluster_pulls/kl_cluster_pulls:.3f}")
    
    # Theoretical analysis
    optimal_arm_idx = np.argmax(arm_means)
    optimal_mean = arm_means[optimal_arm_idx]
    optimal_cluster = next(c for c, cluster in enumerate(clusters) if optimal_arm_idx in cluster)
    
    print(f"\nTheoretical Analysis:")
    print(f"Optimal arm: {optimal_arm_idx} (mean={optimal_mean:.3f}) in cluster {optimal_cluster+1}")
    
    # Compute approximate lower bound for Clus-UCB
    theoretical_bound = 0
    
    # Regret from non-optimal clusters
    for c, cluster in enumerate(clusters):
        if c != optimal_cluster:
            min_mean_in_cluster = min(arm_means[k] for k in cluster)
            gap = optimal_mean - min_mean_in_cluster
            # Simplified bound using gap^2/2 as approximation for KL divergence
            if gap > 0:
                kl_approx = gap**2 / 2
                theoretical_bound += gap / kl_approx
    
    # Regret within optimal cluster
    optimal_cluster_arms = clusters[optimal_cluster]
    for k in optimal_cluster_arms:
        if k != optimal_arm_idx:
            gap = optimal_mean - arm_means[k]
            if gap > 0:
                kl_approx = gap**2 / 2
                theoretical_bound += gap / kl_approx
    
    theoretical_bound *= np.log(horizon)
    
    print(f"Approximate theoretical lower bound: {theoretical_bound:.2f}")
    print(f"Actual Clus-UCB regret: {clus_mean_regret[-1]:.2f}")
    print(f"Ratio to bound: {clus_mean_regret[-1] / theoretical_bound:.2f}")
    
    # Create comprehensive plots
    plt.figure(figsize=(18, 6))
    
    # Plot 1: Regret over time
    plt.subplot(1, 3, 1)
    time_steps = np.arange(1, horizon + 1)
    plt.plot(time_steps, kl_mean_regret, 'b-', label='KL-UCB', linewidth=2)
    plt.fill_between(time_steps, 
                     kl_mean_regret - kl_std_regret/2, 
                     kl_mean_regret + kl_std_regret/2, 
                     alpha=0.2, color='blue')
    plt.plot(time_steps, clus_mean_regret, 'r-', label='Clus-UCB', linewidth=2)
    plt.fill_between(time_steps, 
                     clus_mean_regret - clus_std_regret/2, 
                     clus_mean_regret + clus_std_regret/2, 
                     alpha=0.2, color='red')
    plt.xlabel('Time Steps')
    plt.ylabel('Cumulative Regret')
    plt.title('Regret Comparison Over Time')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot 2: Log-scale regret
    plt.subplot(1, 3, 2)
    plt.loglog(time_steps[1:], kl_mean_regret[1:], 'b-', label='KL-UCB', linewidth=2)
    plt.loglog(time_steps[1:], clus_mean_regret[1:], 'r-', label='Clus-UCB', linewidth=2)
    plt.loglog(time_steps[1:], np.log(time_steps[1:]) * 50, 'k--', label='O(log T)', alpha=0.7)
    plt.xlabel('Time Steps (log scale)')
    plt.ylabel('Cumulative Regret (log scale)')
    plt.title('Log-Log Scale Regret')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot 3: Arm selection frequency with clusters
    plt.subplot(1, 3, 3)
    x = np.arange(len(arms))
    width = 0.35
    
    # Color code by clusters
    colors_kl = ['lightblue', 'lightblue', 'lightblue', 'lightgreen', 'lightgreen', 'lightgreen',
                 'lightcoral', 'lightcoral', 'lightcoral', 'lightcoral']
    colors_clus = ['blue', 'blue', 'blue', 'green', 'green', 'green', 
                   'red', 'red', 'red', 'red']
    
    plt.bar(x - width/2, kl_mean_pulls, width, label='KL-UCB', alpha=0.7, color=colors_kl)
    plt.bar(x + width/2, clus_mean_pulls, width, label='Clus-UCB', alpha=0.9, color=colors_clus)
    plt.xlabel('Arms')
    plt.ylabel('Average Number of Pulls')
    plt.title('Arm Selection Frequency by Cluster')
    plt.legend()
    plt.xticks(x)
    
    # Add arm means and cluster indicators
    for i, (kl_pulls, clus_pulls, mean) in enumerate(zip(kl_mean_pulls, clus_mean_pulls, arm_means)):
        cluster_id = next(c for c, cluster in enumerate(clusters) if i in cluster) + 1
        max_pulls = max(kl_pulls, clus_pulls)
        plt.text(i, max_pulls + max(kl_mean_pulls) * 0.02, f'{mean:.3f}\nC{cluster_id}', 
                ha='center', va='bottom', fontsize=8)
    
    plt.tight_layout()
    plt.savefig('clus_ucb_comparison_results.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"\nDetailed plots saved as 'clus_ucb_comparison_results.png'")
    print("="*80)
    print("Analysis complete!")

if __name__ == "__main__":
    main()