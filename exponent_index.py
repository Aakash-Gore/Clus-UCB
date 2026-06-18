import numpy as np
import matplotlib.pyplot as plt


class BanditInstance:
    """Two-armed bandit instance with Bernoulli rewards."""
    
    def __init__(self, probabilities, seed=42):
        assert len(probabilities) == 2, "This implementation is for 2-armed bandits only"
        self.probabilities = np.array(probabilities)
        self.num_arms = 2
        self.optimal_mean = np.max(probabilities)
        self.suboptimal_mean = np.min(probabilities)
        self.optimal_arm = np.argmax(probabilities)
        self.suboptimal_arm = np.argmin(probabilities)
        self.rng = np.random.RandomState(seed)
    
    def pull(self, arm):
        """Pull arm and return reward (0 or 1)."""
        return 1 if self.rng.rand() < self.probabilities[arm] else 0
    
    def get_regret(self, arm):
        """Get instantaneous regret for pulling this arm."""
        return self.optimal_mean - self.probabilities[arm]


def compute_index(emp_mean, num_pulls, a):
    """
    Compute index for an arm.
    
    Index = ((u - 1)^a) * log(n)
    
    Parameters:
    -----------
    emp_mean : float
        Empirical mean of the arm
    num_pulls : int
        Number of times arm has been pulled
    a : int
        Positive integer parameter
        
    Returns:
    --------
    float : index value
    """
    if num_pulls == 0:
        return float('inf')  # Unpulled arms have infinite index
    
    ind = 0
    p = num_pulls > 0 and (num_pulls & (num_pulls - 1) == 0)
    if p == True:
        ind = -num_pulls
    else:
        ind = emp_mean
    return ind#-((1-emp_mean) ** a) * np.log(num_pulls)


def run_index_policy(instance, a, num_steps, seed=42):
    """
    Run Index Policy on 2-armed bandit.
    
    Index of arm with n pulls and empirical mean u is: ((u-1)^a) * log(n)
    
    Parameters:
    -----------
    instance : BanditInstance
        The 2-armed bandit instance
    a : int
        Positive integer parameter for index computation
    num_steps : int
        Number of steps to run
    seed : int
        Random seed (unused, for API consistency)
        
    Returns:
    --------
    dict with 'regret', 'pulls', 'rewards', 'empirical_means'
    """
    num_arms = 2
    
    # Track statistics
    pulls = np.zeros(num_arms, dtype=int)
    rewards = np.zeros(num_arms, dtype=float)
    cumulative_regret = np.zeros(num_steps)
    
    for t in range(num_steps):
        # Compute empirical means
        emp_means = np.divide(
            rewards, 
            pulls, 
            out=np.zeros(num_arms), 
            where=pulls > 0
        )
        
        # Compute indices for each arm
        indices = np.array([
            compute_index(emp_means[i], pulls[i], a)
            for i in range(num_arms)
        ])
        
        # Select arm with highest index
        selected_arm = np.argmax(indices)
        
        # Pull arm and observe reward
        reward = instance.pull(selected_arm)
        
        # Update statistics
        pulls[selected_arm] += 1
        rewards[selected_arm] += reward
        instant_regret = instance.get_regret(selected_arm)
        cumulative_regret[t] = instant_regret if t == 0 else cumulative_regret[t-1] + instant_regret
    
    # Final empirical means
    final_emp_means = np.divide(
        rewards, 
        pulls, 
        out=np.zeros(num_arms), 
        where=pulls > 0
    )
    
    return {
        'regret': cumulative_regret,
        'pulls': pulls,
        'rewards': rewards,
        'empirical_means': final_emp_means
    }


def plot_regret_curves(instance, results, a):
    """
    Plot regret vs time and normalized regret vs time.
    
    Parameters:
    -----------
    instance : BanditInstance
        The bandit instance
    results : dict
        Results from run_index_policy
    a : int
        Parameter used in index policy
    """
    u1 = instance.optimal_mean
    u2 = instance.suboptimal_mean
    
    steps = np.arange(1, len(results['regret']) + 1)
    regret = results['regret']
    
    # Compute exponent: ((1-u1)/(1-u2))^a
    exponent = ((1 - u1) / (1 - u2)) ** a
    
    # Compute normalized regret: R(t) / t^exponent
    normalized_regret = regret / (steps ** exponent)
    
    # Create figure with two subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot 1: Regret vs Time
    ax1.plot(steps, regret, linewidth=2, color='#2563eb')
    ax1.set_xlabel('Time (t)', fontsize=12)
    ax1.set_ylabel('Cumulative Regret R(t)', fontsize=12)
    ax1.set_title(f'Regret vs Time\n(a={a}, u1={u1:.2f}, u2={u2:.2f})', 
                  fontsize=13, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Normalized Regret vs Time
    ax2.plot(steps, normalized_regret, linewidth=2, color='#dc2626')
    ax2.set_xlabel('Time (t)', fontsize=12)
    ax2.set_ylabel(f'R(t) / $t^{{{exponent:.3f}}}$', fontsize=12)
    ax2.set_title(f'Normalized Regret vs Time\n$R(t) / t^{{((1-u_1)/(1-u_2))^a}}$', 
                  fontsize=13, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()


def print_statistics(instance, results, a):
    """Print final statistics of the experiment."""
    print(f"\n{'='*70}")
    print(f"Index Policy with a={a}")
    print(f"Index formula: ((u-1)^{a}) * log(n)")
    print(f"{'='*70}")
    print(f"\nBandit Configuration:")
    print(f"  Arm 0 probability: {instance.probabilities[0]:.3f}")
    print(f"  Arm 1 probability: {instance.probabilities[1]:.3f}")
    print(f"  Optimal arm: {instance.optimal_arm} (mean = {instance.optimal_mean:.3f})")
    print(f"  Suboptimal arm: {instance.suboptimal_arm} (mean = {instance.suboptimal_mean:.3f})")
    
    print(f"\n{'Arm':<6} {'True Prob':<12} {'Pulls':<10} {'Rewards':<10} {'Emp. Mean':<12} {'Pull %':<10}")
    print(f"{'-'*70}")
    
    total_pulls = sum(results['pulls'])
    for i in range(2):
        pulls = results['pulls'][i]
        rewards = results['rewards'][i]
        emp_mean = results['empirical_means'][i]
        pull_pct = (pulls / total_pulls * 100) if total_pulls > 0 else 0
        
        marker = " *" if i == instance.optimal_arm else ""
        print(f"{i:<6} {instance.probabilities[i]:<12.3f} {pulls:<10} {rewards:<10.0f} "
              f"{emp_mean:<12.3f} {pull_pct:<10.1f}{marker}")
    
    u1 = instance.optimal_mean
    u2 = instance.suboptimal_mean
    exponent = ((1 - u1) / (1 - u2)) ** a
    
    print(f"\n{'-'*70}")
    print(f"Final Cumulative Regret: {results['regret'][-1]:.2f}")
    print(f"Transformation exponent ((1-u1)/(1-u2))^a = {exponent:.4f}")
    print(f"{'='*70}\n")


# Example usage
if __name__ == "__main__":
    # Define 2-armed bandit instance
    probabilities = [0.5, 0.6]  # u2=0.4 (suboptimal), u1=0.7 (optimal)
    instance = BanditInstance(probabilities, seed=42)
    
    # Run index policy with a=2
    a = 2
    num_steps = 100000
    results = run_index_policy(instance, a, num_steps)
    
    # Print statistics
    print_statistics(instance, results, a)
    
    # Plot regret curves
    plot_regret_curves(instance, results, a)
    
    # Compare different values of a
    print("\n" + "="*70)
    print("Comparing different values of a:")
    print("="*70)
    
    a_values = [1,2,3,4]
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    for idx, a_val in enumerate(a_values):
        instance_new = BanditInstance(probabilities, seed=42)
        res = run_index_policy(instance_new, a_val, num_steps)
        
        u1 = instance_new.optimal_mean
        u2 = instance_new.suboptimal_mean
        exponent = ((1 - u1) / (1 - u2)) ** a_val
        
        steps = np.arange(1, len(res['regret']) + 1)
        
        axes[idx].plot(steps, res['regret'], linewidth=2)
        axes[idx].set_xlabel('Time (t)', fontsize=11)
        axes[idx].set_ylabel('Cumulative Regret', fontsize=11)
        axes[idx].set_title(f'a={a_val}, Final Regret={res["regret"][-1]:.1f}', 
                           fontsize=12, fontweight='bold')
        axes[idx].grid(True, alpha=0.3)
        
        print(f"a={a_val}: Final regret = {res['regret'][-1]:.2f}, "
              f"Exponent = {exponent:.4f}")
    
    plt.tight_layout()
    plt.suptitle(f'Index Policy Comparison (u1={probabilities[1]}, u2={probabilities[0]})', 
                 fontsize=14, fontweight='bold', y=1.02)
    plt.show()