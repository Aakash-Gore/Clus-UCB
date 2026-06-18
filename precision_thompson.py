import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import beta
import seaborn as sns

class ThompsonSamplingLimitedBits:
    """
    Thompson Sampling for Bernoulli bandits with limited randomness precision.
    
    Args:
        n_arms: Number of bandit arms
        B: Number of bits of randomness (precision)
    """
    def __init__(self, n_arms, B=None):
        self.n_arms = n_arms
        self.B = B  # Number of bits of randomness
        self.alpha = np.ones(n_arms)  # Success counts + 1 (Beta prior)
        self.beta_params = np.ones(n_arms)  # Failure counts + 1 (Beta prior)
        
    def sample_theta(self):
        """Sample theta from Beta distributions with limited precision."""
        theta = np.zeros(self.n_arms)
        
        for i in range(self.n_arms):
            if self.B is None:
                # Infinite precision (standard Thompson Sampling)
                theta[i] = np.random.beta(self.alpha[i], self.beta_params[i])
            else:
                # Limited precision: discretize to 2^B levels
                # Sample a uniform random integer from [0, 2^B - 1]
                u_discrete = np.random.randint(0, 2**self.B)
                # Convert to uniform [0, 1] with B bits of precision
                u = u_discrete / (2**self.B - 1)
                # Use inverse CDF (quantile function) of Beta distribution
                theta[i] = beta.ppf(u, self.alpha[i], self.beta_params[i])
                
        return theta
    
    def select_arm(self):
        """Select arm using Thompson Sampling."""
        theta = self.sample_theta()
        return np.argmax(theta)
    
    def update(self, arm, reward):
        """Update posterior distribution after observing reward."""
        if reward == 1:
            self.alpha[arm] += 1
        else:
            self.beta_params[arm] += 1


def run_experiment(true_means, n_rounds, B=None, n_runs=100):
    """
    Run Thompson Sampling experiment with limited bits.
    
    Args:
        true_means: True reward probabilities for each arm
        n_rounds: Number of rounds to play
        B: Number of bits of randomness (None = infinite precision)
        n_runs: Number of independent runs for averaging
        
    Returns:
        Average regret over time
    """
    n_arms = len(true_means)
    optimal_reward = np.max(true_means)
    cumulative_regrets = np.zeros((n_runs, n_rounds))
    
    for run in range(n_runs):
        agent = ThompsonSamplingLimitedBits(n_arms, B)
        cumulative_regret = 0
        
        for t in range(n_rounds):
            # Select arm
            arm = agent.select_arm()
            
            # Observe reward
            reward = np.random.binomial(1, true_means[arm])
            
            # Update regret
            regret = optimal_reward - true_means[arm]
            cumulative_regret += regret
            cumulative_regrets[run, t] = cumulative_regret
            
            # Update agent
            agent.update(arm, reward)
    
    return np.mean(cumulative_regrets, axis=0)


def plot_regret_vs_bits():
    """Plot regret curves for different numbers of bits."""
    # Setup
    true_means = [0.3, 0.5, 0.7, 0.8]  # 4-armed bandit
    n_rounds = 100000
    n_runs = 1
    
    # Different bit precisions to test
    bit_values = [2, 4, 8, 12, 16, None]  # None = infinite precision
    colors = sns.color_palette("viridis", len(bit_values))
    
    plt.figure(figsize=(14, 5))
    
    # Plot 1: Cumulative regret over time
    plt.subplot(1, 2, 1)
    results = {}
    
    for i, B in enumerate(bit_values):
        print(f"Running experiment with B={B}...")
        regret = run_experiment(true_means, n_rounds, B, n_runs)
        results[B] = regret
        
        # Plot individual result
        plt.figure(figsize=(10, 6))
        plt.plot(regret, color=colors[i], linewidth=2)
        label = f"B={B}" if B is not None else "B=∞ (standard TS)"
        plt.xlabel('Time Steps', fontsize=12)
        plt.ylabel('Cumulative Regret', fontsize=12)
        plt.title(f'Thompson Sampling with {label}', fontsize=13, fontweight='bold')
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()
        
        label = f"B={B}" if B is not None else "B=∞ (standard TS)"
        plt.figure(plt.figure(1).number)  # Switch back to the comparison plot
        plt.subplot(1, 2, 1)
        plt.plot(regret, label=label, color=colors[i], linewidth=2 if B is None else 1.5)
    
    plt.xlabel('Time Steps', fontsize=12)
    plt.ylabel('Cumulative Regret', fontsize=12)
    plt.title('Thompson Sampling: Cumulative Regret vs. Bits of Randomness', fontsize=13, fontweight='bold')
    plt.legend(loc='upper left', fontsize=9)
    plt.grid(alpha=0.3)
    
    # Plot 2: Final regret vs. number of bits
    plt.subplot(1, 2, 2)
    
    final_regrets = []
    bit_labels = []
    
    for B in bit_values:
        if B is not None:
            final_regrets.append(results[B][-1])
            bit_labels.append(B)
    
    # Add infinite precision
    final_regrets.append(results[None][-1])
    bit_labels.append(np.max(bit_labels) + 4)  # Place infinity to the right
    
    plt.plot(bit_labels[:-1], final_regrets[:-1], 'o-', linewidth=2, markersize=8, color='steelblue')
    plt.axhline(y=final_regrets[-1], color='red', linestyle='--', linewidth=2, label='B=∞ (standard TS)')
    
    plt.xlabel('Number of Bits (B)', fontsize=12)
    plt.ylabel('Final Cumulative Regret', fontsize=12)
    plt.title('Final Regret vs. Bits of Randomness', fontsize=13, fontweight='bold')
    plt.grid(alpha=0.3)
    plt.legend(fontsize=10)
    plt.xticks(bit_labels[:-1] + [bit_labels[-1]], 
               [str(b) for b in bit_labels[:-1]] + ['∞'])
    
    plt.tight_layout()
    plt.show()
    
    # Print summary statistics
    print("\n" + "="*60)
    print("SUMMARY: Final Cumulative Regret after 2000 rounds")
    print("="*60)
    for B in bit_values:
        label = f"B={B}" if B is not None else "B=∞"
        print(f"{label:12s}: {results[B][-1]:.2f}")
    print("="*60)
    
    return results


if __name__ == "__main__":
    print("Thompson Sampling with Limited Bits of Randomness")
    print("="*60)
    print("\nThis experiment tests how the precision of random sampling")
    print("affects Thompson Sampling performance in a 4-armed bandit.")
    print("\nTrue arm means: [0.3, 0.5, 0.7, 0.8]")
    print("Optimal arm: #4 (mean=0.8)")
    print("\n")
    
    results = plot_regret_vs_bits()
