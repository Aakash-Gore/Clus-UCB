import numpy as np
import matplotlib.pyplot as plt


class PowerOfTwoForcedExploration:
    """
    2-armed bandit policy with forced exploration:
    - If any arm has been pulled n times where n is a power of 2:
      Pull that arm in this round, then pull the other arm in the next round
    - Otherwise: pull the arm with higher empirical mean
    """
    def __init__(self):
        self.n_arms = 2
        self.pulls = np.zeros(2, dtype=int)
        self.rewards = np.zeros(2)
        self.forced_pull = None
        
    def is_power_of_two(self, n):
        """Check if n is a power of 2."""
        if n <= 0:
            return False
        return (n & (n - 1)) == 0
    
    def get_empirical_mean(self, arm):
        """Get empirical mean for an arm."""
        if self.pulls[arm] == 0:
            return 0.0
        return self.rewards[arm] / self.pulls[arm]
    
    def select_arm(self):
        """Select arm according to the policy."""
        # Handle initial case: pull each arm once
        if np.any(self.pulls == 0):
            return np.argmin(self.pulls)
        
        # If we have a forced pull from previous round
        if self.forced_pull is not None:
            arm = self.forced_pull
            self.forced_pull = None
            return arm
        
        # Check if any arm has been pulled a power-of-2 times
        for arm in range(self.n_arms):
            if self.is_power_of_two(self.pulls[arm]):
                # Pull this arm now, and schedule the other arm for next round
                self.forced_pull = 1 - arm
                return arm
        
        # No power of 2, compare empirical means
        means = [self.get_empirical_mean(arm) for arm in range(self.n_arms)]
        return np.argmax(means)
    
    def update(self, arm, reward):
        """Update statistics after observing reward."""
        self.pulls[arm] += 1
        self.rewards[arm] += reward


def run_experiment(true_means, n_rounds, n_runs=100):
    """Run experiment and return cumulative regret."""
    optimal_reward = np.max(true_means)
    cumulative_regrets = np.zeros((n_runs, n_rounds))
    
    for run in range(n_runs):
        agent = PowerOfTwoForcedExploration()
        cumulative_regret = 0
        
        for t in range(n_rounds):
            arm = agent.select_arm()
            reward = np.random.binomial(1, true_means[arm])
            regret = optimal_reward - true_means[arm]
            cumulative_regret += regret
            cumulative_regrets[run, t] = cumulative_regret
            agent.update(arm, reward)
    
    return np.mean(cumulative_regrets, axis=0), np.std(cumulative_regrets, axis=0)


def plot_regret():
    """Plot regret over time."""
    true_means = [0.3, 0.7]
    n_rounds = 100000
    n_runs = 50
    
    print(f"Running {n_runs} experiments for {n_rounds} rounds...")
    
    mean_regret, std_regret = run_experiment(true_means, n_rounds, n_runs)
    
    plt.figure(figsize=(10, 6))
    time_steps = np.arange(n_rounds)
    plt.plot(time_steps, mean_regret, linewidth=2, color='steelblue')
    plt.fill_between(time_steps, 
                     mean_regret - std_regret, 
                     mean_regret + std_regret, 
                     alpha=0.3, 
                     color='steelblue')
    
    plt.xlabel('Time Steps', fontsize=12)
    plt.ylabel('Cumulative Regret', fontsize=12)
    plt.title('Cumulative Regret vs Time', fontsize=13, fontweight='bold')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    plot_regret()