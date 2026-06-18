import numpy as np
import matplotlib.pyplot as plt
from typing import List
import random
from multiprocessing import Pool, cpu_count
from functools import partial

class BanditAlgorithm:
    
    def __init__(self, true_probabilities: List[float], algorithm: str = "loglog", seed: int = None):
        if seed is not None:
            np.random.seed(seed)
            random.seed(seed)
            
        self.n_arms = len(true_probabilities)
        self.true_probs = np.array(true_probabilities)
        self.algorithm = algorithm  # "loglog" or "thompson"
        
        self.n_pulls = np.zeros(self.n_arms)
        self.total_rewards = np.zeros(self.n_arms)
        self.empirical_means = np.zeros(self.n_arms)
        
        # For Thompson Sampling (Beta distribution parameters)
        self.alpha = np.ones(self.n_arms)  # successes + 1
        self.beta = np.ones(self.n_arms)   # failures + 1
        
        self.regret_history = []
        self.arm_history = []
        self.optimal_arm = np.argmax(self.true_probs)
        
    def pull_arm(self, arm: int) -> int:
        reward = np.random.binomial(1, self.true_probs[arm])
        
        self.n_pulls[arm] += 1
        self.total_rewards[arm] += reward
        self.empirical_means[arm] = self.total_rewards[arm] / self.n_pulls[arm]
        
        # Update Beta parameters for Thompson Sampling
        if reward == 1:
            self.alpha[arm] += 1
        else:
            self.beta[arm] += 1
        
        return reward
    
    def compute_loglog_index(self, arm: int) -> float:
        """
        Compute the log-log index: -(1-μ̂) * log(log(n))
        """
        if self.n_pulls[arm] == 0:
            return float('inf')
        
        u = self.empirical_means[arm]
        n = self.n_pulls[arm]
        
        if n <= np.e:
            return -((1-u)**4) * 1e-10  # Small value for small n
        return -((1-u)**4) * np.log(np.log(n))
    
    def select_arm(self) -> int:
        if self.algorithm == "loglog":
            indices = [self.compute_loglog_index(arm) for arm in range(self.n_arms)]
            return np.argmax(indices)
        
        elif self.algorithm == "thompson":
            # Thompson Sampling: sample from Beta distribution for each arm
            samples = [np.random.beta(self.alpha[arm], self.beta[arm]) 
                      for arm in range(self.n_arms)]
            return np.argmax(samples)
        
        else:
            raise ValueError(f"Unknown algorithm: {self.algorithm}")
    
    def run_simulation(self, n_rounds: int):
        # Initialize by pulling each arm once
        for arm in range(self.n_arms):
            reward = self.pull_arm(arm)
            regret = self.true_probs[self.optimal_arm] - self.true_probs[arm]
            self.regret_history.append(regret)
            self.arm_history.append(arm)
            
        # Run the main algorithm
        for t in range(self.n_arms, n_rounds):
            arm = self.select_arm()
            reward = self.pull_arm(arm)
            regret = self.true_probs[self.optimal_arm] - self.true_probs[arm]
            self.regret_history.append(regret)
            self.arm_history.append(arm)
        
        return np.cumsum(self.regret_history)


def run_single_simulation(seed, true_probabilities, algorithm, n_rounds):
    """Helper function to run a single simulation - needed for multiprocessing"""
    bandit = BanditAlgorithm(true_probabilities, algorithm=algorithm, seed=seed)
    cumulative_regret = bandit.run_simulation(n_rounds)
    return cumulative_regret


def run_parallel_simulations(true_probabilities, algorithm, n_rounds, n_seeds):
    """Run simulations in parallel using multiprocessing"""
    n_cores = cpu_count()
    print(f"  Using {n_cores} CPU cores")
    
    # Create a partial function with fixed parameters
    simulation_func = partial(
        run_single_simulation,
        true_probabilities=true_probabilities,
        algorithm=algorithm,
        n_rounds=n_rounds
    )
    
    # Run simulations in parallel
    with Pool(processes=n_cores) as pool:
        all_cumulative_regrets = pool.map(simulation_func, range(n_seeds))
    
    return np.array(all_cumulative_regrets)


if __name__ == "__main__":
    true_probabilities = [0.5, 0.45]
    n_rounds = 1000000
    n_seeds = 10
    
    algorithms = ["loglog", "thompson"]
    algorithm_labels = {
        "loglog": "(1-μ̂) log(log(n))",
        "thompson": "Thompson Sampling"
    }
    colors = ['red', 'blue']
    
    print(f"Running simulations with {n_seeds} different seeds...")
    print(f"Comparing {len(algorithms)} algorithms")
    print(f"Total rounds per simulation: {n_rounds:,}\n")
    
    results = {}
    
    for algo in algorithms:
        print(f"Testing algorithm: {algorithm_labels[algo]}")
        
        # Run simulations in parallel
        all_cumulative_regrets = run_parallel_simulations(
            true_probabilities, algo, n_rounds, n_seeds
        )
        
        avg_cumulative_regret = np.mean(all_cumulative_regrets, axis=0)
        std_cumulative_regret = np.std(all_cumulative_regrets, axis=0)
        
        results[algo] = {
            'avg': avg_cumulative_regret,
            'std': std_cumulative_regret
        }
        
        print(f"  Final regret: {avg_cumulative_regret[-1]:.2f} ± {std_cumulative_regret[-1]:.2f}\n")
    
    # Plot: Cumulative Regret Comparison
    plt.figure(figsize=(12, 7))
    time_steps = np.arange(1, n_rounds + 1)
    
    for i, algo in enumerate(algorithms):
        avg = results[algo]['avg']
        std = results[algo]['std']
        
        plt.plot(time_steps, avg, color=colors[i], linewidth=2.5,
                label=algorithm_labels[algo])
        plt.fill_between(time_steps, avg - std, avg + std,
                        alpha=0.2, color=colors[i])
    
    #plt.xscale('log', base =2)
    #plt.yscale('log')
    plt.title('Cumulative Regret: Log-Log Index vs Thompson Sampling', 
             fontsize=16, fontweight='bold')
    plt.xlabel('Time Step (t)', fontsize=12)
    plt.ylabel('Cumulative Regret', fontsize=12)
    plt.legend(fontsize=11, loc='upper left')
    plt.grid(True, alpha=0.3, which='both')
    plt.tight_layout()
    plt.show()
    
    # Print summary
    print("\n" + "="*60)
    print("FINAL COMPARISON SUMMARY")
    print("="*60)
    print(f"True probabilities: {true_probabilities}")
    print(f"Total rounds: {n_rounds:,}")
    print(f"Number of seeds: {n_seeds}\n")
    
    for algo in algorithms:
        final_regret = results[algo]['avg'][-1]
        final_std = results[algo]['std'][-1]
        print(f"{algorithm_labels[algo]:30s}: {final_regret:8.2f} ± {final_std:6.2f}")
    
    print("="*60)