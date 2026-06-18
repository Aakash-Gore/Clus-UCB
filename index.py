import numpy as np
import matplotlib.pyplot as plt
from typing import List
import random
from multiprocessing import Pool, cpu_count
from functools import partial

class PowerIndexBandit:
    
    def __init__(self, true_probabilities: List[float], index_type: str = "log", seed: int = None):
        if seed is not None:
            np.random.seed(seed)
            random.seed(seed)
            
        self.n_arms = len(true_probabilities)
        self.true_probs = np.array(true_probabilities)
        self.index_type = index_type  # "log", "loglog", "logloglog", or "loglogloglog"
        
        self.n_pulls = np.zeros(self.n_arms)
        self.total_rewards = np.zeros(self.n_arms)
        self.empirical_means = np.zeros(self.n_arms)
        
        self.regret_history = []
        self.arm_history = []
        self.optimal_arm = np.argmax(self.true_probs)
        
    def pull_arm(self, arm: int) -> int:
        reward = np.random.binomial(1, self.true_probs[arm])
        
        self.n_pulls[arm] += 1
        self.total_rewards[arm] += reward
        self.empirical_means[arm] = self.total_rewards[arm] / self.n_pulls[arm]
        
        return reward
    
    def compute_index(self, arm: int) -> float:
        """
        Compute the index based on type:
        - "log": (1-μ̂) * log(n)
        - "loglog": (1-μ̂) * log(log(n))
        - "logloglog": (1-μ̂) * log(log(log(n)))
        - "loglogloglog": (1-μ̂) * log(log(log(log(n))))
        """
        if self.n_pulls[arm] == 0:
            return float('inf')
        
        u = self.empirical_means[arm]
        n = self.n_pulls[arm]
        
        if self.index_type == "log":
            if n <= 1:
                return -((1-u)) * 1e-10
            return -((1-u)) * np.log(n)
        elif self.index_type == "sqrt":
            return -((1-u)) * np.sqrt(n)
        elif self.index_type == "loglog":
            if n <= np.e:
                return -((1-u)) * 1e-10
            return -((1-u)) * np.log(np.log(n))
        elif self.index_type == "sqrtlog":
            if n <= 1:
                return -((1-u)) * 1e-10
            return -((1-u)) * np.sqrt(np.log(n))
        elif self.index_type == "logloglog":
            if n <= np.e**np.e:
                return -((1-u)) * 1e-10
            # log_n = np.log(n)
            # if log_n <= np.e:
            #     return -((1-u)**4) * 1e-10
            
        # elif self.index_type == "loglogloglog":
        #     if n <= np.e**(np.e**np.e):
        #         return -((1-u)**8) * 1e-10
        #     log_n = np.log(n)
        #     if log_n <= np.e**np.e:
        #         return -((1-u)**8) * 1e-10
        #     log_log_n = np.log(log_n)
        #     if log_log_n <= np.e:
        #         return -((1-u)**8) * 1e-10
        #     return -((1-u)**8) * np.log(np.log(np.log(np.log(np.log(n)))))
        else:
            raise ValueError(f"Unknown index type: {self.index_type}")
    
    def select_arm(self) -> int:
        indices = [self.compute_index(arm) for arm in range(self.n_arms)]
        return np.argmax(indices)
    
    def run_simulation(self, n_rounds: int):
        # Initialize by pulling each arm once
        for arm in range(self.n_arms):
            reward = self.pull_arm(arm)
            regret = self.true_probs[self.optimal_arm] - self.true_probs[arm]
            self.regret_history.append(regret)
            self.arm_history.append(arm)
            
        # Run the main algorithm
        for _ in range(self.n_arms, n_rounds):
            arm = self.select_arm()
            reward = self.pull_arm(arm)
            regret = self.true_probs[self.optimal_arm] - self.true_probs[arm]
            self.regret_history.append(regret)
            self.arm_history.append(arm)
        
        return np.cumsum(self.regret_history)


def run_single_simulation(seed, true_probabilities, index_type, n_rounds):
    """Helper function to run a single simulation - needed for multiprocessing"""
    bandit = PowerIndexBandit(true_probabilities, index_type=index_type, seed=seed)
    cumulative_regret = bandit.run_simulation(n_rounds)
    return cumulative_regret


def run_parallel_simulations(true_probabilities, index_type, n_rounds, n_seeds):
    """Run simulations in parallel using multiprocessing"""
    n_cores = cpu_count()
    print(f"  Using {n_cores} CPU cores")
    
    # Create a partial function with fixed parameters
    simulation_func = partial(
        run_single_simulation,
        true_probabilities=true_probabilities,
        index_type=index_type,
        n_rounds=n_rounds
    )
    
    # Run simulations in parallel
    with Pool(processes=n_cores) as pool:
        all_cumulative_regrets = pool.map(simulation_func, range(n_seeds))
    
    return np.array(all_cumulative_regrets)


if __name__ == "__main__":
    true_probabilities = [0.8, 0.2]
    n_rounds = 10000
    n_seeds = 100

    index_types = ["log", "sqrt", "loglog", "sqrtlog"]
    index_labels = {
        "log":     "-(1-μ̂) log(n)",
        "sqrt":    "-(1-μ̂) √n",
        "loglog":  "-(1-μ̂) log(log(n))",
        "sqrtlog": "-(1-μ̂) √log(n)",    
    }
    colors = ["blue", "red", "green", "purple"]

    print(f"Running simulations with {n_seeds} seeds, {n_rounds:,} rounds")
    print(f"Instance: {true_probabilities}\n")

    results = {}
    for idx_type in index_types:
        print(f"Testing: {index_labels[idx_type]}")
        all_cr = run_parallel_simulations(true_probabilities, idx_type, n_rounds, n_seeds)
        avg = np.mean(all_cr, axis=0)
        std = np.std(all_cr, axis=0)
        results[idx_type] = {'avg': avg, 'std': std}
        print(f"  Final regret: {avg[-1]:.2f} ± {std[-1]:.2f}")

    p1, p2 = true_probabilities
    alpha = (1 - p1) / (1 - p2)
    alpha_str = f"{alpha:.2f}"
    time_steps = np.arange(1, n_rounds + 1)

    eb_indices = np.unique(
        np.round(np.linspace(0, n_rounds - 1, 30)).astype(int)
    )

    plot_configs = [
        {
            'idx_type': 'log',
            'order': time_steps**alpha,
            'order_label': r'$t^{\alpha}$',
            'color': 'blue',
            'title': (
                r'$\psi(t)=\log t$'
                f'  —  normalized by $t^{{\\alpha}}$,  $\\alpha={alpha_str}$'
            ),
        },
        {
            'idx_type': 'sqrt',
            'order': time_steps,
            'order_label': r'$t$',
            'color': 'red',
            'title': r'$\psi(t)=\sqrt{t}$  —  normalized by $t$',
        },
        {
            'idx_type': 'loglog',
            'order': np.exp(np.log(time_steps + 1)**alpha),
            'order_label': r'$\exp((\log t)^{\alpha})$',
            'color': 'green',
            'title': (
                r'$\psi(t)=\log\log t$'
                f'  —  normalized by $\\exp((\\log t)^{{\\alpha}})$,  $\\alpha={alpha_str}$'
            ),
        },
        {
            'idx_type': 'sqrtlog',
            'order': time_steps**(alpha**2),
            'order_label': r'$t^{\alpha^2}$',
            'color': 'purple',
            'title': (
                r'$\psi(t)=\sqrt{\log t}$'
                f'  —  normalized by $t^{{\\alpha^2}}$,  $\\alpha^2={alpha**2:.2f}$'
            ),
        },
    ]

    for config in plot_configs:
        idx_type = config['idx_type']
        order    = config['order']
        color    = config['color']

        avg = results[idx_type]['avg']
        std = results[idx_type]['std']
        norm_avg = avg / order
        norm_std = std / order

        fig, ax = plt.subplots(figsize=(6, 5))
        ax.plot(time_steps, norm_avg, color=color, linewidth=2, label='mean')
        ax.errorbar(
            time_steps[eb_indices],
            norm_avg[eb_indices],
            yerr=norm_std[eb_indices],
            fmt='none',
            color=color,
            capsize=4,
            elinewidth=1.2,
            capthick=1.2,
            label='±1 std',
        )
        ax.set_xlabel('Time Step $t$', fontsize=12)
        ax.set_ylabel(f'$R(t)$ / {config["order_label"]}', fontsize=12)
        ax.set_title(config['title'], fontsize=11, fontweight='bold')
        ax.legend(fontsize=11)
        ax.grid(True, linestyle='--', alpha=0.6)
        plt.tight_layout()
        plt.show()