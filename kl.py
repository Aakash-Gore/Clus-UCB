import numpy as np
from scipy.optimize import minimize_scalar
import matplotlib.pyplot as plt

def kl_divergence(p, q):
    if p == 0:
        return np.log(1 / (1 - q))
    if p>q:
        return 0
    return p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))

def kl_ucb(p_hat, t, n_pulls, c=3):
    """
    Compute KL-UCB index for a given empirical mean p_hat, time step t, and number of pulls.
    """
    if n_pulls == 0:
        return 1  # Optimistic initialization

    bound = np.log(t) / n_pulls + c * np.log(np.log(t)) / n_pulls

    def obj(q):
        return kl_divergence(p_hat, q) - bound

    result = minimize_scalar(lambda q: abs(obj(q)), bounds=(p_hat, 1), method='bounded')
    return result.x

def kl_ucb_bandit_simulation(time_horizon, true_means):
    """
    Run KL-UCB bandit simulation with predefined true means.
    """
    n_arms = len(true_means)
    regrets_list = []

    for _ in range(10):  # Run 10 simulations
        n_pulls = np.zeros(n_arms)
        rewards = np.zeros(n_arms)
        empirical_means = np.zeros(n_arms) 
        regrets = []
        optimal_mean = max(true_means)
        total_reward = 0

        for t in range(1, time_horizon + 1):
            if t <= n_arms:
                chosen_arm = t - 1  # Play each arm once initially
            else:
                ucb_values = [kl_ucb(empirical_means[i], t, n_pulls[i]) for i in range(n_arms)]
                chosen_arm = np.argmax(ucb_values)

            reward = np.random.binomial(1, true_means[chosen_arm])
            rewards[chosen_arm] += reward
            n_pulls[chosen_arm] += 1
            empirical_means[chosen_arm] = rewards[chosen_arm] / n_pulls[chosen_arm]

            total_reward += true_means[chosen_arm]
            regrets.append(optimal_mean * t - total_reward)

        regrets_list.append(regrets)

    avg_regrets = np.mean(regrets_list, axis=0)
    return avg_regrets

def theoretical_lower_bound(time_horizon, true_means):
    """
    Compute theoretical lower bound on regret using Lai & Robbins' bound.
    """
    optimal_mean = max(true_means)
    suboptimal_means = [p for p in true_means if p < optimal_mean]
    
    if not suboptimal_means:
        return np.zeros(time_horizon)

    lower_bound = np.zeros(time_horizon)
    for t in range(1, time_horizon + 1):
        sum_terms = sum((np.log(t) / kl_divergence(p, optimal_mean)) for p in suboptimal_means)
        lower_bound[t - 1] = sum_terms

    return lower_bound

def plot_regret(regrets_kl, lower_bound):
    """
    Plot KL-UCB regret vs theoretical lower bound.
    """
    plt.figure(figsize=(8, 5))
    plt.plot(regrets_kl, label="KL-UCB Expected Regret") 
    plt.plot(lower_bound, label="Theoretical Lower Bound", linestyle='dashed')
    plt.xlabel("Time Step")
    plt.ylabel("Cumulative Expected Regret")
    plt.title("KL-UCB vs Theoretical Lower Bound")
    plt.legend()
    plt.show()

# Example Usage
true_means = [0.1,0.12,0.23,0.88]  # Bernoulli arms
time_horizon = 5000

regrets_kl = kl_ucb_bandit_simulation(time_horizon, true_means)
lower_bound = theoretical_lower_bound(time_horizon, true_means)

plot_regret(regrets_kl, lower_bound)
