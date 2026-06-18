import time
import multiprocessing

def square(n):
    time.sleep(1)  # Simulate a time-consuming task
    return n * n

def min_drops(k, n):
    # min number of moves to check n floors with k eggs
    dp = [[0] * (k + 1) for _ in range(n + 1)]
    m = 0
    while dp[m][k] < n:
        m += 1
        for eggs in range(1, k + 1):
            dp[m][eggs] = dp[m - 1][eggs - 1]+ dp[m - 1][eggs]+ + 1
    return m, dp


if __name__ == "__main__":
    m, dp = min_drops(2,100)
    print(m)
    print(dp)