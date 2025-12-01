
import numpy as np

# 定义状态、动作、奖励和转移概率
states = ["High Load", "Low Load", "Task Completed"]
actions = ["Assign to High-Performance Node", "Assign to Low-Performance Node", "Wait"]
rewards = {
    ("High Load", "Assign to High-Performance Node"): 1,
    ("Low Load", "Assign to Low-Performance Node"): 0.5,
    ("High Load", "Wait"): -0.1,
    ("Low Load", "Wait"): -0.1,
}
transition_prob = {
    ("High Load", "Assign to High-Performance Node", "Low Load"): 0.7,
    ("High Load", "Assign to High-Performance Node", "High Load"): 0.3,
    ("Low Load", "Assign to Low-Performance Node", "Task Completed"): 0.9,
    ("Low Load", "Assign to Low-Performance Node", "Low Load"): 0.1,
}

# 初始化值函数
V = {s: 0 for s in states}
gamma = 0.9  # 折扣因子

# 值迭代
for _ in range(1000):  # 迭代次数
    new_V = {}
    for s in states:
        max_value = -np.inf
        for a in actions:
            total = 0
            for s_next in states:
                prob = transition_prob.get((s, a, s_next), 0)
                reward = rewards.get((s, a), 0)
                total += prob * (reward + gamma * V[s_next])
            if total > max_value:
                max_value = total
        new_V[s] = max_value
    V = new_V

# 输出最优值函数
print("Optimal Value Function:")
for s in states:
    print(f"V({s}) = {V[s]:.2f}")