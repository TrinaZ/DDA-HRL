import random
import numpy as np
import pickle
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
import gymnasium as gym
from gymnasium import spaces

# 定义生成样本大小的函数
def generate_sample_sizes(num_tasks, mean_size, deviation):
    lower_bound = mean_size - deviation
    upper_bound = mean_size + deviation
    sample_sizes = np.random.randint(lower_bound, upper_bound, size=num_tasks)
    print(f"Generated {num_tasks} sample sizes with mean {mean_size} and deviation {deviation}.")
    return sample_sizes

# 定义计算处理时间的函数
def calculate_processing_times(sample_sizes, processing_times):
    sample_sizes_array = sample_sizes[:, np.newaxis]
    processing_times_array = np.array(processing_times)
    processing_time_matrix = sample_sizes_array * processing_times_array
    print(f"Calculated processing time matrix with shape {processing_time_matrix.shape}.")
    return processing_time_matrix

# 定义生成推荐矩阵的函数
def generate_recommendation_matrix(num_tasks, num_software, complexity='medium'):
    recommendation_matrix = np.zeros((num_tasks, num_software), dtype=int)
    for i in range(num_tasks):
        if complexity == 'low':
            num_software_per_task = np.random.randint(4, 9)
        elif complexity == 'medium':
            num_software_per_task = np.random.randint(10, 21)
        elif complexity == 'high':
            num_software_per_task = np.random.randint(30, 41)
        software_indices = np.random.choice(num_software, num_software_per_task, replace=False)
        recommendation_matrix[i, software_indices] = 1
    print(f"Generated recommendation matrix with shape {recommendation_matrix.shape} and complexity {complexity}.")
    return recommendation_matrix

# 定义生成资源占用矩阵的函数
def generate_resource_usage(num_software, num_resources):
    cpu = np.random.randint(1, 4, size=num_software)
    memory = np.random.randint(1, 16, size=num_software)
    disk = np.random.randint(10, 100, size=num_software)
    resource_usage_matrix = np.column_stack((cpu, memory, disk))
    print(f"Generated resource usage matrix with shape {resource_usage_matrix.shape}.")
    return resource_usage_matrix

# 定义生成任务到达时间的函数
def generate_task_arrival_times(num_tasks, lambda_rate):
    inter_arrival_times = np.random.exponential(1 / lambda_rate, num_tasks)
    arrival_times = np.cumsum(inter_arrival_times)
    print(f"Generated task arrival times with lambda rate {lambda_rate}.")
    return arrival_times

# 定义生成任务依赖关系的函数
def generate_task_dependencies(num_tasks, max_dependencies=3):
    dependency_matrix = np.zeros((num_tasks, num_tasks), dtype=int)
    for i in range(num_tasks):
        if i > 0:
            num_deps = np.random.randint(0, min(i, max_dependencies) + 1)
            dependencies = np.random.choice(i, num_deps, replace=False)
            dependency_matrix[i, dependencies] = 1
    print(f"Generated task dependency matrix with shape {dependency_matrix.shape}.")
    return dependency_matrix

# 定义生成任务属性的函数
def generate_task_attributes(num_tasks, mean_size, deviation, processing_times, num_software, complexity='medium'):
    sample_sizes = generate_sample_sizes(num_tasks, mean_size, deviation)
    processing_time_matrix = calculate_processing_times(sample_sizes, processing_times)
    recommendation_matrix = generate_recommendation_matrix(num_tasks, num_software, complexity)
    dependency_matrix = generate_task_dependencies(num_tasks)
    return sample_sizes, processing_time_matrix, recommendation_matrix, dependency_matrix

# 定义模拟在线调度过程的函数
def simulate_online_scheduling(num_tasks, lambda_rate, mean_size, deviation, processing_times, num_software, num_resources, complexity='medium'):
    arrival_times = generate_task_arrival_times(num_tasks, lambda_rate)
    sample_sizes, processing_time_matrix, recommendation_matrix, dependency_matrix = generate_task_attributes(num_tasks, mean_size, deviation, processing_times, num_software, complexity)
    resource_usage_matrix = generate_resource_usage(num_software, num_resources)
    print(f"Simulated online scheduling data with {num_tasks} tasks and complexity {complexity}.")
    return arrival_times, sample_sizes, processing_time_matrix, recommendation_matrix, dependency_matrix, resource_usage_matrix

# 定义保存在线调度数据的函数
def save_online_scheduling_data(filename, arrival_times, sample_sizes, processing_time_matrix, recommendation_matrix, dependency_matrix, resource_usage_matrix):
    data = {
        'arrival_times': arrival_times,
        'sample_sizes': sample_sizes,
        'processing_time_matrix': processing_time_matrix,
        'recommendation_matrix': recommendation_matrix,
        'dependency_matrix': dependency_matrix,
        'resource_usage_matrix': resource_usage_matrix
    }
    with open(filename, 'wb') as f:
        pickle.dump(data, f)
    print(f"Saved online scheduling data to {filename}.")

# 随机调度策略
def random_scheduling(arrival_times, processing_time_matrix, dependency_matrix):
    num_tasks = len(arrival_times)
    schedule = []
    completed_tasks = set()

    for t in range(num_tasks):
        available_tasks = [i for i in range(num_tasks) if i not in completed_tasks and all(dep in completed_tasks for dep in np.where(dependency_matrix[i] == 1)[0])]
        if available_tasks:
            task = random.choice(available_tasks)
            schedule.append(task)
            completed_tasks.add(task)

    return schedule

# 基于优先级的调度策略
def priority_scheduling(arrival_times, processing_time_matrix, dependency_matrix):
    num_tasks = len(arrival_times)
    schedule = []
    completed_tasks = set()

    # 为每个任务分配优先级（基于处理时间）
    priorities = np.sum(processing_time_matrix, axis=1)

    for t in range(num_tasks):
        available_tasks = [i for i in range(num_tasks) if i not in completed_tasks and all(dep in completed_tasks for dep in np.where(dependency_matrix[i] == 1)[0])]
        if available_tasks:
            task = max(available_tasks, key=lambda x: priorities[x])
            schedule.append(task)
            completed_tasks.add(task)

    return schedule

# 定义策略网络
class PolicyNet(nn.Module):
    def __init__(self, state_dim, hidden_dim, action_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
            nn.Softmax(dim=1)
        )

    def forward(self, x):
        return self.net(x)

# 定义PPO智能体
class PPOAgent:
    def __init__(self, state_dim, hidden_dim, action_dim, actor_lr=5e-4, critic_lr=5e-3, gamma=0.95, lmbda=0.95, eps=0.3, epochs=10):
        self.actor = PolicyNet(state_dim, hidden_dim, action_dim)
        self.critic = PolicyNet(state_dim, hidden_dim, 1)
        self.actor_optim = optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_optim = optim.Adam(self.critic.parameters(), lr=critic_lr)
        self.gamma = gamma
        self.lmbda = lmbda
        self.eps = eps
        self.epochs = epochs
        self.memory = []

    def select_action(self, state):
        state_tensor = torch.FloatTensor(state).unsqueeze(0)
        probs = self.actor(state_tensor)
        dist = Categorical(probs)
        action = dist.sample()
        log_prob = dist.log_prob(action).detach()
        return action.item(), log_prob

    def store_transition(self, transition):
        self.memory.append(transition)

    def update(self):
        states, actions, old_log_probs, rewards, dones = zip(*self.memory)
        states = torch.FloatTensor(np.array(states))
        actions = torch.LongTensor(actions)
        old_log_probs = torch.cat(old_log_probs)
        rewards = torch.FloatTensor(rewards)
        dones = torch.FloatTensor(dones)

        with torch.no_grad():
            values = self.critic(states).squeeze()
            returns = rewards + self.gamma * self.critic(states).squeeze() * (1 - dones)
            advantages = returns - values

        for _ in range(self.epochs):
            batch_indices = np.random.choice(len(states), size=32, replace=False)
            batch_states = states[batch_indices]
            batch_actions = actions[batch_indices]
            batch_old_log_probs = old_log_probs[batch_indices]
            batch_advantages = advantages[batch_indices]
            batch_returns = returns[batch_indices]

            new_probs = self.actor(batch_states)
            new_dist = Categorical(new_probs)
            new_log_probs = new_dist.log_prob(batch_actions)

            ratio = torch.exp(new_log_probs - batch_old_log_probs)
            clipped_ratio = torch.clamp(ratio, 1 - self.eps, 1 + self.eps)
            policy_loss = -torch.mean(torch.min(ratio * batch_advantages, clipped_ratio * batch_advantages))

            self.actor_optim.zero_grad()
            policy_loss.backward()
            self.actor_optim.step()

            value_loss = nn.MSELoss()(self.critic(batch_states).squeeze(), batch_returns)

            self.critic_optim.zero_grad()
            value_loss.backward()
            self.critic_optim.step()

        self.memory = []

# 定义任务调度环境
class TaskSchedulingEnv(gym.Env):
    def __init__(self, arrival_times, processing_time_matrix, dependency_matrix):
        self.arrival_times = arrival_times
        self.processing_time_matrix = processing_time_matrix
        self.dependency_matrix = dependency_matrix
        self.num_tasks = len(arrival_times)
        self.state = np.zeros(self.num_tasks, dtype=int)
        self.completed_tasks = set()
        self.current_time = 0

        self.action_space = spaces.Discrete(self.num_tasks)
        self.observation_space = spaces.Box(low=0, high=1, shape=(self.num_tasks,), dtype=np.int32)

    def reset(self):
        self.state = np.zeros(self.num_tasks, dtype=int)
        self.completed_tasks = set()
        self.current_time = 0
        return self.state

    def step(self, action):
        if action in self.completed_tasks:
            reward = -10  # 重复调度惩罚
        elif all(dep in self.completed_tasks for dep in np.where(self.dependency_matrix[action] == 1)[0]):
            self.state[action] = 1
            self.completed_tasks.add(action)
            self.current_time += self.processing_time_matrix[action].sum()
            reward = 10  # 成功调度奖励
        else:
            reward = -10  # 依赖未满足惩罚

        done = len(self.completed_tasks) == self.num_tasks
        return self.state, reward, done, False, {}

    def render(self, mode="human"):
        print(f"Current State: {self.state}, Completed Tasks: {self.completed_tasks}, Current Time: {self.current_time}")

# 训练PPO智能体
def train_ppo(env, agent, num_episodes=1000):
    episode_rewards = []

    for episode in range(num_episodes):
        state = env.reset()
        done = False
        total_reward = 0

        while not done:
            action, log_prob = agent.select_action(state)
            next_state, reward, done, _, _ = env.step(action)
            agent.store_transition((state, action, log_prob, reward, done))
            state = next_state
            total_reward += reward

        agent.update()
        episode_rewards.append(total_reward)

        if (episode + 1) % 100 == 0:
            print(f"Episode {episode + 1}, Total Reward: {total_reward}")

        if (episode + 1) % 500 == 0:
            print(f"Average Reward over last 500 episodes: {np.mean(episode_rewards[-500:])}")

    return episode_rewards

# 可视化调度结果
def visualize_scheduling(schedule, arrival_times, processing_time_matrix):
    num_tasks = len(schedule)
    task_completion_times = np.zeros(num_tasks)

    for i, task in enumerate(schedule):
        task_completion_times[task] = i

    plt.figure(figsize=(10, 6))
    plt.bar(range(num_tasks), task_completion_times, tick_label=range(num_tasks))
    plt.xlabel('Task Index')
    plt.ylabel('Completion Time')
    plt.title('Task Completion Order')
    plt.show()

# 示例参数
num_tasks = 200
lambda_rate = 0.5
mean_size = 100
deviation = 10
processing_times = [1, 10, 30, 4, 5, 4, 5, 6, 10, 1]
num_software = 50
num_resources = 3
complexity = 'high'

# 生成在线调度数据
arrival_times, sample_sizes, processing_time_matrix, recommendation_matrix, dependency_matrix, resource_usage_matrix = simulate_online_scheduling(num_tasks, lambda_rate, mean_size, deviation, processing_times, num_software, num_resources, complexity)

# 保存在线调度数据
save_online_scheduling_data('online_scheduling_data.dat', arrival_times, sample_sizes, processing_time_matrix, recommendation_matrix, dependency_matrix, resource_usage_matrix)

# 加载数据
with open('online_scheduling_data.dat', 'rb') as f:
    data = pickle.load(f)

arrival_times = data['arrival_times']
processing_time_matrix = data['processing_time_matrix']
dependency_matrix = data['dependency_matrix']

# 随机调度
random_schedule = random_scheduling(arrival_times, processing_time_matrix, dependency_matrix)
visualize_scheduling(random_schedule, arrival_times, processing_time_matrix)

# 基于优先级的调度
priority_schedule = priority_scheduling(arrival_times, processing_time_matrix, dependency_matrix)
visualize_scheduling(priority_schedule, arrival_times, processing_time_matrix)

# 强化学习调度
env = TaskSchedulingEnv(arrival_times, processing_time_matrix, dependency_matrix)
agent = PPOAgent(state_dim=env.num_tasks, hidden_dim=128, action_dim=env.num_tasks)
ppo_rewards = train_ppo(env, agent, num_episodes=1000)

# 使用训练好的智能体进行调度
state = env.reset()
done = False
ppo_schedule = []

while not done:
    action, _ = agent.select_action(state)
    next_state, _, done, _, _ = env.step(action)
    ppo_schedule.append(action)
    state = next_state

visualize_scheduling(ppo_schedule, arrival_times, processing_time_matrix)