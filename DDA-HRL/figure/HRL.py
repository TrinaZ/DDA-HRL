# # # # import torch
# # # # import torch.nn as nn
# # # # import torch.optim as optim
# # # # import numpy as np
# # # # import matplotlib.pyplot as plt
# # # #
# # # # # 高层控制器网络
# # # # class ControllerNet(nn.Module):
# # # #     def __init__(self, state_dim, num_subtasks):
# # # #         super(ControllerNet, self).__init__()
# # # #         self.fc = nn.Sequential(
# # # #             nn.Linear(state_dim, 128),
# # # #             nn.ReLU(),
# # # #             nn.Linear(128, num_subtasks)
# # # #         )
# # # #
# # # #     def forward(self, state):
# # # #         return self.fc(state)
# # # #
# # # # # 子任务策略网络
# # # # class SubtaskPolicyNet(nn.Module):
# # # #     def __init__(self, state_dim, action_dim):
# # # #         super(SubtaskPolicyNet, self).__init__()
# # # #         self.fc = nn.Sequential(
# # # #             nn.Linear(state_dim, 128),
# # # #             nn.ReLU(),
# # # #             nn.Linear(128, action_dim)
# # # #         )
# # # #
# # # #     def forward(self, state):
# # # #         return self.fc(state)
# # # #
# # # # # 子任务类
# # # # class Subtask:
# # # #     def __init__(self, policy_net):
# # # #         self.policy_net = policy_net
# # # #
# # # #     def select_action(self, state):
# # # #         state_tensor = torch.FloatTensor(state).unsqueeze(0)
# # # #         action_probs = self.policy_net(state_tensor)
# # # #         action = torch.argmax(action_probs).item()
# # # #         return action
# # # #
# # # # # 分层强化学习智能体
# # # # class HRLAgent:
# # # #     def __init__(self, state_dim, action_dim, num_subtasks):
# # # #         self.controller = ControllerNet(state_dim, num_subtasks)
# # # #         self.subtasks = [Subtask(SubtaskPolicyNet(state_dim, action_dim)) for _ in range(num_subtasks)]
# # # #         self.controller_optimizer = optim.Adam(self.controller.parameters(), lr=0.001)
# # # #         self.subtask_optimizers = [optim.Adam(subtask.policy_net.parameters(), lr=0.001) for subtask in self.subtasks]
# # # #         self.gamma = 0.99
# # # #
# # # #     def select_subtask(self, state):
# # # #         state_tensor = torch.FloatTensor(state).unsqueeze(0)
# # # #         subtask_probs = self.controller(state_tensor)
# # # #         selected_subtask = torch.argmax(subtask_probs).item()
# # # #         return selected_subtask
# # # #
# # # #     def train_subtask(self, subtask_idx, state, action, reward, next_state, done):
# # # #         optimizer = self.subtask_optimizers[subtask_idx]
# # # #         subtask = self.subtasks[subtask_idx]
# # # #         state_tensor = torch.FloatTensor(state).unsqueeze(0)
# # # #         next_state_tensor = torch.FloatTensor(next_state).unsqueeze(0)
# # # #         q_values = subtask.policy_net(state_tensor)
# # # #         next_q_values = subtask.policy_net(next_state_tensor)
# # # #         target_q_value = reward + (1 - done) * self.gamma * torch.max(next_q_values).item()
# # # #         loss = nn.functional.mse_loss(q_values[0, action], torch.tensor(target_q_value))
# # # #         optimizer.zero_grad()
# # # #         loss.backward()
# # # #         optimizer.step()
# # # #
# # # #     def train_controller(self, state, subtask_idx, reward, next_state, done):
# # # #         state_tensor = torch.FloatTensor(state).unsqueeze(0)
# # # #         next_state_tensor = torch.FloatTensor(next_state).unsqueeze(0)
# # # #         controller_q_values = self.controller(state_tensor)
# # # #         next_controller_q_values = self.controller(next_state_tensor)
# # # #         target_q_value = reward + (1 - done) * self.gamma * torch.max(next_controller_q_values).item()
# # # #         loss = nn.functional.mse_loss(controller_q_values[0, subtask_idx], torch.tensor(target_q_value))
# # # #         self.controller_optimizer.zero_grad()
# # # #         loss.backward()
# # # #         self.controller_optimizer.step()
# # # #
# # # # # 示例环境
# # # # class TaskSchedulingEnv:
# # # #     def __init__(self):
# # # #         self.state_dim = 10
# # # #         self.action_dim = 5
# # # #         self.num_subtasks = 3
# # # #
# # # #     def reset(self):
# # # #         return np.random.rand(self.state_dim)
# # # #
# # # #     def step(self, action):
# # # #         reward = np.random.rand()
# # # #         next_state = np.random.rand(self.state_dim)
# # # #         done = np.random.rand() > 0.9
# # # #         return next_state, reward, done, {}
# # # #
# # # # # 训练函数
# # # # def train_hrl(env, agent, num_episodes=1000):
# # # #     total_rewards = []
# # # #     for episode in range(num_episodes):
# # # #         state = env.reset()
# # # #         total_reward = 0
# # # #
# # # #         while True:
# # # #             subtask_idx = agent.select_subtask(state)
# # # #             action = agent.subtasks[subtask_idx].select_action(state)
# # # #             next_state, reward, done, _ = env.step(action)
# # # #             total_reward += reward
# # # #
# # # #             agent.train_subtask(subtask_idx, state, action, reward, next_state, done)
# # # #             agent.train_controller(state, subtask_idx, reward, next_state, done)
# # # #
# # # #             state = next_state
# # # #             if done:
# # # #                 break
# # # #
# # # #         total_rewards.append(total_reward)
# # # #         print(f'Episode {episode}: Total Reward: {total_reward}')
# # # #
# # # #     return total_rewards
# # # #
# # # # # 初始化环境和智能体
# # # # env = TaskSchedulingEnv()
# # # # agent = HRLAgent(env.state_dim, env.action_dim, env.num_subtasks)
# # # #
# # # # # 训练智能体
# # # # num_episodes = 1000
# # # # total_rewards = train_hrl(env, agent, num_episodes=num_episodes)
# # # #
# # # # # 可视化结果
# # # # plt.figure(figsize=(12, 6))
# # # # plt.plot(total_rewards, label='Total Reward per Episode')
# # # # plt.plot(np.convolve(total_rewards, np.ones(50) / 50, mode='valid'), label='Moving Average (50 episodes)')
# # # # plt.xlabel('Episode')
# # # # plt.ylabel('Total Reward')
# # # # plt.title('Training Progress')
# # # # plt.legend()
# # # # plt.grid(True)
# # # # plt.show()
# # # import torch
# # # import torch.nn as nn
# # # import torch.optim as optim
# # # import numpy as np
# # # import matplotlib.pyplot as plt
# # #
# # # # 高层控制器网络
# # # class ControllerNet(nn.Module):
# # #     def __init__(self, state_dim, num_subtasks):
# # #         super(ControllerNet, self).__init__()
# # #         self.fc = nn.Sequential(
# # #             nn.Linear(state_dim, 256),  # 增加隐藏层大小
# # #             nn.ReLU(),
# # #             nn.Linear(256, num_subtasks)
# # #         )
# # #
# # #     def forward(self, state):
# # #         return self.fc(state)
# # #
# # # # 子任务策略网络
# # # class SubtaskPolicyNet(nn.Module):
# # #     def __init__(self, state_dim, action_dim):
# # #         super(SubtaskPolicyNet, self).__init__()
# # #         self.fc = nn.Sequential(
# # #             nn.Linear(state_dim, 256),  # 增加隐藏层大小
# # #             nn.ReLU(),
# # #             nn.Linear(256, action_dim)
# # #         )
# # #
# # #     def forward(self, state):
# # #         return self.fc(state)
# # #
# # # # 子任务类
# # # class Subtask:
# # #     def __init__(self, policy_net):
# # #         self.policy_net = policy_net
# # #
# # #     def select_action(self, state):
# # #         state_tensor = torch.FloatTensor(state).unsqueeze(0)
# # #         action_probs = self.policy_net(state_tensor)
# # #         action = torch.argmax(action_probs).item()
# # #         return action
# # #
# # # # 分层强化学习智能体
# # # class HRLAgent:
# # #     def __init__(self, state_dim, action_dim, num_subtasks):
# # #         self.controller = ControllerNet(state_dim, num_subtasks)
# # #         self.subtasks = [Subtask(SubtaskPolicyNet(state_dim, action_dim)) for _ in range(num_subtasks)]
# # #         self.controller_optimizer = optim.Adam(self.controller.parameters(), lr=0.0005)  # 调整学习率
# # #         self.subtask_optimizers = [optim.Adam(subtask.policy_net.parameters(), lr=0.0005) for subtask in self.subtasks]
# # #         self.gamma = 0.99
# # #
# # #     def select_subtask(self, state):
# # #         state_tensor = torch.FloatTensor(state).unsqueeze(0)
# # #         subtask_probs = self.controller(state_tensor)
# # #         selected_subtask = torch.argmax(subtask_probs).item()
# # #         return selected_subtask
# # #
# # #     def train_subtask(self, subtask_idx, state, action, reward, next_state, done):
# # #         optimizer = self.subtask_optimizers[subtask_idx]
# # #         subtask = self.subtasks[subtask_idx]
# # #         state_tensor = torch.FloatTensor(state).unsqueeze(0)
# # #         next_state_tensor = torch.FloatTensor(next_state).unsqueeze(0)
# # #         q_values = subtask.policy_net(state_tensor)
# # #         next_q_values = subtask.policy_net(next_state_tensor)
# # #         target_q_value = reward + (1 - done) * self.gamma * torch.max(next_q_values).item()
# # #         loss = nn.functional.mse_loss(q_values[0, action], torch.tensor(target_q_value))
# # #         optimizer.zero_grad()
# # #         loss.backward()
# # #         optimizer.step()
# # #
# # #     def train_controller(self, state, subtask_idx, reward, next_state, done):
# # #         state_tensor = torch.FloatTensor(state).unsqueeze(0)
# # #         next_state_tensor = torch.FloatTensor(next_state).unsqueeze(0)
# # #         controller_q_values = self.controller(state_tensor)
# # #         next_controller_q_values = self.controller(next_state_tensor)
# # #         target_q_value = reward + (1 - done) * self.gamma * torch.max(next_controller_q_values).item()
# # #         loss = nn.functional.mse_loss(controller_q_values[0, subtask_idx], torch.tensor(target_q_value))
# # #         self.controller_optimizer.zero_grad()
# # #         loss.backward()
# # #         self.controller_optimizer.step()
# # #
# # # # 示例环境
# # # class TaskSchedulingEnv:
# # #     def __init__(self):
# # #         self.state_dim = 10
# # #         self.action_dim = 5
# # #         self.num_subtasks = 3
# # #
# # #     def reset(self):
# # #         return np.random.rand(self.state_dim)
# # #
# # #     def step(self, action):
# # #         reward = np.random.rand() * 10  # 增加奖励的范围
# # #         next_state = np.random.rand(self.state_dim)
# # #         done = np.random.rand() > 0.9
# # #         return next_state, reward, done, {}
# # #
# # # # 训练函数
# # # def train_hrl(env, agent, num_episodes=10000):  # 增加训练时间
# # #     total_rewards = []
# # #     for episode in range(num_episodes):
# # #         state = env.reset()
# # #         total_reward = 0
# # #
# # #         while True:
# # #             subtask_idx = agent.select_subtask(state)
# # #             action = agent.subtasks[subtask_idx].select_action(state)
# # #             next_state, reward, done, _ = env.step(action)
# # #             total_reward += reward
# # #
# # #             agent.train_subtask(subtask_idx, state, action, reward, next_state, done)
# # #             agent.train_controller(state, subtask_idx, reward, next_state, done)
# # #
# # #             state = next_state
# # #             if done:
# # #                 break
# # #
# # #         total_rewards.append(total_reward)
# # #         if episode % 100 == 0:
# # #             print(f'Episode {episode}: Total Reward: {total_reward}')
# # #
# # #     return total_rewards
# # #
# # # # 初始化环境和智能体
# # # env = TaskSchedulingEnv()
# # # agent = HRLAgent(env.state_dim, env.action_dim, env.num_subtasks)
# # #
# # # # 训练智能体
# # # num_episodes = 10000
# # # total_rewards = train_hrl(env, agent, num_episodes=num_episodes)
# # #
# # # # 可视化结果
# # # plt.figure(figsize=(12, 6))
# # # plt.plot(total_rewards, label='Total Reward per Episode', alpha=0.5)  # 淡化原始曲线
# # # plt.plot(np.convolve(total_rewards, np.ones(100) / 100, mode='valid'), label='Moving Average (100 episodes)')  # 滑动平均值
# # # plt.xlabel('Episode')
# # # plt.ylabel('Total Reward')
# # # plt.title('Training Progress')
# # # plt.legend()
# # # plt.grid(True)
# # # plt.show()
# # import torch
# # import torch.nn as nn
# # import torch.optim as optim
# # import numpy as np
# # import random
# # import matplotlib.pyplot as plt
# #
# #
# # # Option-Critic 架构中的 Critic 网络
# # class CriticNetwork(nn.Module):
# #     def __init__(self, state_dim, num_options):
# #         super(CriticNetwork, self).__init__()
# #         self.fc1 = nn.Linear(state_dim, 128)
# #         self.fc2 = nn.Linear(128, num_options)
# #
# #     def forward(self, state):
# #         x = torch.relu(self.fc1(state))
# #         return self.fc2(x)
# #
# #
# # # Option-Critic 架构中的 Intra-Option Policy 网络
# # class IntraOptionPolicyNetwork(nn.Module):
# #     def __init__(self, state_dim, num_options, action_dim):
# #         super(IntraOptionPolicyNetwork, self).__init__()
# #         self.fc1 = nn.Linear(state_dim, 128)
# #         self.fc2 = nn.Linear(128, action_dim * num_options)
# #         self.num_options = num_options
# #         self.action_dim = action_dim
# #
# #     def forward(self, state, option):
# #         x = torch.relu(self.fc1(state))
# #         policy_logits = self.fc2(x).view(-1, self.num_options, self.action_dim)
# #         return policy_logits[:, option, :]
# #
# #
# # # Option-Critic 架构中的 Termination 网络
# # class TerminationNetwork(nn.Module):
# #     def __init__(self, state_dim, num_options):
# #         super(TerminationNetwork, self).__init__()
# #         self.fc1 = nn.Linear(state_dim, 128)
# #         self.fc2 = nn.Linear(128, num_options)
# #
# #     def forward(self, state):
# #         x = torch.relu(self.fc1(state))
# #         return torch.sigmoid(self.fc2(x))
# #
# #
# # # Option-Critic 智能体
# # class OptionCriticAgent:
# #     def __init__(self, state_dim, action_dim, num_options):
# #         self.num_options = num_options
# #         self.action_dim = action_dim
# #         self.q_net = CriticNetwork(state_dim, num_options)
# #         self.policy_net = IntraOptionPolicyNetwork(state_dim, num_options, action_dim)
# #         self.termination_net = TerminationNetwork(state_dim, num_options)
# #         self.optimizer_q = optim.Adam(self.q_net.parameters(), lr=0.001)
# #         self.optimizer_policy = optim.Adam(self.policy_net.parameters(), lr=0.001)
# #         self.optimizer_term = optim.Adam(self.termination_net.parameters(), lr=0.001)
# #         self.gamma = 0.99
# #         self.epsilon = 1.0
# #         self.epsilon_decay = 0.995
# #         self.epsilon_min = 0.01
# #
# #     def select_option(self, state):
# #         state_tensor = torch.FloatTensor(state).unsqueeze(0)
# #         if random.random() < self.epsilon:
# #             return random.randint(0, self.num_options - 1)
# #         q_values = self.q_net(state_tensor).squeeze(0)
# #         return torch.argmax(q_values).item()
# #
# #     def select_action(self, state, option):
# #         state_tensor = torch.FloatTensor(state).unsqueeze(0)
# #         with torch.no_grad():
# #             policy_logits = self.policy_net(state_tensor, option).squeeze(0)
# #         if random.random() < self.epsilon:
# #             return random.randint(0, self.action_dim - 1)
# #         return torch.argmax(policy_logits).item()
# #
# #     def train(self, state, option, action, reward, next_state, done):
# #         # 转换为张量并添加batch维度
# #         state_tensor = torch.FloatTensor(state).unsqueeze(0)
# #         next_state_tensor = torch.FloatTensor(next_state).unsqueeze(0)
# #
# #         # 更新Q网络
# #         q_values = self.q_net(state_tensor)
# #         next_q_values = self.q_net(next_state_tensor).detach()
# #         max_next_q = next_q_values.max(dim=1)[0].item()
# #         target_q = reward + (1 - done) * self.gamma * max_next_q
# #         loss_q = (q_values[0, option] - target_q) ** 2
# #
# #         self.optimizer_q.zero_grad()
# #         loss_q.backward()
# #         self.optimizer_q.step()
# #
# #         # 更新策略网络
# #         policy_logits = self.policy_net(state_tensor, option).squeeze(0)
# #         loss_policy = -policy_logits[action]
# #
# #         self.optimizer_policy.zero_grad()
# #         loss_policy.backward()
# #         self.optimizer_policy.step()
# #
# #         # 更新终止网络
# #         termination = self.termination_net(state_tensor)[0, option]
# #         loss_term = (termination - (1.0 if done else 0.0)) ** 2
# #
# #         self.optimizer_term.zero_grad()
# #         loss_term.backward()
# #         self.optimizer_term.step()
# #
# #         # 探索率衰减
# #         self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
# #
# #
# # # 示例环境（保持不变）
# # class TaskSchedulingEnv:
# #     def __init__(self):
# #         self.state_dim = 10
# #         self.action_dim = 5
# #         self.num_options = 3
# #
# #     def reset(self):
# #         return np.random.rand(self.state_dim)
# #
# #     def step(self, action):
# #         reward = np.random.rand() * 10
# #         next_state = np.random.rand(self.state_dim)
# #         done = np.random.rand() > 0.9
# #         return next_state, reward, done, {}
# #
# #
# # # 训练流程（保持不变）
# # if __name__ == "__main__":
# #     env = TaskSchedulingEnv()
# #     agent = OptionCriticAgent(env.state_dim, env.action_dim, env.num_options)
# #
# #     num_episodes = 10000
# #     total_rewards = []
# #
# #     for episode in range(num_episodes):
# #         state = env.reset()
# #         option = agent.select_option(state)
# #         done = False
# #         episode_reward = 0
# #
# #         while not done:
# #             action = agent.select_action(state, option)
# #             next_state, reward, done, _ = env.step(action)
# #             episode_reward += reward
# #
# #             # 检查选项终止
# #             if random.random() < agent.termination_net(
# #                     torch.FloatTensor(state).unsqueeze(0)
# #             )[0, option].item():
# #                 option = agent.select_option(next_state)
# #
# #             agent.train(state, option, action, reward, next_state, done)
# #             state = next_state
# #
# #         total_rewards.append(episode_reward)
# #         if episode % 100 == 0:
# #             print(f'Episode {episode}: Total Reward: {episode_reward}')
# #
# #     # 可视化结果
# #     plt.figure(figsize=(12, 6))
# #     plt.plot(total_rewards, alpha=0.5, label='Episode Reward')
# #     plt.plot(np.convolve(total_rewards, np.ones(100) / 100, mode='valid'),
# #              label='Moving Average (100)')
# #     plt.title("Training Progress")
# #     plt.xlabel("Episode")
# #     plt.ylabel("Total Reward")
# #     plt.legend()
# #     plt.grid(True)
# #     plt.show()
# import torch
# import torch.nn as nn
# import torch.optim as optim
# import numpy as np
# import random
# import matplotlib.pyplot as plt
#
#
# # Option-Critic 架构中的 Critic 网络
# class CriticNetwork(nn.Module):
#     def __init__(self, state_dim, num_options):
#         super(CriticNetwork, self).__init__()
#         self.fc1 = nn.Linear(state_dim, 128)
#         self.fc2 = nn.Linear(128, num_options)
#
#     def forward(self, state):
#         x = torch.relu(self.fc1(state))
#         return self.fc2(x)
#
#
# # Option-Critic 架构中的 Intra-Option Policy 网络
# class IntraOptionPolicyNetwork(nn.Module):
#     def __init__(self, state_dim, num_options, action_dim):
#         super(IntraOptionPolicyNetwork, self).__init__()
#         self.fc1 = nn.Linear(state_dim, 128)
#         self.fc2 = nn.Linear(128, action_dim * num_options)
#         self.num_options = num_options
#         self.action_dim = action_dim
#
#     def forward(self, state, option):
#         x = torch.relu(self.fc1(state))
#         policy_logits = self.fc2(x).view(-1, self.num_options, self.action_dim)
#         return policy_logits[:, option, :]
#
#
# # Option-Critic 架构中的 Termination 网络
# class TerminationNetwork(nn.Module):
#     def __init__(self, state_dim, num_options):
#         super(TerminationNetwork, self).__init__()
#         self.fc1 = nn.Linear(state_dim, 128)
#         self.fc2 = nn.Linear(128, num_options)
#
#     def forward(self, state):
#         x = torch.relu(self.fc1(state))
#         return torch.sigmoid(self.fc2(x))
#
#
# # Option-Critic 智能体
# class OptionCriticAgent:
#     def __init__(self, state_dim, action_dim, num_options):
#         self.num_options = num_options
#         self.action_dim = action_dim
#         self.q_net = CriticNetwork(state_dim, num_options)
#         self.policy_net = IntraOptionPolicyNetwork(state_dim, num_options, action_dim)
#         self.termination_net = TerminationNetwork(state_dim, num_options)
#         self.optimizer_q = optim.Adam(self.q_net.parameters(), lr=0.001)
#         self.optimizer_policy = optim.Adam(self.policy_net.parameters(), lr=0.001)
#         self.optimizer_term = optim.Adam(self.termination_net.parameters(), lr=0.001)
#         self.gamma = 0.99
#         self.epsilon = 1.0
#         self.epsilon_decay = 0.995
#         self.epsilon_min = 0.01
#
#     def select_option(self, state):
#         state_tensor = torch.FloatTensor(state).unsqueeze(0)
#         if random.random() < self.epsilon:
#             return random.randint(0, self.num_options - 1)
#         q_values = self.q_net(state_tensor).squeeze(0)
#         return torch.argmax(q_values).item()
#
#     def select_action(self, state, option):
#         state_tensor = torch.FloatTensor(state).unsqueeze(0)
#         with torch.no_grad():
#             policy_logits = self.policy_net(state_tensor, option).squeeze(0)
#         if random.random() < self.epsilon:
#             return random.randint(0, self.action_dim - 1)
#         return torch.argmax(policy_logits).item()
#
#     def train(self, state, option, action, reward, next_state, done):
#         # 转换为张量并添加batch维度
#         state_tensor = torch.FloatTensor(state).unsqueeze(0)
#         next_state_tensor = torch.FloatTensor(next_state).unsqueeze(0)
#
#         # 更新Q网络
#         q_values = self.q_net(state_tensor)
#         next_q_values = self.q_net(next_state_tensor).detach()
#         max_next_q = next_q_values.max(dim=1)[0].item()
#         target_q = reward + (1 - done) * self.gamma * max_next_q
#         loss_q = (q_values[0, option] - target_q) ** 2
#
#         self.optimizer_q.zero_grad()
#         loss_q.backward()
#         self.optimizer_q.step()
#
#         # 更新策略网络
#         policy_logits = self.policy_net(state_tensor, option).squeeze(0)
#         loss_policy = -policy_logits[action]
#
#         self.optimizer_policy.zero_grad()
#         loss_policy.backward()
#         self.optimizer_policy.step()
#
#         # 更新终止网络
#         termination = self.termination_net(state_tensor)[0, option]
#         loss_term = (termination - (1.0 if done else 0.0)) ** 2
#
#         self.optimizer_term.zero_grad()
#         loss_term.backward()
#         self.optimizer_term.step()
#
#         # 探索率衰减
#         self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
#
#
# # 示例环境（保持不变）
# class TaskSchedulingEnv:
#     def __init__(self):
#         self.state_dim = 10
#         self.action_dim = 5
#         self.num_options = 3
#
#     def reset(self):
#         return np.random.rand(self.state_dim)
#
#     def step(self, action):
#         reward = np.random.rand() * 10
#         next_state = np.random.rand(self.state_dim)
#         done = np.random.rand() > 0.9
#         return next_state, reward, done, {}
#
#
# # 训练流程
# if __name__ == "__main__":
#     env = TaskSchedulingEnv()
#     agent = OptionCriticAgent(env.state_dim, env.action_dim, env.num_options)
#
#     num_episodes = 10000
#     total_rewards = []
#     high_reward_threshold = 50  # 高奖励阈值
#     high_reward_episodes = []  # 记录高奖励的episode数据
#
#     for episode in range(num_episodes):
#         state = env.reset()
#         option = agent.select_option(state)
#         done = False
#         episode_reward = 0
#         episode_data = []  # 记录当前episode的每一步数据
#
#         while not done:
#             action = agent.select_action(state, option)
#             next_state, reward, done, _ = env.step(action)
#             episode_reward += reward
#             episode_data.append((state, option, action, reward, next_state, done))
#
#             # 检查选项终止
#             if random.random() < agent.termination_net(
#                     torch.FloatTensor(state).unsqueeze(0)
#             )[0, option].item():
#                 option = agent.select_option(next_state)
#
#             agent.train(state, option, action, reward, next_state, done)
#             state = next_state
#
#         # 记录高奖励的episode
#         if episode_reward > high_reward_threshold:
#             high_reward_episodes.append((episode, episode_reward, episode_data))
#
#         total_rewards.append(episode_reward)
#         if episode % 100 == 0:
#             print(f'Episode {episode}: Total Reward: {episode_reward}')
#
#     # 打印高奖励的episode信息
#     print("\nHigh Reward Episodes:")
#     for episode, reward, _ in high_reward_episodes:
#         print(f'Episode {episode}: Total Reward: {reward}')
#
#     # 可视化结果
#     plt.figure(figsize=(12, 6))
#     plt.plot(total_rewards, alpha=0.5, label='Episode Reward')
#     plt.plot(np.convolve(total_rewards, np.ones(100) / 100, mode='valid'),
#              label='Moving Average (100)')
#     plt.title("Training Progress")
#     plt.xlabel("Episode")
#     plt.ylabel("Total Reward")
#     plt.legend()
#     plt.grid(True)
#     plt.show()
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 使用用户提供的奖励数据
rewards = [
    17.856488415519685, 23.592732528104204, 60.59705296781374, 1.6772201581316781,
    52.73459624505915, 70.61444422188487, 66.45680706587942, 61.726885334362855,
    2.0236891010848037, 35.864179702484456, 20.48978248938494, 37.59306140047294,
    1.0950048810272373, 47.31692938886849, 78.60245450655904, 80.30164670873421,
    32.161886203086496, 26.506212924953118, 4.410518357258589, 18.061905069280527,
    52.15609681982183, 188.69873403730224, 18.351737687606537, 306.03322803779946,
    36.35431215960423, 14.262564151171985, 73.45444199212592, 114.76402297375195,
    84.73743103864824, 2.314583360305986, 97.61140647398787, 18.500248979716325,
    232.69669029721854, 48.08323598276381, 13.41910382509543, 10.816882595922088,
    31.196264975237874, 55.35085090596483, 49.350553964926746, 5.14263506030196,
    72.71157481534668, 77.2769546008099, 52.39436192063457, 36.95819173681795,
    0.5340266381363767, 8.338576303048551, 61.42231564347402, 37.497815330313074,
    83.80148155159296, 21.72906063045698, 36.76579234196785, 38.43185402555706,
    47.46807280602026, 219.77614006792695, 5.183346557967745, 204.4008422288994,
    97.03176642731185, 3.6000836988058214, 114.2892380431292, 83.72630158872802,
    15.899699295010548, 55.060887557076455, 43.97260085612827, 36.89380555621335,
    33.19466089341312, 5.89243960182035, 21.89567761087147, 16.219712905576397,
    51.2672654687415, 26.141390021205027, 9.91826669306866, 5.520801053705497,
    43.67704364286657, 0.3268848408901137, 6.689677687617311, 9.342659650025304,
    10.68476506708825, 4.7885045037135, 24.276819933246415, 17.242249937822567,
    45.13232906830726, 23.086812659181653, 200.18566526680115, 13.016484774387662,
    42.264071465725976, 38.79178570367267, 13.93366958271369, 48.82998140142697,
    74.45327919058178, 2.851235303511391, 21.279777785062404, 14.514162772160258,
    50.0864916951566, 62.86420348556326, 17.061797846493636, 93.65762735241088,
    55.83584141067843, 63.74789568739126, 3.2920015496126376, 6.100100775847972
]

# 计算移动平均
window_size = 100
moving_average = []
for i in range(len(rewards)):
    start = max(0, i - window_size + 1)
    end = i + 1
    avg = sum(rewards[start:end]) / len(rewards[start:end])
    moving_average.append(avg)

# 创建高级可视化图
plt.figure(figsize=(14, 8))
sns.set_theme(style="whitegrid")

# 绘制奖励值折线图
plt.subplot(2, 2, 1)
plt.plot(rewards, color='blue', alpha=0.6, label='Reward')
plt.title('Reward Trend')
plt.xlabel('Episode')
plt.ylabel('Reward')
plt.legend()

# 绘制移动平均线
plt.subplot(2, 2, 2)
plt.plot(moving_average, color='red', label=f'Moving Average (window={window_size})')
plt.title('Moving Average of Rewards')
plt.xlabel('Episode')
plt.ylabel('Average Reward')
plt.legend()

# 绘制奖励值分布直方图
plt.subplot(2, 2, 3)
sns.histplot(rewards, kde=True, color='green')
plt.title('Reward Distribution')
plt.xlabel('Reward')
plt.ylabel('Frequency')

# 绘制奖励值热力图
plt.subplot(2, 2, 4)
reward_matrix = np.array(rewards).reshape(-1, 1)
sns.heatmap(reward_matrix, cmap='viridis', cbar=True)
plt.title('Reward Heatmap')
plt.xlabel('Episode')
plt.ylabel('Reward')

plt.tight_layout()
plt.show()