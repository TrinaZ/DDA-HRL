# # # # # hrl_agent.py
# # # # import numpy as np
# # # #
# # # #
# # # # class HierarchicalAgent:
# # # #     def __init__(self, env):
# # # #         self.env = env
# # # #         # 将 env 传递给策略类的构造函数
# # # #         self.high_level_policy = HighLevelPolicy(env)
# # # #         self.low_level_policy = LowLevelPolicy(env)
# # # #
# # # #
# # # # class HighLevelPolicy:
# # # #     def __init__(self, env):
# # # #         self.env = env  # 保存对环境的引用
# # # #
# # # #     def __call__(self, state):
# # # #         # 高层策略：选择一个子目标（即下一个要调度的任务）
# # # #         task_queue = state['task_queue']
# # # #         if not task_queue:
# # # #             return None  # 如果没有任务可用，返回None
# # # #
# # # #         # 简单的高层策略：选择优先级最高的任务
# # # #         candidate_tasks = [task for task in self.env.task_queue if task.id in task_queue]
# # # #         candidate_tasks.sort(key=lambda task: task.priority, reverse=True)
# # # #         return candidate_tasks[0] if candidate_tasks else None
# # # #
# # # #     def get_value(self, state, subgoal):
# # # #         # 高层策略的价值函数（可以根据任务优先级、预计执行时间等因素计算）
# # # #         task = next((t for t in state['task_queue'] if t.id == subgoal), None)
# # # #         if task:
# # # #             return task.priority / task.duration  # 优先级越高，执行时间越短，价值越高
# # # #         return 0
# # # #
# # # #
# # # # class LowLevelPolicy:
# # # #     def __init__(self, env):
# # # #         self.env = env  # 保存对环境的引用
# # # #
# # # #     def __call__(self, state, subgoal):
# # # #         # 低层策略：选择具体的动作（即将任务分配给哪个资源）
# # # #         available_resources = [i for i, resource in enumerate(self.env.resources) if
# # # #                                resource.available >= subgoal.resources_required['cpu']]
# # # #
# # # #         if available_resources:
# # # #             # 简单的低层策略：选择第一个可用的资源
# # # #             return (subgoal.id, available_resources[0])
# # # #         else:
# # # #             # 如果没有可用资源，选择空闲动作
# # # #             return 'idle'
# # # #
# # # #     def get_value(self, state, action):
# # # #         # 低层策略的价值函数（可以根据资源利用率、等待时间等因素计算）
# # # #         task_id, resource_index = action
# # # #         task = next((t for t in state['task_queue'] if t.id == task_id), None)
# # # #         if task:
# # # #             resource = state['resources'][f'resource_{resource_index}']
# # # #             return resource / task.duration  # 资源利用率越高，执行时间越短，价值越高
# # # #         return 0
# # # # hrl_agent.py
# # # import numpy as np
# # # import torch
# # # import torch.nn as nn
# # # import torch.optim as optim
# # # from torch.distributions import Categorical
# # # import random
# # #
# # # class HierarchicalAgent:
# # #     def __init__(self, env, high_level_policy, low_level_policy):
# # #         self.env = env
# # #         self.high_level_policy = high_level_policy
# # #         self.low_level_policy = low_level_policy
# # #
# # #     def act(self, state):
# # #         # 高层策略选择多个子目标（即多个要调度的任务）
# # #         subgoals = self.high_level_policy(state)
# # #
# # #         actions = []
# # #         for subgoal in subgoals:
# # #             if subgoal is None:
# # #                 actions.append('idle')
# # #             else:
# # #                 # 低层策略选择具体的动作（即将任务分配给哪个资源）
# # #                 action = self.low_level_policy(state, subgoal)
# # #                 actions.append(action)
# # #
# # #         return actions
# # #
# # # class HighLevelPolicy(nn.Module):
# # #     def __init__(self, input_dim, hidden_dim, output_dim):
# # #         super(HighLevelPolicy, self).__init__()
# # #         self.fc1 = nn.Linear(input_dim, hidden_dim)
# # #         self.fc2 = nn.Linear(hidden_dim, output_dim)
# # #         self.softmax = nn.Softmax(dim=1)
# # #
# # #     def forward(self, x):
# # #         x = torch.relu(self.fc1(x))
# # #         x = self.fc2(x)
# # #         return self.softmax(x)
# # #
# # #     def select_subgoals(self, state):
# # #         # 使用PPO算法选择多个子目标
# # #         task_ids = state['task_queue']
# # #         if not task_ids:
# # #             return [None]
# # #
# # #         # 构造输入特征
# # #         input_features = torch.tensor([state['resources'][f'resource_{i}'] for i in range(len(self.env.resources))], dtype=torch.float32).unsqueeze(0)
# # #         input_features = torch.cat([input_features] * len(task_ids))
# # #
# # #         # 获取概率分布
# # #         probs = self.forward(input_features)
# # #         dist = Categorical(probs)
# # #
# # #         # 选择多个任务
# # #         selected_indices = dist.sample((min(len(task_ids), 3),))  # 最多选择3个任务
# # #         selected_task_ids = [task_ids[i] for i in selected_indices]
# # #
# # #         # 返回对应的Task对象
# # #         subgoals = [next((t for t in self.env.task_queue if t.id == task_id), None) for task_id in selected_task_ids]
# # #         return subgoals
# # #
# # # class LowLevelPolicy(nn.Module):
# # #     def __init__(self, input_dim, hidden_dim, output_dim):
# # #         super(LowLevelPolicy, self).__init__()
# # #         self.fc1 = nn.Linear(input_dim, hidden_dim)
# # #         self.fc2 = nn.Linear(hidden_dim, output_dim)
# # #         self.softmax = nn.Softmax(dim=1)
# # #
# # #     def forward(self, x):
# # #         x = torch.relu(self.fc1(x))
# # #         x = self.fc2(x)
# # #         return self.softmax(x)
# # #
# # #     def select_action(self, state, subgoal):
# # #         # 使用DQN算法选择具体的动作
# # #         if subgoal is None:
# # #             return 'idle'
# # #
# # #         # 构造输入特征
# # #         input_features = torch.tensor([state['resources'][f'resource_{i}'] for i in range(len(self.env.resources))], dtype=torch.float32).unsqueeze(0)
# # #
# # #         # 获取Q值
# # #         q_values = self.forward(input_features)
# # #
# # #         # 选择可用资源
# # #         available_resources = [i for i, resource in enumerate(self.env.resources) if resource.available >= subgoal.resources_required['cpu']]
# # #         if available_resources:
# # #             # 选择Q值最高的资源
# # #             max_q_value, max_index = torch.max(q_values[0, available_resources], dim=0)
# # #             selected_resource = available_resources[max_index.item()]
# # #             return (subgoal.id, selected_resource)
# # #         else:
# # #             return 'idle'
# # # hrl_agent.py
# # import numpy as np
# # import torch
# # import torch.nn as nn
# # import torch.optim as optim
# # from torch.distributions import Categorical
# # import random
# #
# # class HierarchicalAgent:
# #     def __init__(self, env, high_level_policy, low_level_policy):
# #         self.env = env
# #         self.high_level_policy = high_level_policy
# #         self.low_level_policy = low_level_policy
# #
# #     def act(self, state):
# #         # 高层策略选择多个子目标（即多个要调度的任务）
# #         subgoals = self.high_level_policy(state)
# #
# #         actions = []
# #         for subgoal in subgoals:
# #             if subgoal is None:
# #                 actions.append('idle')
# #             else:
# #                 # 低层策略选择具体的动作（即将任务分配给哪个资源）
# #                 action = self.low_level_policy(state, subgoal)
# #                 actions.append(action)
# #
# #         return actions
# #
# # class HighLevelPolicy(nn.Module):
# #     def __init__(self, input_dim, hidden_dim, output_dim):
# #         super(HighLevelPolicy, self).__init__()
# #         self.fc1 = nn.Linear(input_dim, hidden_dim)
# #         self.fc2 = nn.Linear(hidden_dim, output_dim)
# #         self.softmax = nn.Softmax(dim=1)
# #
# #     def forward(self, x):
# #         x = torch.relu(self.fc1(x))
# #         x = self.fc2(x)
# #         return self.softmax(x)
# #
# #     def select_subgoals(self, state):
# #         # 使用PPO算法选择多个子目标
# #         task_ids = state['task_queue']
# #         if not task_ids:
# #             return [None]
# #
# #         # 构造输入特征
# #         input_features = torch.tensor([state['resources'][f'resource_{i}'] for i in range(len(self.env.resources))], dtype=torch.float32).unsqueeze(0)
# #         input_features = torch.cat([input_features] * len(task_ids))
# #
# #         # 获取概率分布
# #         probs = self.forward(input_features)
# #         dist = Categorical(probs)
# #
# #         # 选择多个任务
# #         selected_indices = dist.sample((min(len(task_ids), 3),))  # 最多选择3个任务
# #         selected_task_ids = [task_ids[i] for i in selected_indices]
# #
# #         # 返回对应的Task对象
# #         subgoals = [next((t for t in self.env.task_queue if t.id == task_id), None) for task_id in selected_task_ids]
# #         return subgoals
# #
# # class LowLevelPolicy(nn.Module):
# #     def __init__(self, input_dim, hidden_dim, output_dim):
# #         super(LowLevelPolicy, self).__init__()
# #         self.fc1 = nn.Linear(input_dim, hidden_dim)
# #         self.fc2 = nn.Linear(hidden_dim, output_dim)
# #         self.softmax = nn.Softmax(dim=1)
# #
# #     def forward(self, x):
# #         x = torch.relu(self.fc1(x))
# #         x = self.fc2(x)
# #         return self.softmax(x)
# #
# #     def select_action(self, state, subgoal):
# #         # 使用DQN算法选择具体的动作
# #         if subgoal is None:
# #             return 'idle'
# #
# #         # 构造输入特征
# #         input_features = torch.tensor([state['resources'][f'resource_{i}'] for i in range(len(self.env.resources))], dtype=torch.float32).unsqueeze(0)
# #
# #         # 获取Q值
# #         q_values = self.forward(input_features)
# #
# #         # 选择可用资源
# #         available_resources = [i for i, resource in enumerate(self.env.resources) if resource.available >= subgoal.resources_required['cpu']]
# #         if available_resources:
# #             # 选择Q值最高的资源
# #             max_q_value, max_index = torch.max(q_values[0, available_resources], dim=0)
# #             selected_resource = available_resources[max_index.item()]
# #             return (subgoal.id, selected_resource)
# #         else:
# #             return 'idle'
# # hrl_agent.py
# import torch
# import torch.nn as nn
# import numpy as np
#
#
# class HighLevelPolicy(nn.Module):
#     def __init__(self, input_dim, hidden_dim, output_dim):
#         super(HighLevelPolicy, self).__init__()
#         self.fc1 = nn.Linear(input_dim, hidden_dim)
#         self.fc2 = nn.Linear(hidden_dim, hidden_dim)
#         self.fc3 = nn.Linear(hidden_dim, output_dim)
#         self.relu = nn.ReLU()
#
#     def forward(self, x):
#         x = self.relu(self.fc1(x))
#         x = self.relu(self.fc2(x))
#         x = self.fc3(x)
#         return x
#
#     def select_subgoals(self, state):
#         # 提取资源状态作为输入特征
#         input_features = torch.tensor([state['resources'][f'resource_{i}'] for i in range(len(state['resources']))],
#                                       dtype=torch.float32).unsqueeze(0)
#
#         # 前向传播，选择子目标
#         with torch.no_grad():
#             subgoal_logits = self.forward(input_features)
#             subgoal_probs = torch.softmax(subgoal_logits, dim=1)
#             subgoal = torch.argmax(subgoal_probs, dim=1).item()
#
#         return [subgoal]  # 返回一个子目标列表
#
#
# class LowLevelPolicy(nn.Module):
#     def __init__(self, input_dim, hidden_dim, output_dim):
#         super(LowLevelPolicy, self).__init__()
#         self.fc1 = nn.Linear(input_dim, hidden_dim)
#         self.fc2 = nn.Linear(hidden_dim, hidden_dim)
#         self.fc3 = nn.Linear(hidden_dim, output_dim)
#         self.relu = nn.ReLU()
#
#     def forward(self, x):
#         x = self.relu(self.fc1(x))
#         x = self.relu(self.fc2(x))
#         x = self.fc3(x)
#         return x
#
#     def act(self, state):
#         # 提取资源状态作为输入特征
#         input_features = torch.tensor([state['resources'][f'resource_{i}'] for i in range(len(state['resources']))],
#                                       dtype=torch.float32).unsqueeze(0)
#
#         # 前向传播，选择动作
#         with torch.no_grad():
#             action_logits = self.forward(input_features)
#             action_probs = torch.softmax(action_logits, dim=1)
#             action = torch.argmax(action_probs, dim=1).item()
#
#         # 返回动作
#         if action < len(state['resources']):
#             return [(action, f'resource_{action}')]
#         else:
#             return ['idle']
#
#
# class HierarchicalAgent:
#     def __init__(self, env, high_level_policy, low_level_policy):
#         self.env = env
#         self.high_level_policy = high_level_policy
#         self.low_level_policy = low_level_policy
#
#     def act(self, state):
#         # 高层策略选择子目标
#         subgoals = self.high_level_policy.select_subgoals(state)
#
#         # 低层策略根据子目标选择动作
#         actions = []
#         for subgoal in subgoals:
#             action = self.low_level_policy.act(state)
#             actions.extend(action)
#
#         return actions
# hrl_agent.py
import torch
import torch.nn as nn
import torch.nn.init as init


class HighLevelPolicy(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(HighLevelPolicy, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, output_dim)
        self.relu = nn.ReLU()

        # 初始化权重
        init.xavier_uniform_(self.fc1.weight)
        init.xavier_uniform_(self.fc2.weight)
        init.xavier_uniform_(self.fc3.weight)

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x

    def select_subgoals(self, state_features):
        # 前向传播，选择子目标
        with torch.no_grad():
            subgoal_logits = self.forward(state_features)
            subgoal_probs = torch.softmax(subgoal_logits, dim=1)
            subgoal = torch.argmax(subgoal_probs, dim=1).item()

        return [subgoal]


class LowLevelPolicy(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(LowLevelPolicy, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, output_dim)
        self.relu = nn.ReLU()

        # 初始化权重
        init.xavier_uniform_(self.fc1.weight)
        init.xavier_uniform_(self.fc2.weight)
        init.xavier_uniform_(self.fc3.weight)

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x

    def act(self, state_features):
        # 前向传播，选择动作
        with torch.no_grad():
            action_logits = self.forward(state_features)
            action_probs = torch.softmax(action_logits, dim=1)
            action = torch.argmax(action_probs, dim=1).item()

        # 返回动作索引
        if action < len(state_features[0]):
            return [action]  # 返回整数列表
        else:
            return [-1]  # 使用 -1 表示空闲动作


class HierarchicalAgent:
    def __init__(self, env, high_level_policy, low_level_policy):
        self.env = env
        self.high_level_policy = high_level_policy
        self.low_level_policy = low_level_policy

    def extract_state_features(self, state):
        """从状态字典中提取数值特征"""
        resources = [state['resources'][f'resource_{i}'] for i in range(len(state['resources']))]
        return torch.tensor(resources, dtype=torch.float32).unsqueeze(0)  # 确保返回的是二维张量

    def act(self, state):
        # 提取状态特征
        state_features = self.extract_state_features(state)

        # 高层策略选择子目标
        subgoals = self.high_level_policy.select_subgoals(state_features)

        # 低层策略根据子目标选择动作
        actions = []
        for subgoal in subgoals:
            action = self.low_level_policy.act(state_features)  # 传递状态特征，而不是整个状态字典
            actions.extend(action)

        return actions

###
import numpy as np
import torch
import torch.nn as nn
from .core import Actor, Critic, BaseAgent
from rl.utils import net_utils


class DistCritic(nn.Module):
    """距离评论家，用于时序距离估计"""

    def __init__(self, env_params, args, hierarchy):
        super().__init__()
        self._dist_func = Critic(env_params, args, hierarchy)
        self.args = args
        self.gamma = args.gamma

    def forward(self, pi_inputs, actions):
        dist = self._dist_func(pi_inputs, actions)
        log_gamma = np.log(self.gamma)
        return - (1 - torch.exp(dist * log_gamma)) / (1 - self.gamma)

    def get_dist(self, pi_inputs, actions):
        """获取状态之间的距离估计"""
        dist = self._dist_func(pi_inputs, actions)
        if self.args.q_offset:
            dist += 1.0
        return dist


class DistReverseCritic(nn.Module):
    """反向距离评论家"""

    def __init__(self, env_params, args, hierarchy):
        super().__init__()
        self._q_func = Critic(env_params, args, hierarchy)
        self.args = args
        self.gamma = args.gamma

    def forward(self, pi_inputs, actions):
        q_value = self._q_func(pi_inputs, actions)
        return q_value

    def get_dist(self, pi_inputs, actions):
        """通过Q值反推距离"""
        q_value = self._q_func(pi_inputs, actions)
        q_value = torch.clamp(q_value, min=1. / (self.gamma - 1.) + 1)
        log_gamma = np.log(self.gamma)
        dist = torch.log(1. + q_value * (1. - self.gamma)) / log_gamma
        if self.args.q_offset:
            dist += 1.0
        return dist


class LowAgent(BaseAgent):
    """低层调度智能体 - 负责具体资源分配"""

    def __init__(self, env_params, args, name='low_agent'):
        super().__init__(env_params, args, name=name)

        # 行动者网络
        self.actor = Actor(env_params, args, hierarchy='low')

        # 选择距离函数类型
        critic_func = DistCritic
        if args.use_reverse_dist_func:
            critic_func = DistReverseCritic

        # 评论家网络（SQGC架构：分离的Q网络）
        self.critic1 = critic_func(env_params, args, hierarchy='low')  # 用于训练
        self.critic2 = critic_func(env_params, args, hierarchy='low')
        self.critic1_g = critic_func(env_params, args, hierarchy='low')  # 用于图构建
        self.critic2_g = critic_func(env_params, args, hierarchy='low')

        # 目标网络
        self.actor_targ = Actor(env_params, args, hierarchy='low')
        self.critic1_targ = critic_func(env_params, args, hierarchy='low')
        self.critic2_targ = critic_func(env_params, args, hierarchy='low')
        self.critic1_targ_g = critic_func(env_params, args, hierarchy='low')
        self.critic2_targ_g = critic_func(env_params, args, hierarchy='low')

        # 初始化目标网络
        self.actor_targ.load_state_dict(self.actor.state_dict())
        self.critic1_targ.load_state_dict(self.critic1.state_dict())
        self.critic2_targ.load_state_dict(self.critic2.state_dict())
        self.critic1_targ_g.load_state_dict(self.critic1_g.state_dict())
        self.critic2_targ_g.load_state_dict(self.critic2_g.state_dict())

        # 冻结目标网络梯度
        net_utils.set_requires_grad(self.actor_targ, allow_grad=False)
        net_utils.set_requires_grad(self.critic1_targ, allow_grad=False)
        net_utils.set_requires_grad(self.critic2_targ, allow_grad=False)
        net_utils.set_requires_grad(self.critic1_targ_g, allow_grad=False)
        net_utils.set_requires_grad(self.critic2_targ_g, allow_grad=False)

        if self.args.cuda:
            self.cuda()

    def cuda(self):
        """将网络移到GPU"""
        device = torch.device(f"cuda:{self.args.cuda_num}")
        self.actor.to(device)
        self.critic1.to(device)
        self.critic2.to(device)
        self.critic1_g.to(device)
        self.critic2_g.to(device)
        self.actor_targ.to(device)
        self.critic1_targ.to(device)
        self.critic2_targ.to(device)
        self.critic1_targ_g.to(device)
        self.critic2_targ_g.to(device)

    @staticmethod
    def _concat(x, y):
        """拼接两个数组"""
        assert type(x) == type(y)
        if type(x) == np.ndarray:
            return np.concatenate([x, y], axis=-1)
        else:
            return torch.cat([x, y], dim=-1)

    def _preprocess_inputs(self, obs, goal):
        """预处理输入数据"""
        obs = self.to_2d(obs)
        goal = self.to_2d(goal)
        return obs, goal

    def _process_inputs_critic(self, obs, goal):
        """处理评论家网络输入"""
        return self.to_tensor(self._concat(obs, goal))

    def _process_inputs_actor(self, obs, goal):
        """处理行动者网络输入"""
        # 基因调度中使用绝对目标（而非相对目标）
        if self.args.absolute_goal:
            relative_goal = goal[:, :self.env_params['subgoal_dim']]
        else:
            # 计算相对目标（当前状态到目标的差值）
            relative_goal = goal[:, :self.env_params['subgoal_dim']] - obs[:, :self.env_params['subgoal_dim']]
        return self.to_tensor(self._concat(obs, relative_goal))

    def get_actions(self, obs, goal, eval_mode=False):
        """获取调度动作"""
        obs, goal = self._preprocess_inputs(obs, goal)
        inputs = self._process_inputs_actor(obs, goal)

        with torch.no_grad():
            actions = self.actor(inputs)
            if not eval_mode:
                # 训练时添加探索噪声
                actions += self.args.noise_eps * self.action_max * torch.randn_like(actions)
                actions = torch.clamp(actions, -self.action_max, self.action_max)

            actions = actions.cpu().numpy().squeeze()
        return actions

    def get_pis(self, obs, goal, pi_target=False):
        """获取策略输出"""
        obs, goal = self._preprocess_inputs(obs, goal)
        inputs = self._process_inputs_actor(obs, goal)
        a_net = self.actor_targ if pi_target else self.actor
        pis = a_net(inputs)
        return pis

    def get_qs(self, obs, goal, actions, q_target=False, net=0):
        """获取Q值（用于训练）"""
        obs, goal = self._preprocess_inputs(obs, goal)
        inputs = self._process_inputs_critic(obs, goal)
        actions = self.to_tensor(actions)

        if net == 1:
            q_net = self.critic1_targ if q_target else self.critic1
            qs = q_net(inputs, actions)
        elif net == 2:
            q_net = self.critic2_targ if q_target else self.critic2
            qs = q_net(inputs, actions)
        else:
            q_net1 = self.critic1_targ if q_target else self.critic1
            q_net2 = self.critic2_targ if q_target else self.critic2
            qs1 = q_net1(inputs, actions)
            qs2 = q_net2(inputs, actions)
            qs = torch.minimum(qs1, qs2)
        return qs

    def get_qs_g(self, obs, goal, actions, q_target=False, net=0):
        """获取Q值（用于图构建）"""
        obs, goal = self._preprocess_inputs(obs, goal)
        inputs = self._process_inputs_critic(obs, goal)
        actions = self.to_tensor(actions)

        if net == 1:
            q_net = self.critic1_targ_g if q_target else self.critic1_g
            qs = q_net(inputs, actions)
        elif net == 2:
            q_net = self.critic2_targ_g if q_target else self.critic2_g
            qs = q_net(inputs, actions)
        else:
            q_net1 = self.critic1_targ_g if q_target else self.critic1_g
            q_net2 = self.critic2_targ_g if q_target else self.critic2_g
            qs1 = q_net1(inputs, actions)
            qs2 = q_net2(inputs, actions)
            qs = torch.minimum(qs1, qs2)
        return qs

    def forward(self, obs, goal, q_target=False, pi_target=False):
        """前向传播"""
        obs, goal = self._preprocess_inputs(obs, goal)
        inputs_c = self._process_inputs_critic(obs, goal)
        inputs_a = self._process_inputs_actor(obs, goal)

        q_net1 = self.critic1_targ if q_target else self.critic1
        q_net2 = self.critic2_targ if q_target else self.critic2
        a_net = self.actor_targ if pi_target else self.actor

        pis = a_net(inputs_a)
        qs1 = q_net1(inputs_c, pis)
        qs2 = q_net2(inputs_c, pis)
        qs = torch.minimum(qs1, qs2)

        return qs, pis

    def target_update(self):
        """更新目标网络"""
        net_utils.target_soft_update(self.actor, self.actor_targ, self.args.polyak)
        net_utils.target_soft_update(self.critic1, self.critic1_targ, self.args.polyak)
        net_utils.target_soft_update(self.critic2, self.critic2_targ, self.args.polyak)
        net_utils.target_soft_update(self.critic1_g, self.critic1_targ_g, self.args.polyak)
        net_utils.target_soft_update(self.critic2_g, self.critic2_targ_g, self.args.polyak)

    def state_dict(self):
        """获取网络状态字典"""
        return {
            'actor': self.actor.state_dict(),
            'actor_targ': self.actor_targ.state_dict(),
            'critic1': self.critic1.state_dict(),
            'critic1_targ': self.critic1_targ.state_dict(),
            'critic2': self.critic2.state_dict(),
            'critic2_targ': self.critic2_targ.state_dict(),
            'critic1_g': self.critic1_g.state_dict(),
            'critic1_targ_g': self.critic1_targ_g.state_dict(),
            'critic2_g': self.critic2_g.state_dict(),
            'critic2_targ_g': self.critic2_targ_g.state_dict()
        }

    def load_state_dict(self, state_dict):
        """加载网络状态字典"""
        self.actor.load_state_dict(state_dict['actor'])
        self.actor_targ.load_state_dict(state_dict['actor_targ'])
        self.critic1.load_state_dict(state_dict['critic1'])
        self.critic1_targ.load_state_dict(state_dict['critic1_targ'])
        self.critic2.load_state_dict(state_dict['critic2'])
        self.critic2_targ.load_state_dict(state_dict['critic2_targ'])
        self.critic1_g.load_state_dict(state_dict['critic1_g'])
        self.critic1_targ_g.load_state_dict(state_dict['critic1_targ_g'])
        self.critic2_g.load_state_dict(state_dict['critic2_g'])
        self.critic2_targ_g.load_state_dict(state_dict['critic2_targ_g'])


class HighAgent(BaseAgent):
    """高层调度智能体 - 负责制定子目标"""

    def __init__(self, env_params, args, name='high_agent'):
        super().__init__(env_params, args, name=name)

        # 行动者网络
        self.actor = Actor(env_params, args, hierarchy='high')

        # 选择距离函数类型
        critic_func = DistCritic
        if args.use_reverse_dist_func:
            critic_func = DistReverseCritic

        # 评论家网络
        self.critic1 = critic_func(env_params, args, hierarchy='high')
        self.critic2 = critic_func(env_params, args, hierarchy='high')

        # 目标网络
        self.actor_targ = Actor(env_params, args, hierarchy='high')
        self.critic1_targ = critic_func(env_params, args, hierarchy='high')
        self.critic2_targ = critic_func(env_params, args, hierarchy='high')

        # 初始化目标网络
        self.actor_targ.load_state_dict(self.actor.state_dict())
        self.critic1_targ.load_state_dict(self.critic1.state_dict())
        self.critic2_targ.load_state_dict(self.critic2.state_dict())

        # 冻结目标网络梯度
        net_utils.set_requires_grad(self.actor_targ, allow_grad=False)
        net_utils.set_requires_grad(self.critic1_targ, allow_grad=False)
        net_utils.set_requires_grad(self.critic2_targ, allow_grad=False)

        if self.args.cuda:
            self.cuda()

    def cuda(self):
        """将网络移到GPU"""
        device = torch.device(f"cuda:{self.args.cuda_num}")
        self.actor.to(device)
        self.critic1.to(device)
        self.critic2.to(device)
        self.actor_targ.to(device)
        self.critic1_targ.to(device)
        self.critic2_targ.to(device)

    @staticmethod
    def _concat(x, y):
        """拼接两个数组"""
        assert type(x) == type(y)
        if type(x) == np.ndarray:
            return np.concatenate([x, y], axis=-1)
        else:
            return torch.cat([x, y], dim=-1)

    def _preprocess_inputs(self, obs, goal):
        """预处理输入数据"""
        obs = self.to_2d(obs)
        goal = self.to_2d(goal)
        return obs, goal

    def _process_inputs(self, obs, goal):
        """处理网络输入"""
        return self.to_tensor(self._concat(obs, goal))

    def get_actions(self, obs, goal, eval_mode=False):
        """获取子目标动作"""
        obs, goal = self._preprocess_inputs(obs, goal)
        inputs = self._process_inputs(obs, goal)

        with torch.no_grad():
            actions = self.actor(inputs)
            if not eval_mode:
                # 训练时添加探索噪声
                actions += self.args.noise_eps * self.action_max * torch.randn_like(actions)
                actions = torch.clamp(actions, -self.action_max, self.action_max)

            actions = actions.cpu().numpy().squeeze()
        return actions

    def get_pis(self, obs, goal, pi_target=False):
        """获取策略输出"""
        obs, goal = self._preprocess_inputs(obs, goal)
        inputs = self._process_inputs(obs, goal)
        a_net = self.actor_targ if pi_target else self.actor
        pis = a_net(inputs)
        return pis

    def get_qs(self, obs, goal, actions, q_target=False, net=0):
        """获取Q值"""
        obs, goal = self._preprocess_inputs(obs, goal)
        inputs = self._process_inputs(obs, goal)
        actions = self.to_tensor(actions)

        if net == 1:
            q_net = self.critic1_targ if q_target else self.critic1
            qs = q_net(inputs, actions)
        elif net == 2:
            q_net = self.critic2_targ if q_target else self.critic2
            qs = q_net(inputs, actions)
        else:
            q_net1 = self.critic1_targ if q_target else self.critic1
            q_net2 = self.critic2_targ if q_target else self.critic2
            qs1 = q_net1(inputs, actions)
            qs2 = q_net2(inputs, actions)
            qs = torch.minimum(qs1, qs2)
        return qs

    def forward(self, obs, goal, q_target=False, pi_target=False):
        """前向传播"""
        obs, goal = self._preprocess_inputs(obs, goal)
        inputs = self._process_inputs(obs, goal)

        q_net1 = self.critic1_targ if q_target else self.critic1
        q_net2 = self.critic2_targ if q_target else self.critic2
        a_net = self.actor_targ if pi_target else self.actor

        pis = a_net(inputs)
        qs1 = q_net1(inputs, pis)
        qs2 = q_net2(inputs, pis)
        qs = torch.minimum(qs1, qs2)

        return qs, pis

    def target_update(self):
        """更新目标网络"""
        net_utils.target_soft_update(self.actor, self.actor_targ, self.args.polyak)
        net_utils.target_soft_update(self.critic1, self.critic1_targ, self.args.polyak)
        net_utils.target_soft_update(self.critic2, self.critic2_targ, self.args.polyak)

    def state_dict(self):
        """获取网络状态字典"""
        return {
            'actor': self.actor.state_dict(),
            'actor_targ': self.actor_targ.state_dict(),
            'critic1': self.critic1.state_dict(),
            'critic1_targ': self.critic1_targ.state_dict(),
            'critic2': self.critic2.state_dict(),
            'critic2_targ': self.critic2_targ.state_dict()
        }

    def load_state_dict(self, state_dict):
        """加载网络状态字典"""
        self.actor.load_state_dict(state_dict['actor'])
        self.actor_targ.load_state_dict(state_dict['actor_targ'])
        self.critic1.load_state_dict(state_dict['critic1'])
        self.critic1_targ.load_state_dict(state_dict['critic1_targ'])
        self.critic2.load_state_dict(state_dict['critic2'])
        self.critic2_targ.load_state_dict(state_dict['critic2_targ'])