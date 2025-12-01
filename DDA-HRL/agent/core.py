import torch
import torch.nn as nn
import numpy as np
from rl.utils import net_utils


class BaseAgent:
    """基础智能体类，提供通用功能"""

    def __init__(self, env_params, args, name='base_agent'):
        self.env_params = env_params
        self.args = args
        self.name = name

        # 状态和动作维度
        self.obs_dim = env_params['obs_dim']
        self.goal_dim = env_params['goal_dim']
        self.action_dim = env_params['action_dim']
        self.action_max = env_params['action_max']

    def to_tensor(self, x):
        """将numpy数组转换为tensor"""
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(x).float()
        if self.args.cuda:
            x = x.cuda(device=self.args.cuda_num)
        return x

    def to_2d(self, x):
        """确保输入是二维的"""
        if isinstance(x, np.ndarray):
            if len(x.shape) == 1:
                x = np.expand_dims(x, axis=0)
        elif isinstance(x, torch.Tensor):
            if len(x.shape) == 1:
                x = x.unsqueeze(0)
        return x


class Actor(nn.Module):
    """行动者网络"""

    def __init__(self, env_params, args, hierarchy='low'):
        super(Actor, self).__init__()

        self.hierarchy = hierarchy
        self.args = args

        if hierarchy == 'low':
            # 低层策略：输入为状态+子目标，输出为具体调度动作
            input_dim = env_params['obs_dim'] + env_params['subgoal_dim']
            output_dim = env_params['low_action_dim']
        else:
            # 高层策略：输入为状态+最终目标，输出为子目标
            input_dim = env_params['obs_dim'] + env_params['goal_dim']
            output_dim = env_params['high_action_dim']

        # 网络架构
        self.layers = nn.ModuleList()
        current_dim = input_dim

        for _ in range(args.n_hids):
            self.layers.append(nn.Linear(current_dim, args.hid_size))
            self.layers.append(self._get_activation(args.activ))
            current_dim = args.hid_size

        self.output_layer = nn.Linear(current_dim, output_dim)
        self.tanh = nn.Tanh()

    def _get_activation(self, activ):
        """获取激活函数"""
        if activ == 'relu':
            return nn.ReLU()
        elif activ == 'tanh':
            return nn.Tanh()
        elif activ == 'sigmoid':
            return nn.Sigmoid()
        else:
            return nn.ReLU()

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        x = self.output_layer(x)
        return self.tanh(x) * self.args.action_max


class Critic(nn.Module):
    """评论家网络"""

    def __init__(self, env_params, args, hierarchy='low'):
        super(Critic, self).__init__()

        self.hierarchy = hierarchy
        self.args = args

        if hierarchy == 'low':
            # 低层评论家：输入为状态+子目标+动作
            input_dim = env_params['obs_dim'] + env_params['subgoal_dim'] + env_params['low_action_dim']
        else:
            # 高层评论家：输入为状态+最终目标+子目标动作
            input_dim = env_params['obs_dim'] + env_params['goal_dim'] + env_params['high_action_dim']

        # 网络架构
        self.layers = nn.ModuleList()
        current_dim = input_dim

        for _ in range(args.n_hids):
            self.layers.append(nn.Linear(current_dim, args.hid_size))
            self.layers.append(self._get_activation(args.activ))
            current_dim = args.hid_size

        self.output_layer = nn.Linear(current_dim, 1)

    def _get_activation(self, activ):
        """获取激活函数"""
        if activ == 'relu':
            return nn.ReLU()
        elif activ == 'tanh':
            return nn.Tanh()
        elif activ == 'sigmoid':
            return nn.Sigmoid()
        else:
            return nn.ReLU()

    def forward(self, x, actions):
        # 拼接状态和动作
        x = torch.cat([x, actions], dim=-1)

        for layer in self.layers:
            x = layer(x)
        x = self.output_layer(x)
        return x