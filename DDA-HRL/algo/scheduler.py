import numpy as np
import torch
from envs.gene_scheduling import GeneSchedulingEnv


class GeneScheduler:
    """基因调度器 - 负责智能体与环境的交互接口"""

    def __init__(self, env_params, args):
        self.env = GeneSchedulingEnv(**env_params)
        self.args = args
        self.current_step = 0

    def reset(self):
        """重置环境并返回初始状态"""
        state = self.env.reset()
        self.current_step = 0
        return state

    def step(self, action):
        """执行动作并返回环境反馈"""
        next_state, reward, done, info = self.env.step(action)
        self.current_step += 1
        return next_state, reward, done, info

    def get_state_representation(self, raw_state):
        """将原始状态转换为算法可用的表示"""
        # 状态预处理逻辑
        processed_state = {
            'sample_queue': raw_state['samples'],
            'resource_usage': raw_state['resource_usage'],
            'priority_distribution': raw_state['priority_stats'],
            'efficiency_metrics': self._calculate_efficiency_metrics(raw_state)
        }
        return processed_state

    def get_goal_representation(self, target_goal):
        """将目标转换为算法可用的表示"""
        # 目标预处理逻辑
        if self.args.absolute_goal:
            return target_goal  # 使用绝对目标
        else:
            # 计算相对目标
            current_state = self.env._get_state()
            relative_goal = target_goal - current_state[:self.args.subgoal_dim]
            return relative_goal

    def validate_action(self, action):
        """验证动作的有效性"""
        # 检查资源约束
        if action['resource_allocation'] > self.env.max_resources:
            return False
        # 检查其他业务约束
        return True

    def calculate_reward_components(self, state, action, next_state):
        """计算奖励的各个组成部分"""
        rewards = {
            'completion_reward': self._completion_reward(state, next_state),
            'efficiency_reward': self._efficiency_reward(state, action),
            'fairness_reward': self._fairness_reward(state, next_state),
            'penalty': self._constraint_penalty(action)
        }
        return rewards

    def _completion_reward(self, state, next_state):
        """完成样本的奖励"""
        completed_diff = next_state['completed_samples'] - state['completed_samples']
        return completed_diff * self.args.completion_reward_scale

    def _efficiency_reward(self, state, action):
        """效率奖励（资源利用率）"""
        utilization = state['resource_usage'] / self.env.max_resources
        return utilization * self.args.efficiency_reward_scale

    def _fairness_reward(self, state, next_state):
        """公平性奖励（避免优先级反转）"""
        # 计算各优先级样本的平均等待时间变化
        fairness_score = 0
        for priority in range(self.env.priority_levels):
            waiting_time_reduction = self._get_waiting_reduction(state, next_state, priority)
            fairness_score += waiting_time_reduction * (priority + 1)
        return fairness_score * self.args.fairness_reward_scale

    def _constraint_penalty(self, action):
        """约束违反惩罚"""
        penalty = 0
        if not self.validate_action(action):
            penalty -= self.args.constraint_penalty_scale
        return penalty