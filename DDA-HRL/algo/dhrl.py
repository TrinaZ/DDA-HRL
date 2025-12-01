import torch
import numpy as np
from .scheduler import GeneScheduler
from agent import LowAgent, HighAgent
from .graph import SchedulingGraph


class DHRLAlgorithm:
    """DHRL主算法 - 集成环境接口和智能体"""

    def __init__(self, env_params, args):
        self.args = args
        self.env_params = env_params

        # 初始化组件
        self.scheduler = GeneScheduler(env_params, args)
        self.low_agent = LowAgent(env_params, args)
        self.high_agent = HighAgent(env_params, args)
        self.graph = SchedulingGraph(env_params, args)

        # 训练状态
        self.episode_count = 0
        self.total_steps = 0

    def run_episode(self, eval_mode=False):
        """运行一个完整的调度周期"""
        state = self.scheduler.reset()
        episode_reward = 0
        episode_info = {}

        for step in range(self.args.max_steps):
            # 高层策略决策（定期制定子目标）
            if step % self.args.subgoal_freq == 0:
                subgoal = self._high_level_decision(state, eval_mode)
                waypoints = self.graph.find_path(state, subgoal)
                current_waypoint_index = 0

            # 低层策略执行（执行具体调度）
            action = self._low_level_decision(state, waypoints[current_waypoint_index], eval_mode)

            # 与环境交互
            next_state, reward, done, info = self.scheduler.step(action)
            episode_reward += reward

            # 存储经验（训练模式）
            if not eval_mode:
                self._store_experience(state, action, reward, next_state, done)

            # 更新状态
            state = next_state

            # 检查是否到达路点
            if self._reached_waypoint(state, waypoints[current_waypoint_index]):
                current_waypoint_index += 1
                if current_waypoint_index >= len(waypoints):
                    break

            if done:
                break

        # 更新智能体（训练模式）
        if not eval_mode:
            self._update_agents()
            self.episode_count += 1

        return episode_reward, episode_info

    def _high_level_decision(self, state, eval_mode=False):
        """高层决策：制定子目标"""
        # 获取状态的高层表示
        high_state = self._get_high_level_state(state)
        final_goal = self._get_final_goal()

        # 高层智能体决策
        subgoal = self.high_agent.get_actions(high_state, final_goal, eval_mode=eval_mode)

        return subgoal

    def _low_level_decision(self, state, waypoint, eval_mode=False):
        """低层决策：执行具体调度"""
        # 获取状态的低层表示
        low_state = self._get_low_level_state(state)

        # 低层智能体决策
        action = self.low_agent.get_actions(low_state, waypoint, eval_mode=eval_mode)

        return action

    def _get_high_level_state(self, raw_state):
        """获取高层策略的状态表示"""
        processed_state = self.scheduler.get_state_representation(raw_state)

        # 高层状态关注宏观指标
        high_state = np.concatenate([
            [processed_state['sample_queue']],
            [processed_state['resource_usage']],
            processed_state['priority_distribution'],
            processed_state['efficiency_metrics']
        ])

        return high_state

    def _get_low_level_state(self, raw_state):
        """获取低层策略的状态表示"""
        processed_state = self.scheduler.get_state_representation(raw_state)

        # 低层状态关注具体调度细节
        low_state = np.concatenate([
            processed_state['sample_queue']['details'],
            [processed_state['resource_usage']],
            processed_state['efficiency_metrics']['detailed']
        ])

        return low_state

    def _store_experience(self, state, action, reward, next_state, done):
        """存储经验到回放缓冲区"""
        # 高层经验
        high_experience = {
            'state': self._get_high_level_state(state),
            'action': self._get_high_level_action(action),
            'reward': reward,
            'next_state': self._get_high_level_state(next_state),
            'done': done
        }

        # 低层经验
        low_experience = {
            'state': self._get_low_level_state(state),
            'action': action,
            'reward': reward,
            'next_state': self._get_low_level_state(next_state),
            'done': done
        }

        # 存储到相应的回放缓冲区
        self.high_replay_buffer.add(high_experience)
        self.low_replay_buffer.add(low_experience)