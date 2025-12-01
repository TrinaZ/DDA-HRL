import numpy as np
import time
from enum import Enum
import random
from collections import defaultdict, deque
import threading
import json
import os
from typing import Dict, List, Set, Tuple, Optional


# 任务状态枚举
class TaskStatus(Enum):
    PENDING = 0
    READY = 1
    RUNNING = 2
    COMPLETED = 3
    FAILED = 4


# 资源类型枚举
class ResourceType(Enum):
    CPU = "CPU"
    GPU = "GPU"
    MEM = "MEM"
    STORAGE = "STORAGE"
    NETWORK = "NETWORK"


# 任务类定义
class Task:
    def __init__(self, task_id: int, task_type: str,
                 dependencies: Set[int] = None,
                 resources: Dict[ResourceType, float] = None,
                 estimated_duration: float = 1.0,
                 priority: int = 1):
        """
        初始化任务对象

        参数:
            task_id: 唯一任务标识符
            task_type: 任务类型 (e.g., "Alignment", "VariantCalling")
            dependencies: 前置任务ID集合
            resources: 资源需求字典
            estimated_duration: 预估执行时间（单位：秒）
            priority: 任务优先级（1-10，越高越优先）
        """
        self.id = task_id
        self.type = task_type
        self.dependencies = dependencies if dependencies is not None else set()
        self.resources = resources if resources is not None else {
            ResourceType.CPU: 1.0,
            ResourceType.MEM: 4.0
        }
        self.estimated_duration = estimated_duration
        self.actual_duration = 0.0
        self.priority = priority
        self.status = TaskStatus.PENDING
        self.children = set()  # 后续任务
        self.start_time = None
        self.end_time = None

    def add_dependency(self, dep_task_id: int):
        """添加任务依赖"""
        self.dependencies.add(dep_task_id)

    def add_child(self, child_task_id: int):
        """添加后续任务"""
        self.children.add(child_task_id)

    def __repr__(self):
        return f"Task(id={self.id}, type={self.type}, status={self.status.name}, deps={self.dependencies})"


# 分层强化学习调度环境
class HRL_SchedulingEnv:
    def __init__(self,
                 resource_limits: Dict[ResourceType, float] = None,
                 max_parallel_tasks: int = 8,
                 time_step: float = 0.1,
                 reward_config: Dict = None):
        """
        初始化调度环境

        参数:
            resource_limits: 资源限制字典
            max_parallel_tasks: 最大并行任务数
            time_step: 模拟时间步长（秒）
            reward_config: 奖励函数配置
        """
        # 初始化资源限制
        self.resource_limits = resource_limits if resource_limits else {
            ResourceType.CPU: 32.0,
            ResourceType.GPU: 4.0,
            ResourceType.MEM: 128.0,
            ResourceType.STORAGE: 1024.0,
            ResourceType.NETWORK: 1000.0  # Mbps
        }

        # 环境参数
        self.max_parallel_tasks = max_parallel_tasks
        self.time_step = time_step
        self.current_time = 0.0
        self.total_simulation_time = 0.0
        self.total_tasks_completed = 0
        self.total_resource_utilization = {r: 0.0 for r in self.resource_limits}

        # 任务管理
        self.tasks: Dict[int, Task] = {}
        self.task_queue = deque()  # 就绪任务队列
        self.running_tasks: Dict[int, float] = {}  # 运行中任务及剩余时间
        self.completed_tasks = set()
        self.failed_tasks = set()

        # 资源状态
        self.available_resources = self.resource_limits.copy()
        self.resource_utilization = {r: 0.0 for r in self.resource_limits}

        # 奖励配置
        self.reward_config = reward_config if reward_config else {
            "task_completion": 10.0,
            "resource_underutilization": -0.1,
            "resource_overutilization": -1.0,
            "dependency_violation": -5.0,
            "task_failure": -20.0,
            "time_penalty": -0.01
        }

        # 环境状态
        self.lock = threading.Lock()
        self.simulation_running = False
        self.simulation_thread = None

        # 日志记录
        self.log = []
        self.episode_log = []

        # 重置环境
        self.reset()

    def reset(self):
        """重置环境到初始状态"""
        with self.lock:
            self.tasks.clear()
            self.task_queue.clear()
            self.running_tasks.clear()
            self.completed_tasks.clear()
            self.failed_tasks.clear()
            self.available_resources = self.resource_limits.copy()
            self.resource_utilization = {r: 0.0 for r in self.resource_limits}
            self.current_time = 0.0
            self.total_simulation_time = 0.0
            self.total_tasks_completed = 0
            self.total_resource_utilization = {r: 0.0 for r in self.resource_limits}
            self.log = []
            self.episode_log = []

            # 记录初始状态
            self._log_state("Environment reset")

    def add_task(self, task: Task):
        """添加新任务到环境"""
        with self.lock:
            if task.id in self.tasks:
                raise ValueError(f"Task with id {task.id} already exists")

            self.tasks[task.id] = task

            # 如果没有依赖，直接加入就绪队列
            if not task.dependencies:
                task.status = TaskStatus.READY
                self.task_queue.append(task.id)
                self._log_state(f"Task {task.id} added and marked as READY")
            else:
                self._log_state(f"Task {task.id} added with dependencies: {task.dependencies}")

    def update_dependencies(self, completed_id: int):
        """更新任务依赖关系"""
        with self.lock:
            for task_id, task in self.tasks.items():
                if completed_id in task.dependencies:
                    task.dependencies.remove(completed_id)
                    if not task.dependencies and task.status == TaskStatus.PENDING:
                        task.status = TaskStatus.READY
                        self.task_queue.append(task_id)
                        self._log_state(f"Task {task_id} dependencies resolved, marked as READY")

    def get_state(self) -> Dict:
        """获取当前环境状态"""
        with self.lock:
            # 基本环境状态
            state = {
                "current_time": self.current_time,
                "available_resources": self.available_resources,
                "running_tasks_count": len(self.running_tasks),
                "ready_tasks_count": len(self.task_queue),
                "completed_tasks_count": len(self.completed_tasks),
                "total_tasks": len(self.tasks),
                "resource_utilization": self.resource_utilization
            }

            # 就绪任务信息
            ready_tasks = []
            for task_id in self.task_queue:
                task = self.tasks[task_id]
                ready_tasks.append({
                    "id": task.id,
                    "type": task.type,
                    "resources": task.resources,
                    "priority": task.priority,
                    "estimated_duration": task.estimated_duration
                })
            state["ready_tasks"] = ready_tasks

            # 运行中任务信息
            running_tasks = []
            for task_id, remaining_time in self.running_tasks.items():
                task = self.tasks[task_id]
                running_tasks.append({
                    "id": task.id,
                    "type": task.type,
                    "resources": task.resources,
                    "remaining_time": remaining_time
                })
            state["running_tasks"] = running_tasks

            return state

    def _log_state(self, message: str):
        """记录环境状态变化"""
        log_entry = {
            "timestamp": self.current_time,
            "message": message,
            "state": self.get_state()
        }
        self.log.append(log_entry)
        self.episode_log.append(log_entry)

    def start_task(self, task_id: int):
        """启动任务执行"""
        with self.lock:
            if task_id not in self.tasks:
                raise ValueError(f"Task {task_id} does not exist")

            task = self.tasks[task_id]

            # 检查任务状态
            if task.status != TaskStatus.READY:
                raise ValueError(f"Task {task_id} is not ready for execution")

            # 检查资源可用性
            for resource, required in task.resources.items():
                if self.available_resources[resource] < required:
                    raise ValueError(f"Insufficient {resource.name} for task {task_id}")

            # 分配资源
            for resource, required in task.resources.items():
                self.available_resources[resource] -= required
                self.resource_utilization[resource] += required

            # 更新任务状态
            task.status = TaskStatus.RUNNING
            task.start_time = self.current_time
            self.running_tasks[task_id] = task.estimated_duration

            # 从就绪队列移除
            if task_id in self.task_queue:
                self.task_queue.remove(task_id)

            self._log_state(f"Started task {task_id}")
            return True

    def complete_task(self, task_id: int):
        """完成任务执行"""
        with self.lock:
            if task_id not in self.tasks or task_id not in self.running_tasks:
                raise ValueError(f"Task {task_id} is not running")

            task = self.tasks[task_id]

            # 释放资源
            for resource, allocated in task.resources.items():
                self.available_resources[resource] += allocated
                self.resource_utilization[resource] -= allocated

            # 更新任务状态
            task.status = TaskStatus.COMPLETED
            task.end_time = self.current_time
            task.actual_duration = task.end_time - task.start_time
            del self.running_tasks[task_id]
            self.completed_tasks.add(task_id)
            self.total_tasks_completed += 1

            # 更新资源利用率统计
            for resource, allocated in task.resources.items():
                self.total_resource_utilization[resource] += allocated * task.actual_duration

            # 更新依赖关系
            self.update_dependencies(task_id)

            self._log_state(f"Completed task {task_id}")

    def fail_task(self, task_id: int, reason: str = "Unknown"):
        """标记任务失败"""
        with self.lock:
            if task_id not in self.tasks or task_id not in self.running_tasks:
                raise ValueError(f"Task {task_id} is not running")

            task = self.tasks[task_id]

            # 释放资源
            for resource, allocated in task.resources.items():
                self.available_resources[resource] += allocated
                self.resource_utilization[resource] -= allocated

            # 更新任务状态
            task.status = TaskStatus.FAILED
            task.end_time = self.current_time
            del self.running_tasks[task_id]
            self.failed_tasks.add(task_id)

            self._log_state(f"Task {task_id} failed: {reason}")

    def step(self, action: Dict):
        """
        执行一个调度动作

        参数:
            action: 包含高层和低层动作的字典
                high_level: 高层动作 (任务选择策略)
                low_level: 低层动作 (资源分配策略)

        返回:
            next_state: 新状态
            reward: 奖励值
            done: 是否结束
            info: 附加信息
        """
        # 解析高层动作 - 任务选择
        selected_tasks = self._apply_high_level_action(action.get("high_level", {}))

        # 解析低层动作 - 资源分配
        self._apply_low_level_action(action.get("low_level", {}), selected_tasks)

        # 推进模拟时间
        self._advance_time()

        # 计算奖励
        reward = self._calculate_reward()

        # 检查是否完成所有任务
        done = len(self.completed_tasks) + len(self.failed_tasks) == len(self.tasks)

        # 获取新状态
        next_state = self.get_state()

        return next_state, reward, done, {"message": "Step completed"}

    def _apply_high_level_action(self, action: Dict) -> List[int]:
        """应用高层动作（任务选择）"""
        selected_tasks = []

        # 简单实现：根据优先级选择任务
        if action.get("strategy") == "priority":
            # 按优先级排序就绪任务
            ready_tasks = sorted(
                [self.tasks[tid] for tid in self.task_queue],
                key=lambda t: t.priority,
                reverse=True
            )

            # 选择可并行执行的任务
            for task in ready_tasks:
                if len(selected_tasks) < self.max_parallel_tasks - len(self.running_tasks):
                    selected_tasks.append(task.id)

        return selected_tasks

    def _apply_low_level_action(self, action: Dict, task_ids: List[int]):
        """应用低层动作（资源分配）"""
        for task_id in task_ids:
            try:
                # 尝试启动任务
                if self.start_task(task_id):
                    self._log_state(f"Task {task_id} started via low-level action")
            except Exception as e:
                self._log_state(f"Failed to start task {task_id}: {str(e)}")

    def _advance_time(self):
        """推进模拟时间"""
        # 计算最小时间步长（所有运行中任务的最小剩余时间）
        min_remaining = min(self.running_tasks.values()) if self.running_tasks else self.time_step
        time_advanced = min(min_remaining, self.time_step)

        # 更新运行中任务的剩余时间
        for task_id in list(self.running_tasks.keys()):
            self.running_tasks[task_id] -= time_advanced
            if self.running_tasks[task_id] <= 0:
                self.complete_task(task_id)

        # 更新时间
        self.current_time += time_advanced
        self.total_simulation_time += time_advanced

    def _calculate_reward(self) -> float:
        """计算奖励值"""
        reward = 0.0

        # 时间惩罚
        reward += self.reward_config["time_penalty"] * self.time_step

        # 任务完成奖励
        newly_completed = len(self.completed_tasks) - self.total_tasks_completed
        if newly_completed > 0:
            reward += self.reward_config["task_completion"] * newly_completed
            self.total_tasks_completed = len(self.completed_tasks)

        # 资源利用率奖励/惩罚
        for resource, limit in self.resource_limits.items():
            utilization = self.resource_utilization[resource] / limit
            if utilization < 0.7:
                # 资源未充分利用
                reward += self.reward_config["resource_underutilization"] * (0.7 - utilization)
            elif utilization > 1.0:
                # 资源过载
                reward += self.reward_config["resource_overutilization"] * (utilization - 1.0)

        return reward

    def run_simulation(self, max_steps: int = 1000):
        """运行完整模拟"""
        self.simulation_running = True
        step_count = 0

        while step_count < max_steps:
            # 随机动作示例（实际应由RL策略生成）
            action = {
                "high_level": {"strategy": "priority"},
                "low_level": {}
            }

            _, _, done, _ = self.step(action)
            step_count += 1

            if done:
                break

        self.simulation_running = False
        return step_count, self.current_time

    def save_log(self, filename: str):
        """保存日志到文件"""
        with open(filename, 'w') as f:
            json.dump(self.episode_log, f, indent=2, default=str)

    def visualize_state(self):
        """可视化当前环境状态（简化版）"""
        print("\n" + "=" * 50)
        print(f"Current Time: {self.current_time:.2f}s")
        print(f"Running Tasks: {len(self.running_tasks)}")
        print(f"Ready Tasks: {len(self.task_queue)}")
        print(f"Completed Tasks: {len(self.completed_tasks)}")
        print(f"Failed Tasks: {len(self.failed_tasks)}")

        print("\nResource Utilization:")
        for resource, limit in self.resource_limits.items():
            util = self.resource_utilization[resource]
            pct = (util / limit) * 100 if limit > 0 else 0
            print(f"  {resource.name}: {util:.2f}/{limit:.2f} ({pct:.1f}%)")

        if self.task_queue:
            print("\nReady Tasks in Queue:")
            for task_id in list(self.task_queue)[:5]:
                task = self.tasks[task_id]
                print(f"  Task {task_id} ({task.type}), Priority: {task.priority}")

        if self.running_tasks:
            print("\nRunning Tasks:")
            for task_id, remaining in list(self.running_tasks.items())[:3]:
                task = self.tasks[task_id]
                print(f"  Task {task_id} ({task.type}), Remaining: {remaining:.2f}s")

        print("=" * 50 + "\n")


# 示例工作流构建
def build_sample_workflow(env: HRL_SchedulingEnv):
    """构建基因变异检测示例工作流"""
    # 创建任务 (真实场景应从工作流描述文件解析)
    tasks = [
        # 数据摄入
        Task(1, "DataIngest", resources={
            ResourceType.CPU: 2.0,
            ResourceType.MEM: 8.0,
            ResourceType.NETWORK: 500.0
        }, estimated_duration=5.0, priority=5),

        # 比对任务
        Task(2, "Alignment", dependencies={1}, resources={
            ResourceType.CPU: 8.0,
            ResourceType.MEM: 16.0,
            ResourceType.STORAGE: 100.0
        }, estimated_duration=30.0, priority=8),

        Task(3, "Alignment", dependencies={1}, resources={
            ResourceType.CPU: 8.0,
            ResourceType.MEM: 16.0,
            ResourceType.STORAGE: 100.0
        }, estimated_duration=35.0, priority=8),

        # 变异检测
        Task(4, "VariantCalling", dependencies={2, 3}, resources={
            ResourceType.GPU: 1.0,
            ResourceType.CPU: 4.0,
            ResourceType.MEM: 32.0
        }, estimated_duration=120.0, priority=10),

        # 注释
        Task(5, "Annotation", dependencies={4}, resources={
            ResourceType.CPU: 4.0,
            ResourceType.MEM: 8.0,
            ResourceType.NETWORK: 100.0
        }, estimated_duration=20.0, priority=7),

        # 报告生成
        Task(6, "Report", dependencies={5}, resources={
            ResourceType.CPU: 2.0,
            ResourceType.MEM: 4.0
        }, estimated_duration=10.0, priority=6)
    ]

    # 建立任务关系
    tasks[0].add_child(2)
    tasks[0].add_child(3)
    tasks[1].add_child(4)
    tasks[2].add_child(4)
    tasks[3].add_child(5)
    tasks[4].add_child(6)

    # 添加到环境
    for task in tasks:
        env.add_task(task)


# 主程序
if __name__ == "__main__":
    # 创建调度环境
    env = HRL_SchedulingEnv(
        resource_limits={
            ResourceType.CPU: 16.0,
            ResourceType.GPU: 2.0,
            ResourceType.MEM: 64.0,
            ResourceType.STORAGE: 500.0,
            ResourceType.NETWORK: 1000.0
        },
        max_parallel_tasks=4,
        time_step=1.0
    )

    # 构建工作流
    build_sample_workflow(env)

    # 运行模拟
    print("Starting simulation...")
    steps, total_time = env.run_simulation(max_steps=500)

    # 输出结果
    print(f"\nSimulation completed in {steps} steps, total time: {total_time:.2f}s")
    print(f"Tasks completed: {len(env.completed_tasks)}/{len(env.tasks)}")

    # 保存日志
    env.save_log("scheduling_simulation_log.json")
    print("Simulation log saved to scheduling_simulation_log.json")

    # 资源利用率报告
    print("\nResource Utilization Summary:")
    for resource, total_util in env.total_resource_utilization.items():
        limit = env.resource_limits[resource]
        avg_util = total_util / total_time if total_time > 0 else 0
        avg_pct = (avg_util / limit) * 100 if limit > 0 else 0
        print(f"  {resource.name}: Avg Utilization: {avg_util:.2f}/{limit:.2f} ({avg_pct:.1f}%)")