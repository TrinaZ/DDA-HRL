import numpy as np
import networkx as nx
from collections import deque


class SchedulingGraph:
    """调度图 - 管理状态空间和路径规划"""

    def __init__(self, env_params, args):
        self.env_params = env_params
        self.args = args
        self.graph = nx.DiGraph()
        self.node_counter = 0

    def add_state_node(self, state):
        """添加状态节点到图中"""
        node_id = self.node_counter
        self.graph.add_node(node_id, state=state, visits=0)
        self.node_counter += 1
        return node_id

    def find_path(self, start_state, goal_state):
        """查找从起始状态到目标状态的路径"""
        # 将状态投影到图空间
        start_node = self._project_to_graph(start_state)
        goal_node = self._project_to_graph(goal_state)

        try:
            # 使用Dijkstra算法寻找最短路径
            path = nx.shortest_path(self.graph, start_node, goal_node, weight='distance')
            waypoints = [self.graph.nodes[node]['state'] for node in path]
            return waypoints
        except nx.NetworkXNoPath:
            # 如果没有路径，返回备用路径
            return self._get_fallback_path(start_state, goal_state)

    def _project_to_graph(self, state):
        """将环境状态投影到图节点"""
        # 简化状态表示用于图搜索
        simplified_state = self._simplify_state(state)

        # 寻找最近的现有节点
        closest_node = None
        min_distance = float('inf')

        for node in self.graph.nodes:
            node_state = self.graph.nodes[node]['state']
            distance = self._calculate_state_distance(simplified_state, node_state)

            if distance < min_distance and distance < self.args.cutoff_threshold:
                min_distance = distance
                closest_node = node

        if closest_node is None:
            # 添加新节点
            closest_node = self.add_state_node(simplified_state)

        return closest_node