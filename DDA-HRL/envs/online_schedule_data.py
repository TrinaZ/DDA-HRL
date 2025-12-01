# import random
# import numpy as np
# import matplotlib.pyplot as plt
# import networkx as nx
#
#
# # 定义生成任务依赖关系的函数
# def generate_task_dependencies(num_tasks, max_dependencies=2):
#     dependency_matrix = np.zeros((num_tasks, num_tasks), dtype=int)
#     for i in range(num_tasks):
#         if i > 0:
#             num_deps = np.random.randint(0, min(i, max_dependencies) + 1)
#             dependencies = np.random.choice(i, num_deps, replace=False)
#             dependency_matrix[i, dependencies] = 1
#     print(f"Generated task dependency matrix with shape {dependency_matrix.shape}.")
#     return dependency_matrix
#
#
# # 绘制任务依赖关系图
# def plot_dependency_graph(dependency_matrix):
#     G = nx.DiGraph()
#     num_tasks = dependency_matrix.shape[0]
#     G.add_nodes_from(range(num_tasks))
#
#     for i in range(num_tasks):
#         for j in np.where(dependency_matrix[i] == 1)[0]:
#             G.add_edge(j, i)  # 依赖方向：j -> i
#
#     pos = nx.spring_layout(G)
#     plt.figure(figsize=(10, 8))
#     nx.draw(G, pos, with_labels=True, node_color='lightblue', edge_color='gray')
#     plt.title("Task Dependency Graph")
#     plt.show()
#
#
# # 定义生成甘特图的函数
# def generate_gantt_chart(schedule, arrival_times, processing_time_matrix, title):
#     fig, ax = plt.subplots(figsize=(12, 6))
#     current_time = 0
#
#     for task in schedule:
#         start_time = max(current_time, arrival_times[task])
#         duration = processing_time_matrix[task].sum()
#         end_time = start_time + duration
#         ax.broken_barh([(start_time, duration)], (task * 10, 8), facecolors='tab:orange')
#         current_time = end_time
#
#     ax.set_xlabel('Time')
#     ax.set_ylabel('Tasks')
#     ax.set_yticks([task * 10 + 4 for task in range(len(schedule))])
#     ax.set_yticklabels([f'Task {task}' for task in schedule])
#     ax.set_title(f'Gantt Chart - {title}')
#     plt.show()
#
#
# # 定义绘制资源利用率图的函数
# def plot_resource_utilization(schedule, processing_time_matrix, resource_usage_matrix, title):
#     time_steps = []
#     resource_usage = []
#
#     current_time = 0
#     for task in schedule:
#         duration = processing_time_matrix[task].sum()
#         resource = resource_usage_matrix[task]
#         resource_usage.append(resource)
#         time_steps.append(current_time)
#         current_time += duration
#
#     resource_usage = np.array(resource_usage)
#     fig, ax = plt.subplots(figsize=(12, 6))
#     ax.stackplot(time_steps, resource_usage.T, labels=[f'Resource {i}' for i in range(resource_usage.shape[1])])
#     ax.set_xlabel('Time')
#     ax.set_ylabel('Resource Usage')
#     ax.set_title(f'Resource Utilization Over Time - {title}')
#     ax.legend(loc='upper left')
#     plt.show()
#
#
# # 示例参数
# num_tasks = 20
# max_dependencies = 2
#
# # 生成任务依赖关系矩阵
# dependency_matrix = generate_task_dependencies(num_tasks, max_dependencies)
#
# # 绘制任务依赖关系图
# plot_dependency_graph(dependency_matrix)
#
#
# # 随机调度
# def random_scheduling(arrival_times, processing_time_matrix, dependency_matrix):
#     num_tasks = len(arrival_times)
#     schedule = []
#     completed_tasks = set()
#
#     for t in range(num_tasks):
#         available_tasks = [i for i in range(num_tasks) if i not in completed_tasks and all(
#             dep in completed_tasks for dep in np.where(dependency_matrix[i] == 1)[0])]
#         if available_tasks:
#             task = random.choice(available_tasks)
#             schedule.append(task)
#             completed_tasks.add(task)
#
#     return schedule
#
#
# # 基于优先级的调度
# def priority_scheduling(arrival_times, processing_time_matrix, dependency_matrix):
#     num_tasks = len(arrival_times)
#     schedule = []
#     completed_tasks = set()
#
#     # 为每个任务分配优先级（基于处理时间）
#     priorities = np.sum(processing_time_matrix, axis=1)
#
#     for t in range(num_tasks):
#         available_tasks = [i for i in range(num_tasks) if i not in completed_tasks and all(
#             dep in completed_tasks for dep in np.where(dependency_matrix[i] == 1)[0])]
#         if available_tasks:
#             task = max(available_tasks, key=lambda x: priorities[x])
#             schedule.append(task)
#             completed_tasks.add(task)
#
#     return schedule
#
#
# # 生成任务到达时间和处理时间矩阵
# arrival_times = np.random.exponential(1 / 0.5, num_tasks)
# processing_time_matrix = np.random.randint(1, 10, size=(num_tasks, 1))
# resource_usage_matrix = np.random.randint(1, 10, size=(num_tasks, 3))
#
# # 随机调度
# random_schedule = random_scheduling(arrival_times, processing_time_matrix, dependency_matrix)
# generate_gantt_chart(random_schedule, arrival_times, processing_time_matrix, "Random Scheduling")
# plot_resource_utilization(random_schedule, processing_time_matrix, resource_usage_matrix, "Random Scheduling")
#
# # 基于优先级的调度
# priority_schedule = priority_scheduling(arrival_times, processing_time_matrix, dependency_matrix)
# generate_gantt_chart(priority_schedule, arrival_times, processing_time_matrix, "Priority-based Scheduling")
# plot_resource_utilization(priority_schedule, processing_time_matrix, resource_usage_matrix, "Priority-based Scheduling")
import random
import numpy as np
import pickle
import matplotlib.pyplot as plt
import networkx as nx

# 定义生成任务依赖关系的函数
def generate_task_dependencies(num_tasks, max_dependencies=2):
    dependency_matrix = np.zeros((num_tasks, num_tasks), dtype=int)
    for i in range(num_tasks):
        if i > 0:
            num_deps = np.random.randint(0, min(i, max_dependencies) + 1)
            dependencies = np.random.choice(i, num_deps, replace=False)
            dependency_matrix[i, dependencies] = 1
    print(f"Generated task dependency matrix with shape {dependency_matrix.shape}.")
    return dependency_matrix

# 定义保存在线调度数据的函数
def save_online_scheduling_data(filename, arrival_times, processing_time_matrix, dependency_matrix):
    data = {
        'arrival_times': arrival_times,
        'processing_time_matrix': processing_time_matrix,
        'dependency_matrix': dependency_matrix
    }
    with open(filename, 'wb') as f:
        pickle.dump(data, f)
    print(f"Saved online scheduling data to {filename}.")

# 示例参数
num_tasks = 20
max_dependencies = 2

# 生成任务到达时间和处理时间矩阵
arrival_times = np.random.exponential(1 / 0.5, num_tasks)
processing_time_matrix = np.random.randint(1, 10, size=(num_tasks, 1))

# 生成任务依赖关系矩阵
dependency_matrix = generate_task_dependencies(num_tasks, max_dependencies)

# 保存在线调度数据
save_online_scheduling_data('../Data/online_scheduling_data.pkl', arrival_times, processing_time_matrix, dependency_matrix)