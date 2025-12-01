# import matplotlib.pyplot as plt
# import matplotlib.patches as patches
# from matplotlib.patches import FancyBboxPatch
# from matplotlib.path import Path  # 正确的Path导入方式
# import numpy as np
#
# # 设置风格
# plt.rcParams['font.size'] = 9
# plt.rcParams['font.family'] = 'DejaVu Sans'
#
# # 创建图形
# fig = plt.figure(figsize=(14, 8))
# fig.suptitle('Multidimensional Dynamic Parallel Online Scheduling (MD²POS) & DDA-HRL Framework',
#              fontsize=14, fontweight='bold', y=0.95)
#
# # 使用GridSpec进行精确的网格布局
# gs = fig.add_gridspec(1, 2, width_ratios=[1.2, 1], wspace=0.1)
#
# ax_left = fig.add_subplot(gs[0])
# ax_right = fig.add_subplot(gs[1])
#
# # 移除边框
# for ax in [ax_left, ax_right]:
#     ax.set_xlim(0, 10)
#     ax.set_ylim(0, 10)
#     ax.set_xticks([])
#     ax.set_yticks([])
#     for spine in ax.spines.values():
#         spine.set_visible(False)
#
# # ==================== 左图：MD²POS问题 ====================
# ax_left.set_title('(a) MD²POS: Dynamic Dependencies and Online Scheduling',
#                   fontsize=12, fontweight='bold', pad=15)
#
# # 时间轴
# time_points = ['t₀', 't₁', 't₂', 'tₙ']
# time_x = [2, 4, 6, 8]
# time_y = 8.5
#
# # 绘制时间线
# ax_left.plot([1.5, 8.5], [time_y, time_y], 'k-', lw=2)
# for t, x in zip(time_points, time_x):
#     ax_left.plot([x, x], [time_y - 0.1, time_y + 0.1], 'k-', lw=2)
#     ax_left.text(x, time_y + 0.3, t, ha='center', fontsize=11, fontweight='bold')
#
# # 工作流演化
# graph_configs = [
#     {  # t0 - 线性流程
#         'nodes': {'A': (2, 6.8), 'B': (3, 6.8), 'C': (4, 6.8)},
#         'edges': [('A', 'B'), ('B', 'C')],
#         'result': "Initial linear workflow"
#     },
#     {  # t1 - 出现分支
#         'nodes': {'A': (4, 7.0), 'B1': (5, 7.3), 'B2': (5, 6.7), 'C': (6, 7.0)},
#         'edges': [('A', 'B1'), ('A', 'B2'), ('B1', 'C'), ('B2', 'C')],
#         'result': "A done → B1/B2 branches"
#     },
#     {  # t2 - 分支扩展
#         'nodes': {'A': (6, 5.2), 'B1': (7, 5.5), 'B2': (7, 4.9), 'C1': (8, 5.5), 'C2': (8, 4.9)},
#         'edges': [('A', 'B1'), ('A', 'B2'), ('B1', 'C1'), ('B2', 'C2')],
#         'result': "B1/B2 done → C1/C2 branches"
#     }
# ]
#
# # 绘制工作流图
# colors = ['#4E79A7', '#F28E2B', '#59A14F']
# for i, (config, color) in enumerate(zip(graph_configs, colors)):
#     # 绘制边
#     for edge in config['edges']:
#         start, end = edge
#         x1, y1 = config['nodes'][start]
#         x2, y2 = config['nodes'][end]
#         ax_left.plot([x1, x2], [y1, y2], color=color, lw=2, alpha=0.7)
#
#     # 绘制节点
#     for node_name, (nx, ny) in config['nodes'].items():
#         ax_left.plot(nx, ny, 'o', markersize=25, markerfacecolor=color,
#                      markeredgecolor='darkblue', markeredgewidth=1.5)
#         ax_left.text(nx, ny, node_name, ha='center', va='center',
#                      fontsize=9, fontweight='bold', color='white')
#
#     # 结果文本
#     result_x = sum([x for x, y in config['nodes'].values()]) / len(config['nodes'])
#     result_y = min([y for x, y in config['nodes'].values()]) - 0.4
#     ax_left.text(result_x, result_y, config['result'], ha='center', fontsize=8,
#                  style='italic', bbox=dict(boxstyle="round,pad=0.3", facecolor='lightyellow'))
#
# # 核心说明文本
# ax_left.text(5, 4.0, 'Task topology evolves with intermediate results\n→ Online scheduling required',
#              ha='center', fontsize=10, fontweight='bold',
#              bbox=dict(boxstyle="round,pad=0.8", facecolor='lightcoral', alpha=0.8))
#
# # 资源池
# resource_y = 1.5
# ax_left.add_patch(patches.Rectangle((1, resource_y - 0.4), 8, 0.8,
#                                     facecolor='lightgray', alpha=0.6))
# ax_left.text(5, resource_y, 'Multi-dimensional Resource Pool\n(CPU, GPU, Memory, I/O)',
#              ha='center', va='center', fontsize=10, fontweight='bold')
#
# # 连接箭头
# arrow_points = [(2, 6.3), (4, 6.5), (6, 4.7)]
# for x, y in arrow_points:
#     ax_left.annotate('', xy=(x, resource_y + 0.4), xytext=(x, y),
#                      arrowprops=dict(arrowstyle='->', lw=1.5, color='red', alpha=0.7))
#
# # ==================== 右图：DDA-HRL解决方案 ====================
# ax_right.set_title('(b) DDA-HRL: Graph-based Hierarchical Reinforcement Learning',
#                    fontsize=12, fontweight='bold', pad=15)
#
# # 定义组件位置
# components = {
#     'Dynamic\nGraph': (2, 8),
#     'Meta-\nController': (2, 6),
#     'Sub-\nControllers': (2, 4),
#     'MD²POS\nEnvironment': (2, 2),
#
#     'Graph\nEmbedding': (6, 8),
#     'Sub-goal\nSetting': (6, 6),
#     'Resource\nFine-Control': (6, 4),
#     'Online\nScheduling': (6, 2)
# }
#
# # 绘制组件框
# for name, (x, y) in components.items():
#     color = 'lightcoral' if any(keyword in name for keyword in ['Graph', 'Controller']) else 'lightgreen'
#
#     ax_right.add_patch(FancyBboxPatch((x - 1.2, y - 0.6), 2.4, 1.0,
#                                       boxstyle="round,pad=0.2", facecolor=color, alpha=0.8,
#                                       edgecolor='darkred' if 'Controller' in name else 'darkgreen'))
#
#     ax_right.text(x, y, name, ha='center', va='center',
#                   fontsize=9, fontweight='bold')
#
# # 定义连接关系 - 使用简单的直线连接
# connections = [
#     # 水平连接 (决策流)
#     ('Dynamic\nGraph', 'Graph\nEmbedding', 'blue', 1.5),
#     ('Meta-\nController', 'Sub-goal\nSetting', 'blue', 1.5),
#     ('Sub-\nControllers', 'Resource\nFine-Control', 'blue', 1.5),
#     ('Online\nScheduling', 'MD²POS\nEnvironment', 'blue', 1.5),
#
#     # 垂直连接 (控制流)
#     ('Graph\nEmbedding', 'Sub-goal\nSetting', 'darkred', 1.5),
#     ('Sub-goal\nSetting', 'Resource\nFine-Control', 'darkred', 1.5),
#     ('Resource\nFine-Control', 'Online\nScheduling', 'darkred', 1.5),
#
#     # 反馈连接
#     ('MD²POS\nEnvironment', 'Dynamic\nGraph', 'green', 1.5)
# ]
#
# # 绘制连接线 - 使用简单的直线
# for start, end, color, width in connections:
#     if start in components and end in components:
#         start_x, start_y = components[start]
#         end_x, end_y = components[end]
#
#         # 使用简单的直线连接
#         ax_right.plot([start_x, end_x], [start_y, end_y], color=color,
#                       lw=width, linestyle='-', alpha=0.8)
#
# # 添加分层标注
# ax_right.text(8.5, 7, 'Strategic\nPlanning', rotation=90, ha='center', va='center',
#               fontsize=10, fontweight='bold', bbox=dict(boxstyle="round,pad=0.4", facecolor='wheat'))
# ax_right.text(8.5, 3, 'Tactical\nExecution', rotation=90, ha='center', va='center',
#               fontsize=10, fontweight='bold', bbox=dict(boxstyle="round,pad=0.4", facecolor='wheat'))
#
# # 图例
# legend_elements = [
#     plt.Line2D([0], [0], color='blue', lw=2, label='Decision Flow'),
#     plt.Line2D([0], [0], color='darkred', lw=2, label='Hierarchical Command'),
#     plt.Line2D([0], [0], color='green', lw=2, label='State Feedback')
# ]
# ax_right.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(0.02, 0.98),
#                 framealpha=0.9)
#
# plt.tight_layout()
# plt.savefig('MD2POS_DDAHRL_Fixed_Layout.png', dpi=300, bbox_inches='tight', facecolor='white')
# plt.show()
#
# print("✅ 图像生成完成！修复了Path错误，使用直线连接确保稳定性。")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, ConnectionPatch
import numpy as np

# 设置全局样式
plt.rcParams.update({
    'font.size': 10,
    'font.family': 'DejaVu Sans',
    'axes.facecolor': 'white',
    'figure.facecolor': 'white'
})

# 创建图形 - 增加高度以提供更多空间
fig = plt.figure(figsize=(16, 12))
fig.suptitle('Comparison of Multi-Agent Reinforcement Learning Frameworks in Supply Chain Management',
             fontsize=16, fontweight='bold', y=0.95)

# 创建3个子图，垂直排列以提供更多空间
gs = fig.add_gridspec(3, 1, height_ratios=[1, 1, 1.2], hspace=0.25)

ax1 = fig.add_subplot(gs[0])  # Gijsbrechts et al. (2021)
ax2 = fig.add_subplot(gs[1])  # Oroojlooyjadid et al. (2022)
ax3 = fig.add_subplot(gs[2])  # Our Work

# 设置所有子图的坐标范围
for ax in [ax1, ax2, ax3]:
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 8)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

# ==================== 框架1: Gijsbrechts et al. (2021) ====================
ax1.set_title('Framework of Gijsbrechts et al. (2021)', fontsize=14, fontweight='bold',
              pad=20, color='#2E5D95')

# 定义智能体位置 - 增加垂直间距
agents_2021 = {
    'Manufacturer\n(M)': (2, 5),
    'Distributor\n(D)': (5, 5),
    'Retailer\n(R)': (8, 5),
    'Customer\n(C)': (5, 2)
}

# 绘制智能体节点 - 增大节点尺寸
for name, (x, y) in agents_2021.items():
    ax1.add_patch(FancyBboxPatch((x - 0.8, y - 0.4), 1.6, 0.8,
                                 boxstyle="round,pad=0.2", facecolor='#4E79A7', alpha=0.9))
    ax1.text(x, y, name, ha='center', va='center', fontsize=10,
             fontweight='bold', color='white')

# 绘制连接线 - 使用曲线避免交叉
connections_2021 = [
    # 制造商到分销商
    {'start': (2.8, 5), 'end': (4.2, 5), 'label': 'Supply', 'label_pos': (3.5, 5.3)},
    # 分销商到零售商
    {'start': (5.8, 5), 'end': (7.2, 5), 'label': 'Distribution', 'label_pos': (6.5, 5.3)},
    # 零售商到客户
    {'start': (8, 4.6), 'end': (5, 2.8), 'label': 'Sales', 'label_pos': (6.5, 3.5)},
    # 客户到零售商（需求反馈）
    {'start': (5, 2.2), 'end': (8, 4.4), 'label': 'Demand', 'label_pos': (6.5, 3.0), 'style': 'dashed'}
]

for conn in connections_2021:
    # 绘制连接线
    style = '-' if 'style' not in conn else '--'
    ax1.plot([conn['start'][0], conn['end'][0]], [conn['start'][1], conn['end'][1]],
             color='#2E5D95', lw=2, linestyle=style, alpha=0.8)

    # 添加箭头
    ax1.annotate('', xy=conn['end'], xytext=conn['start'],
                 arrowprops=dict(arrowstyle='->', lw=1.5, color='#2E5D95', alpha=0.8))

    # 添加标签 - 使用背景框
    ax1.text(conn['label_pos'][0], conn['label_pos'][1], conn['label'],
             ha='center', va='center', fontsize=9,
             bbox=dict(boxstyle="round,pad=0.3", facecolor='lightblue', alpha=0.8))

# 添加框架描述
ax1.text(5, 0.8, 'Centralized training with decentralized execution\nShared value function with local observations',
         ha='center', fontsize=10, style='italic',
         bbox=dict(boxstyle="round,pad=0.5", facecolor='lightgray', alpha=0.7))

# ==================== 框架2: Oroojlooyjadid et al. (2022) ====================
ax2.set_title('Framework of Oroojlooyjadid et al. (2022)', fontsize=14, fontweight='bold',
              pad=20, color='#A23B72')

# 定义智能体位置 - 重新布局避免重叠
agents_2022 = {
    'Supplier\n(M)': (2, 5),
    'Manufacturer\n(D)': (5, 6),  # 调整位置
    'Distributor\n(R)': (8, 5),
    'Retailer\n(C)': (5, 2)
}

# 绘制智能体节点
for name, (x, y) in agents_2022.items():
    ax2.add_patch(FancyBboxPatch((x - 0.8, y - 0.4), 1.6, 0.8,
                                 boxstyle="round,pad=0.2", facecolor='#A23B72', alpha=0.9))
    ax2.text(x, y, name, ha='center', va='center', fontsize=10,
             fontweight='bold', color='white')

# 绘制连接线 - 使用贝塞尔曲线
connections_2022 = [
    # 供应商到制造商
    {'start': (2.8, 5), 'end': (4.2, 6), 'label': 'Raw Materials', 'label_pos': (3.5, 5.8)},
    # 制造商到分销商
    {'start': (5.8, 6), 'end': (7.2, 5), 'label': 'Finished Goods', 'label_pos': (6.5, 5.8)},
    # 分销商到零售商
    {'start': (8, 4.6), 'end': (5, 2.8), 'label': 'Distribution', 'label_pos': (6.5, 3.5)},
    # 信息反馈流
    {'start': (5, 2.2), 'end': (2, 4.6), 'label': 'Market Info', 'label_pos': (3.5, 3.0), 'style': 'dashed'},
    {'start': (5, 2.2), 'end': (8, 4.6), 'label': 'Sales Data', 'label_pos': (6.5, 3.0), 'style': 'dashed'}
]

for conn in connections_2022:
    style = '-' if 'style' not in conn else '--'
    # 使用曲线连接
    if conn['start'][1] != conn['end'][1]:  # 不同y坐标时使用曲线
        # 创建控制点
        control_x = (conn['start'][0] + conn['end'][0]) / 2
        control_y = max(conn['start'][1], conn['end'][1]) + 0.5

        # 绘制二次贝塞尔曲线
        t = np.linspace(0, 1, 100)
        x_curve = (1 - t) ** 2 * conn['start'][0] + 2 * (1 - t) * t * control_x + t ** 2 * conn['end'][0]
        y_curve = (1 - t) ** 2 * conn['start'][1] + 2 * (1 - t) * t * control_y + t ** 2 * conn['end'][1]

        ax2.plot(x_curve, y_curve, color='#A23B72', lw=2, linestyle=style, alpha=0.8)
    else:
        ax2.plot([conn['start'][0], conn['end'][0]], [conn['start'][1], conn['end'][1]],
                 color='#A23B72', lw=2, linestyle=style, alpha=0.8)

    # 添加箭头
    ax2.annotate('', xy=conn['end'], xytext=conn['start'],
                 arrowprops=dict(arrowstyle='->', lw=1.5, color='#A23B72', alpha=0.8))

    # 添加标签
    ax2.text(conn['label_pos'][0], conn['label_pos'][1], conn['label'],
             ha='center', va='center', fontsize=9,
             bbox=dict(boxstyle="round,pad=0.3", facecolor='lightpink', alpha=0.8))

# 添加框架描述
ax2.text(5, 0.8, 'Hierarchical attention mechanism\nMulti-scale time resolution for different echelons',
         ha='center', fontsize=10, style='italic',
         bbox=dict(boxstyle="round,pad=0.5", facecolor='lightgray', alpha=0.7))

# ==================== 框架3: Our Work (DDA-HRL) ====================
ax3.set_title('Our Framework: Dynamic Dependency-Aware HRL (DDA-HRL)', fontsize=14, fontweight='bold',
              pad=20, color='#2E8B57')

# 定义组件位置 - 使用网格布局
components_our = {
    'Manufacturer\n(M)': (2, 6),
    'Distributor\n(D)': (5, 6),
    'Retailer\n(R)': (8, 6),
    'Customer\n(C)': (5, 3),
    'Meta-\nController': (2, 4),
    'Graph\nEmbedding': (5, 4),
    'Sub-\nControllers': (8, 4)
}

# 绘制组件节点 - 使用不同颜色区分类型
component_colors = {
    'Manufacturer\n(M)': '#2E8B57',
    'Distributor\n(D)': '#2E8B57',
    'Retailer\n(R)': '#2E8B57',
    'Customer\n(C)': '#2E8B57',
    'Meta-\nController': '#FF6B35',
    'Graph\nEmbedding': '#FF6B35',
    'Sub-\nControllers': '#FF6B35'
}

for name, (x, y) in components_our.items():
    color = component_colors[name]
    ax3.add_patch(FancyBboxPatch((x - 0.8, y - 0.4), 1.6, 0.8,
                                 boxstyle="round,pad=0.2", facecolor=color, alpha=0.9))
    ax3.text(x, y, name, ha='center', va='center', fontsize=10,
             fontweight='bold', color='white')

# 在Distributor内部添加策略标注
ax3.text(5, 5.7, 'DRL policy + Heuristic policy', ha='center', va='center',
         fontsize=8, bbox=dict(boxstyle="round,pad=0.2", facecolor='gold', alpha=0.8))

# 绘制复杂的连接网络
connections_our = [
    # 供应链实体连接
    {'start': (2.8, 6), 'end': (4.2, 6), 'label': 'Supply Chain Flow', 'label_pos': (3.5, 6.3)},
    {'start': (5.8, 6), 'end': (7.2, 6), 'label': 'Supply Chain Flow', 'label_pos': (6.5, 6.3)},
    {'start': (8, 5.6), 'end': (5, 3.8), 'label': 'Sales/Demand', 'label_pos': (6.5, 4.5)},

    # 控制层连接
    {'start': (2.8, 4), 'end': (4.2, 4), 'label': 'Strategy', 'label_pos': (3.5, 4.3)},
    {'start': (5.8, 4), 'end': (7.2, 4), 'label': 'Execution', 'label_pos': (6.5, 4.3)},

    # 垂直连接（控制到实体）
    {'start': (2, 5.6), 'end': (2, 4.4), 'label': 'Meta-Control', 'label_pos': (1.5, 5.0), 'style': 'dashed'},
    {'start': (5, 5.6), 'end': (5, 4.4), 'label': 'Graph State', 'label_pos': (4.5, 5.0), 'style': 'dashed'},
    {'start': (8, 5.6), 'end': (8, 4.4), 'label': 'Tactical Control', 'label_pos': (8.5, 5.0), 'style': 'dashed'},

    # 反馈连接
    {'start': (5, 2.6), 'end': (2, 4.4), 'label': 'Market Feedback', 'label_pos': (3.5, 3.0), 'style': 'dotted'},
    {'start': (5, 2.6), 'end': (8, 4.4), 'label': 'Performance Feedback', 'label_pos': (6.5, 3.0), 'style': 'dotted'}
]

for conn in connections_our:
    style = '-'
    if 'style' in conn:
        if conn['style'] == 'dashed':
            style = '--'
        elif conn['style'] == 'dotted':
            style = ':'

    ax3.plot([conn['start'][0], conn['end'][0]], [conn['start'][1], conn['end'][1]],
             color='#2E8B57', lw=2, linestyle=style, alpha=0.8)

    # 添加箭头（只在非虚线连接上）
    if style != 'dotted':
        ax3.annotate('', xy=conn['end'], xytext=conn['start'],
                     arrowprops=dict(arrowstyle='->', lw=1.5, color='#2E8B57', alpha=0.8))

    # 添加标签
    ax3.text(conn['label_pos'][0], conn['label_pos'][1], conn['label'],
             ha='center', va='center', fontsize=8,
             bbox=dict(boxstyle="round,pad=0.2", facecolor='lightgreen', alpha=0.8))

# 添加框架描述
description = """Dynamic Dependency-Aware Hierarchical Reinforcement Learning
• Graph-based state representation for dependency modeling
• Meta-controller for strategic planning + Sub-controllers for tactical execution  
• Hybrid policy (DRL + Heuristic) for robust decision-making"""
ax3.text(5, 1.2, description, ha='center', fontsize=9, style='italic',
         bbox=dict(boxstyle="round,pad=0.5", facecolor='lightgray', alpha=0.7))

# 添加图例
legend_elements = [
    ('Supply Chain Entity', '#2E8B57', '-'),
    ('Control Component', '#FF6B35', '-'),
    ('Information Flow', 'gray', '--'),
    ('Feedback Loop', 'gray', ':')
]

for i, (label, color, style) in enumerate(legend_elements):
    y_pos = 0.4 - i * 0.15
    ax3.plot([0.5, 1.0], [y_pos, y_pos], color=color, lw=2, linestyle=style)
    ax3.text(1.2, y_pos, label, ha='left', va='center', fontsize=8)

plt.tight_layout()
plt.savefig('MARL_Frameworks_Comparison_Clean.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.show()

print("✅ 框架对比图生成完成！")
print("✨ 主要改进：")
print("   • 垂直布局：为每个框架提供充足空间")
print("   • 智能标签定位：使用背景框和曲线连接避免重叠")
print("   • 颜色编码：不同框架使用不同主题色")
print("   • 清晰层次：实体层、控制层、反馈层明确区分")