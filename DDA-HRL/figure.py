# import matplotlib.pyplot as plt
# import matplotlib.patches as patches
# from matplotlib.patches import FancyBboxPatch
# import numpy as np
# from matplotlib import patheffects
#
# # ==================== 高级配色方案 ====================
# COLORS = {
#     'primary': '#2E86AB',  # 主蓝色
#     'secondary': '#A23B72',  # 洋红色
#     'accent': '#F18F01',  # 橙色
#     'success': '#3CBBB1',  # 青绿色
#     'dark': '#1A1A1A',  # 深色文字
#     'light': '#F8F9FA',  # 浅色背景
#     'graph_node': '#6A4C93',  # 图表节点紫色
#     'resource': '#8AC926',  # 资源绿色
# }
#
# # 设置全局样式 - 字号调大
# plt.rcParams.update({
#     'font.size': 10,  # 从9调大到10
#     'font.family': 'DejaVu Sans',
#     'axes.facecolor': COLORS['light'],
#     'figure.facecolor': 'white'
# })
#
# # 创建图形 - 调整整体高度以容纳标题
# fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(20, 14))
#
# # 主标题 - 字号调大
# fig.suptitle('Multidimensional Dynamic Parallel Online Scheduling (MD²POS) & Dynamic Dependency-Aware Hierarchical Reinforcement Learning (DDA-HRL) Framework',
#              fontsize=17, fontweight='bold', color=COLORS['dark'], y=0.95)  # 从16调大到17
#
# # 设置背景色和坐标范围
# for ax in [ax_left, ax_right]:
#     ax.set_facecolor(COLORS['light'])
#     ax.set_xlim(0, 14)
#     ax.set_ylim(0, 12)
#     ax.set_xticks([])
#     ax.set_yticks([])
#     for spine in ax.spines.values():
#         spine.set_visible(False)
#
#
# # ==================== 智能文字渲染函数 ====================
# def add_text_with_background(ax, x, y, text, fontsize=13, box_color='white',  # 从12调大到13
#                              text_color='black', alpha=0.9, padding=0.3,
#                              max_width=None, line_spacing=1.2):
#     lines = text.split('\n')
#
#     if max_width:
#         wrapped_lines = []
#         for line in lines:
#             words = line.split(' ')
#             current_line = ""
#             for word in words:
#                 test_line = current_line + " " + word if current_line else word
#                 text_width = len(test_line) * fontsize * 0.6
#                 if text_width > max_width and current_line:
#                     wrapped_lines.append(current_line)
#                     current_line = word
#                 else:
#                     current_line = test_line
#             if current_line:
#                 wrapped_lines.append(current_line)
#         lines = wrapped_lines
#
#     line_height = fontsize * line_spacing / 72
#     box_height = len(lines) * line_height + 2 * padding
#     if max_width:
#         box_width = min(max_width, max(len(line) for line in lines) * fontsize * 0.6) + 2 * padding
#     else:
#         max_line_length = max(len(line) for line in lines) if lines else 0
#         box_width = max_line_length * fontsize * 0.6 + 2 * padding
#
#     rect = FancyBboxPatch((x - box_width / 2, y - box_height / 2),
#                           box_width, box_height,
#                           boxstyle="round,pad=0.1",
#                           facecolor=box_color, alpha=alpha,
#                           edgecolor='none', lw=0)
#     ax.add_patch(rect)
#
#     for i, line in enumerate(lines):
#         y_offset = y + box_height / 2 - padding - (i + 0.5) * line_height
#         ax.text(x, y_offset, line, ha='center', va='center',
#                 fontsize=fontsize, color=text_color, fontweight='normal')
#
#     return rect
#
# # 左图标题 - 字号调大
# ax_left.set_title('(a) MD²POS: Dynamic Dependencies and Online Scheduling with Extended Samples',
#                   fontsize=14, fontweight='bold', pad=15, color=COLORS['primary'], y=0.92)  # 从13调大到14
#
# time_points = ['t₀', 't₁', 't₂', 't₃', 't₄', 'tₙ']
# time_x = [1.5, 3.5, 5.5, 7.5, 9.5, 11.5]
# time_y = 10.2
#
# ax_left.plot([1, 13], [time_y, time_y], color=COLORS['dark'], lw=2.5, alpha=0.8)
# for t, x in zip(time_points, time_x):
#     ax_left.plot([x, x], [time_y - 0.1, time_y + 0.1], color=COLORS['dark'], lw=2.5, alpha=0.8)
#     ax_left.text(x, time_y + 0.4, t, ha='center', fontsize=13, fontweight='bold',  # 从12调大到13
#                  color=COLORS['primary'])
#
# graph_configs = [
#     {  # t0
#         'nodes': {'A': (1.5, 8.2), 'B': (3.5, 8.2), 'C': (5.5, 8.2)},
#         'edges': [('A', 'B'), ('B', 'C')],
#         'result': "Sample 2: A done → B1/B2 branches",
#         'color': COLORS['primary'],
#         'text_pos': (3.5, 7.5)
#     },
#     {  # t1
#         'nodes': {'A': (1.5, 9.5), 'B1': (5.5, 9.8), 'B2': (5.5, 9.2), 'C': (7.5, 9.5)},
#         'edges': [('A', 'B1'), ('A', 'B2'), ('B1', 'C'), ('B2', 'C')],
#         'result': "Sample 1",
#         'color': COLORS['secondary'],
#         'text_pos': (7.5, 9)
#     },
#     {  # t2
#         'nodes': {'A': (1.5, 6.7), 'B1': (7.5, 7.0), 'B2': (7.5, 6.4), 'C1': (9.5, 7.0), 'C2': (9.5, 6.4)},
#         'edges': [('A', 'B1'), ('A', 'B2'), ('B1', 'C1'), ('B2', 'C2')],
#         'result': "Sample 3: B1/B2 done → C1/C2",
#         'color': COLORS['accent'],
#         'text_pos': (7.5, 5.8)
#     },
#     {  # t3 -
#         'nodes': {'A': (1.5, 5.2), 'B1': (3.5, 5.5), 'B2': (5.5, 4.9), 'B3': (9.5, 4.3), 'C': (11.5, 5.2)},
#         'edges': [('A', 'B1'), ('A', 'B2'), ('A', 'B3'), ('B1', 'C'), ('B2', 'C'), ('B3', 'C')],
#         'result': "Sample 4: Multi-branch analysis",
#         'color': '#8A2BE2',
#         'text_pos': (9.5, 4.75)
#     },
#     {  # t4 -
#         'nodes': {'A1': (7.5, 3.7), 'A2': (9.5, 3.1), 'B': (11.5, 3.4), 'C': (13, 3.4)},
#         'edges': [('A1', 'B'), ('A2', 'B'), ('B', 'C')],
#         'result': "Sample 5: Parallel preprocessing",
#         'color': '#FF6347',
#         'text_pos': (11.5, 2.8)
#     }
# ]
#
# for config in graph_configs:
#     # 绘制边
#     for edge in config['edges']:
#         start, end = edge
#         x1, y1 = config['nodes'][start]
#         x2, y2 = config['nodes'][end]
#         ax_left.plot([x1, x2], [y1, y2], color=config['color'], lw=2.5, alpha=0.8)
#
#     # 绘制节点
#     for node_name, (nx, ny) in config['nodes'].items():
#         ax_left.plot(nx, ny, 'o', markersize=24, markerfacecolor=config['color'],
#                      markeredgecolor=COLORS['dark'], markeredgewidth=2, alpha=0.9)
#         text = ax_left.text(nx, ny, node_name, ha='center', va='center',
#                             fontsize=10, fontweight='bold', color='white')  # 从9调大到10
#         text.set_path_effects([patheffects.withStroke(linewidth=5, foreground='black')])
#
#     # 结果文本 - 字号调大
#     add_text_with_background(ax_left, config['text_pos'][0], config['text_pos'][1],
#                              config['result'], fontsize=9, box_color='none',  # 从8调大到9
#                              text_color=config['color'], max_width=1)
#
#
# bar_positions = [1.5, 3.5, 5.5, 7.5, 9.5, 11.5, 13]
# bar_y = 1.0
# bar_width = 0.08  # 每个柱子的宽度
# bar_spacing = 0.12  # 柱子之间的间距
#
#
# node_counts = [
#     [4, 4, 4],  # t0: 三个柱子高度分别为3,2,1
#     [4, 3, 2],  # t1
#     [4, 3, 2],  # t2
#     [5, 4, 3],  # t3
#     [4, 3, 2],  # t4
#     [2, 1, 0]  # tₙ: 两个节点，一个节点，无节点
# ]
#
# # 柱状图颜色方案
# bar_colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']  # 三个柱子的颜色
#
# for i, (x_pos, counts) in enumerate(zip(bar_positions, node_counts)):
#     # 计算柱状图的总宽度
#     total_width = 3 * bar_width + 2 * bar_spacing
#     start_x = x_pos - total_width / 2
#
#     # 绘制三个柱子
#     for j in range(3):
#         if counts[j] > 0:  # 只在有节点的时候绘制柱子
#             bar_x = start_x + j * (bar_width + bar_spacing)
#             bar_height = counts[j] * 0.15  # 高度与节点数量成正比
#             bar_color = bar_colors[j]
#
#             # 绘制柱子
#             ax_left.add_patch(patches.Rectangle(
#                 (bar_x, bar_y), bar_width, bar_height,
#                 facecolor=bar_color, alpha=0.8, edgecolor=COLORS['dark'], lw=0.5
#             ))
#
#             # 在柱子顶部添加节点数量标签 - 字号调大
#             ax_left.text(bar_x + bar_width / 2, bar_y + bar_height + 0.03,
#                          str(counts[j]), ha='center', va='bottom', fontsize=7,  # 从6调大到7
#                          fontweight='bold', color=COLORS['dark'])
#
#     # 在柱状图下方添加时间点标签 - 字号调大
#     ax_left.text(x_pos, bar_y - 0.1, time_points[i], ha='center', va='top',
#                  fontsize=9, fontweight='bold', color=COLORS['primary'])  # 从8调大到9
#
#     # 在柱状图上方添加总节点数标签 - 字号调大
#     total_nodes = sum(counts)
#     ax_left.text(x_pos, bar_y + max(counts) * 0.15 + 0.1, f'Total: {total_nodes}',
#                  ha='center', va='bottom', fontsize=8, fontweight='bold',  # 从7调大到8
#                  color=COLORS['dark'],
#                  bbox=dict(boxstyle="round,pad=0.2", facecolor='white', alpha=0.8))
#
# ax_left.text(6.5, bar_y + 1.2, 'Workflow Complexity Metrics (Resource Distribution)',
#              ha='center', va='bottom', fontsize=10, fontweight='bold',  # 从9调大到10
#              color=COLORS['dark'],
#              bbox=dict(boxstyle="round,pad=0.3", facecolor='lightyellow', alpha=1))
#
# # 添加图例
# legend_elements = [
#     patches.Rectangle((0, 0), 1, 1, facecolor=bar_colors[0], alpha=0.8, label='CPU'),
#     patches.Rectangle((0, 0), 1, 1, facecolor=bar_colors[1], alpha=0.8, label='RAM'),
#     patches.Rectangle((0, 0), 1, 1, facecolor=bar_colors[2], alpha=0.8, label='DISK')
# ]
# ax_left.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(0.02, 0.08),
#                fontsize=8, framealpha=0.9)  # 从7调大到8
#
# # 资源池 - 调整位置到柱状图下方 - 字号调大
# resource_y = 0.3
# resource_width = 10
# ax_left.add_patch(patches.Rectangle((7 - resource_width / 2, resource_y - 0.3),
#                                     resource_width, 0.6,
#                                     facecolor=COLORS['resource'], alpha=0.7,
#                                     edgecolor='none'))
# ax_left.text(7, resource_y, 'Multi-dimensional Resource Pool\n(CPU, GPU, Memory, I/O, Storage, Network)',
#              ha='center', va='center', fontsize=11, fontweight='bold', color='white')  # 从10调大到11
#
#
# # ==================== 右图：DDA-HRL解决方案 ====================
# ax_right.set_title('(b) DDA-HRL: Three Core Components Architecture',
#                    fontsize=14, fontweight='bold', pad=15, color=COLORS['primary'], y=0.92)  # 从13调大到14
#
# core_components = {
#     'Dynamic Dependency Graph\n\nShared environment model\nEncodes task dependencies state\nFacilitate inter-evelcommunicafior': {
#         'position': (7, 9.5),
#         'color': COLORS['graph_node'],
#         'description': 'Shared environment model\nEncodes task dependencies\nFacilitates communication\nSupports large sample types',
#         'size': (4.5, 1.3)
#     },
#     'High-Level Meta-Controller\n\nCoarse time granularity \nSets strategic sub-goals\nLong-term planning': {
#         'position': (2.8, 5.7),  # 往左移动
#         'color': COLORS['primary'],
#         'description': 'Coarse time (ΔT=60s)\nSets strategic sub-goals\nLong-term planning\nMulti-domain aware',
#         'size': (4.5, 1.3)
#     },
#     'Low-Level Sub-Controllers\n\nFine time granularity \nExecutes specific scheduling actions\nShort-term Axecution': {
#         'position': (11.2, 5.7),  # 往右移动
#         'color': COLORS['secondary'],
#         'description': 'Fine time (ΔT=1s)\nExecutes scheduling actions\nShort-term execution\nResource-optimized',
#         'size': (4.5, 1.3)
#     }
# }
#
# for comp_name, comp_data in core_components.items():
#     x, y = comp_data['position']
#     width, height = comp_data['size']
#     ax_right.add_patch(FancyBboxPatch((x - width / 2, y - height / 2), width, height,
#                                       boxstyle="round,pad=0.2", facecolor=comp_data['color'], alpha=0.9,
#                                       edgecolor=COLORS['dark'], lw=1.5))
#     name_text = ax_right.text(x, y, comp_name, ha='center', va='center', fontsize=11,  # 从10调大到11
#                               fontweight='bold', color='white')
#     name_text.set_path_effects([patheffects.withStroke(linewidth=2, foreground='black')])
#
# desc_positions = {
#     'Dynamic Dependency Graph': (7, 9.0),
#     'High-Level Meta-Controller': (2.8, 6),
#     'Low-Level Sub-Controllers': (11.2, 4)
# }
#
# # 调整连接线位置
# connections = [
#     {'start': (7, 8.65), 'end': (2.8, 6.5), 'label': 'State\nEncoding', 'label_pos': (4.9, 8.0)},
#     {'start': (7, 8.65), 'end': (11.2, 6.5), 'label': 'Dependency\nInfo', 'label_pos': (9.1, 8.0)},
#     {'start': (5.1, 5.6), 'end': (8.8, 5.6), 'label': 'Strategic\nSub-goals', 'label_pos': (7, 5.8)},
#     {'start': (2.8, 4.9), 'end': (7, 1.8), 'label': 'Scheduling\nActions', 'label_pos': (4.8, 3)},
#     {'start': (11.2, 4.9), 'end': (7, 1.8), 'label': 'Scheduling\nActions', 'label_pos': (9.1, 3)},
#     {'start': (7, 1.8), 'end': (2.8, 4.9), 'label': 'State\nFeedback', 'label_pos': (4.9, 4.4)},
#     {'start': (7, 1.8), 'end': (11.2, 4.9), 'label': 'State\nFeedback', 'label_pos': (9.1, 4.4)}
# ]
#
# for conn in connections:
#     ax_right.plot([conn['start'][0], conn['end'][0]], [conn['start'][1], conn['end'][1]],
#                   color=COLORS['dark'], lw=2, alpha=0.7)
#     dx = conn['end'][0] - conn['start'][0]
#     dy = conn['end'][1] - conn['start'][1]
#     arrow_start = (conn['end'][0] - dx * 0.1, conn['end'][1] - dy * 0.1)
#
#     ax_right.annotate('',
#                       xy=conn['end'],
#                       xytext=arrow_start,
#                       arrowprops=dict(arrowstyle='->',
#                                       color=COLORS['dark'],
#                                       lw=2,
#                                       alpha=0.7,
#                                       shrinkA=0,
#                                       shrinkB=0))
#
#     add_text_with_background(ax_right, conn['label_pos'][0], conn['label_pos'][1],
#                              conn['label'], fontsize=10, box_color='lightyellow',  # 从9调大到10
#                              text_color=COLORS['dark'], max_width=1, padding=0.08)
#
# env_x, env_y = 7, 1.2
# ax_right.add_patch(FancyBboxPatch((env_x - 5.0, env_y - 0.4), 10, 0.8,
#                                   boxstyle="round,pad=0.2", facecolor=COLORS['success'], alpha=0.8,
#                                   edgecolor=COLORS['dark']))
# env_text = ax_right.text(env_x, env_y, 'MD²POS Environment (5 Sample Types)\nCore Innovation: Hierarchical decomposition with graph-mediated coordination', ha='center', va='center',
#                          fontsize=11, fontweight='bold', color='white')  # 从10调大到11
# env_text.set_path_effects([patheffects.withStroke(linewidth=2, foreground='black')])
#
# # 调整层级标签位置 - 字号调大
# add_text_with_background(ax_right, 1.2, 7.2, 'Strategic Layer\n(Coarse-time)',
#                          fontsize=9, box_color=COLORS['primary'], text_color='white',  # 从8调大到9
#                          max_width=1)
# add_text_with_background(ax_right, 12.5, 4.2, 'Tactical Layer\n(Fine-time)',
#                          fontsize=9, box_color=COLORS['secondary'], text_color='white',  # 从8调大到9
#                          max_width=1)
# add_text_with_background(ax_right, 1.2, 4.2,
#                          'Stratgy Layer',
#                          fontsize=9, box_color='white', text_color=COLORS['primary'],  # 从8调大到9
#                          max_width=1)
# add_text_with_background(ax_right, 12.5, 7.2,
#                          'Tactical Layer',
#                          fontsize=9, box_color='white', text_color=COLORS['secondary'],  # 从8调大到9
#                          max_width=1)
# plt.tight_layout()
# plt.subplots_adjust(wspace=0.15, top=0.90, bottom=0.05)
# plt.savefig('MD2POS_DDAHRL.eps', dpi=300, bbox_inches='tight',
#             facecolor='white', edgecolor='none')
# plt.show()
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, ConnectionPatch
import numpy as np
from matplotlib import patheffects

# ==================== 高级配色方案 ====================
COLORS = {
    'primary': '#2E86AB',  # 主蓝色 - 用于正常路径
    'secondary': '#A23B72',  # 洋红色 - 用于QC失败路径
    'accent': '#F18F01',  # 橙色 - 用于高亮和标注
    'success': '#3CBBB1',  # 青绿色 - 用于成功状态
    'dark': '#1A1A1A',  # 深色文字
    'light': '#F8F9FA',  # 浅色背景
}

# 设置全局样式
plt.rcParams.update({
    'font.size': 10,
    'font.family': 'DejaVu Sans',
    'axes.facecolor': 'white',
    'figure.facecolor': 'white'
})

# 创建图形
fig, ax = plt.subplots(1, 1, figsize=(16, 10))
ax.set_xlim(0, 16)
ax.set_ylim(0, 10)
ax.set_xticks([])
ax.set_yticks([])
for spine in ax.spines.values():
    spine.set_visible(False)

# 主标题
fig.suptitle('Figure 1: The MD²POS Challenge - Runtime-Revealed Dynamic Dependencies\n'
             '(A time-series illustration of how workflow topology evolves based on intermediate results)',
             fontsize=16, fontweight='bold', color=COLORS['dark'], y=0.95)

# ==================== 时间轴 ====================
time_points = ['t₀ (Start)', 't₁ (QC Result)', 't₂ (Execution)', 't₃ (Completion)']
time_x = [2, 6, 10, 14]
time_y = 8.5

# 绘制时间轴
ax.plot([1, 15], [time_y, time_y], color=COLORS['dark'], lw=3, alpha=0.8)
for t, x in zip(time_points, time_x):
    ax.plot([x, x], [time_y - 0.15, time_y + 0.15], color=COLORS['dark'], lw=3, alpha=0.8)
    ax.text(x, time_y + 0.4, t, ha='center', fontsize=12, fontweight='bold',
            color=COLORS['primary'])

# ==================== 三个时间点的动态工作流 ====================
workflow_configs = [
    {  # t0 - 初始线性工作流
        'time': 't₀',
        'x_pos': 2,
        'nodes': {
            'QC': (2, 6.5),
            'Align\nPass': (4, 6.5),
            'Variant\nCall': (6, 6.5)
        },
        'edges': [('QC', 'Align\nPass'), ('Align\nPass', 'Variant\nCall')],
        'description': 'Initial linear workflow assumption\nAll samples follow predetermined path',
        'color': COLORS['primary'],
        'result': None
    },
    {  # t1 - QC结果导致工作流分叉
        'time': 't₁',
        'x_pos': 6,
        'nodes': {
            'QC': (6, 6.5),
            'Align\nPass': (8, 7.0),  # 上方分支
            'Re-align\n& QC': (8, 6.0),  # 下方分支（QC失败）
            'Variant\nCall': (10, 6.5)
        },
        'edges': [
            ('QC', 'Align\nPass'), ('QC', 'Re-align\n& QC'),
            ('Align\nPass', 'Variant\nCall'), ('Re-align\n& QC', 'Variant\nCall')
        ],
        'description': 'QC results reveal dynamic branching\nWorkflow topology depends on intermediate outcomes',
        'color': COLORS['secondary'],
        'result': 'QC Score: 85 → PASS\nQC Score: 42 → FAIL'
    },
    {  # t2 - 执行过程中的动态调整
        'time': 't₂',
        'x_pos': 10,
        'nodes': {
            'Align\nPass': (10, 7.0),
            'Re-align\n& QC': (10, 6.0),
            'Variant\nCall': (12, 7.0),  # 成功路径
            'Deep\nAnalysis': (12, 6.0),  # 失败路径的深入分析
            'Report': (14, 6.5)
        },
        'edges': [
            ('Align\nPass', 'Variant\nCall'), ('Re-align\n& QC', 'Deep\nAnalysis'),
            ('Variant\nCall', 'Report'), ('Deep\nAnalysis', 'Report')
        ],
        'description': 'Runtime adaptation based on execution results\nDifferent tools and parameters for each branch',
        'color': COLORS['accent'],
        'result': 'Branch-specific resource allocation\nDynamic parallelism adjustment'
    }
]

# 绘制每个时间点的工作流
for i, config in enumerate(workflow_configs):
    # 绘制边
    for edge in config['edges']:
        start, end = edge
        x1, y1 = config['nodes'][start]
        x2, y2 = config['nodes'][end]
        ax.plot([x1, x2], [y1, y2], color=config['color'], lw=2.5, alpha=0.8, linestyle='-')

    # 绘制节点
    for node_name, (nx, ny) in config['nodes'].items():
        # 节点背景
        ax.add_patch(patches.Ellipse((nx, ny), 1.2, 0.8,
                                     facecolor=config['color'], alpha=0.9,
                                     edgecolor=COLORS['dark'], lw=2))
        # 节点文字
        ax.text(nx, ny, node_name, ha='center', va='center',
                fontsize=9, fontweight='bold', color='white')

    # 描述文本框
    desc_x = config['x_pos']
    desc_y = 4.5 if i == 1 else 4.0  # 中间的时间点描述位置稍高
    desc_bg = FancyBboxPatch((desc_x - 3, desc_y - 0.6), 6, 1.2,
                             boxstyle="round,pad=0.3", facecolor='lightyellow', alpha=0.9,
                             edgecolor=COLORS['dark'], lw=1)
    ax.add_patch(desc_bg)
    ax.text(desc_x, desc_y, config['description'], ha='center', va='center',
            fontsize=10, color=COLORS['dark'], style='italic')

    # 结果文本（仅t1和t2有）
    if config['result']:
        result_x = config['x_pos']
        result_y = 2.8 if i == 1 else 2.5
        result_bg = FancyBboxPatch((result_x - 2.5, result_y - 0.5), 5, 1.0,
                                   boxstyle="round,pad=0.2", facecolor=COLORS['success'], alpha=0.8,
                                   edgecolor=COLORS['dark'], lw=1)
        ax.add_patch(result_bg)
        ax.text(result_x, result_y, config['result'], ha='center', va='center',
                fontsize=9, color='white', fontweight='bold')

# ==================== 图例和标注 ====================
# 添加颜色图例
legend_elements = [
    patches.Patch(color=COLORS['primary'], alpha=0.9, label='Normal Execution Path'),
    patches.Patch(color=COLORS['secondary'], alpha=0.9, label='QC Failure Branch'),
    patches.Patch(color=COLORS['accent'], alpha=0.9, label='Adaptive Execution Path')
]
ax.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(0.02, 0.98),
          fontsize=10, framealpha=0.95, title='Workflow States:', title_fontsize=11)

# 核心挑战标注
challenge_text = """Key Challenge: Runtime-Revealed Dependencies
• Workflow topology evolves during execution
• Subsequent tasks depend on intermediate results  
• Static scheduling assumptions fail dramatically"""
challenge_bg = FancyBboxPatch((11.5, 0.5), 8, 1.8,
                              boxstyle="round,pad=0.3", facecolor='lightcoral', alpha=0.8,
                              edgecolor=COLORS['dark'], lw=2)
ax.add_patch(challenge_bg)
ax.text(13.5, 1.4, challenge_text, ha='left', va='top',
        fontsize=11, color=COLORS['dark'], fontweight='bold')

plt.tight_layout()
plt.savefig('MD2POS_Problem_Illustration.pdf', dpi=300, bbox_inches='tight',
            facecolor='white', edgecolor='none')
plt.show()