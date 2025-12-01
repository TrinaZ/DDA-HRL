import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, Circle
import matplotlib.patheffects as patheffects
import numpy as np
from matplotlib import colors as mcolors

# 设置专业配色方案
COLORS = {
    'strategic': '#2E86AB',  # 战略层蓝色
    'tactical': '#A23B72',  # 战术层洋红色
    'dynamic_graph': '#6A4C93',  # 动态图紫色
    'decision': '#F18F01',  # 决策点橙色
    'success': '#3CBBB1',  # 成功绿色
    'warning': '#FF6B6B',  # 警告红色
    'resource': '#8AC926',  # 资源绿色
    'monitoring': '#45B7D1',  # 监控青色
    'dark': '#1A1A1A',  # 深色文字
    'light': '#F8F9FA',  # 浅色背景
}

# 创建图形
fig, ax = plt.subplots(1, 1, figsize=(18, 14))
ax.set_xlim(0, 16)
ax.set_ylim(0, 13)
ax.set_facecolor(COLORS['light'])
ax.set_xticks([])
ax.set_yticks([])

# 移除边框
for spine in ax.spines.values():
    spine.set_visible(False)

# 主标题
fig.suptitle(
    'Hierarchical Clinical Data Processing: Strategic-Tactical Decision Layers with Dynamic Graph Coordination',
    fontsize=16, fontweight='bold', color=COLORS['dark'], y=0.95)


# ==================== 智能文字渲染函数 ====================
def add_text_with_background(ax, x, y, text, fontsize=10, box_color='white',
                             text_color='black', alpha=0.9, padding=0.3,
                             max_width=None, box_style="round,pad=0.2"):
    """添加带背景的文字"""
    lines = text.split('\n')

    if max_width:
        wrapped_lines = []
        for line in lines:
            words = line.split(' ')
            current_line = ""
            for word in words:
                test_line = current_line + " " + word if current_line else word
                text_width = len(test_line) * fontsize * 0.6
                if text_width > max_width and current_line:
                    wrapped_lines.append(current_line)
                    current_line = word
                else:
                    current_line = test_line
            if current_line:
                wrapped_lines.append(current_line)
        lines = wrapped_lines

    line_height = fontsize * 1.2 / 72
    box_height = len(lines) * line_height + 2 * padding
    max_line_length = max(len(line) for line in lines) if lines else 0
    box_width = max_line_length * fontsize * 0.6 + 2 * padding

    rect = FancyBboxPatch((x - box_width / 2, y - box_height / 2), box_width, box_height,
                          boxstyle=box_style, facecolor=box_color, alpha=alpha,
                          edgecolor='none')
    ax.add_patch(rect)

    for i, line in enumerate(lines):
        y_offset = y + box_height / 2 - padding - (i + 0.5) * line_height
        ax.text(x, y_offset, line, ha='center', va='center',
                fontsize=fontsize, color=text_color, fontweight='normal')

    return rect


# ==================== 战略层（高层决策） ====================
strategic_layer_y = 11.5
ax.axhspan(10.5, 12.5, alpha=0.1, color=COLORS['strategic'])
ax.text(1.0, strategic_layer_y, '⚡', fontsize=20, ha='center', va='center',
        color=COLORS['strategic'])
ax.text(1.8, strategic_layer_y, 'Strategic Layer (High-Level)',
        fontsize=12, fontweight='bold', color=COLORS['strategic'], ha='left', va='center')

# 战略层组件
strategic_components = [
    (4.0, strategic_layer_y, 'Goal Setting\nLong-term Planning (ΔT=60s)'),
    (7.0, strategic_layer_y, 'Resource Allocation Strategy\nMulti-domain Optimization'),
    (10.5, strategic_layer_y, 'Priority Management\nQoS & SLA Enforcement'),
    (13.5, strategic_layer_y, 'Dynamic Dependency Graph\nGlobal State Coordination')
]

for x, y, text in strategic_components:
    add_text_with_background(ax, x, y, text, fontsize=9,
                             box_color=COLORS['strategic'], text_color='white',
                             max_width=15, padding=0.2)

# ==================== 战术层（低层决策） ====================
tactical_layer_y = 9.8
ax.axhspan(8.8, 10.8, alpha=0.1, color=COLORS['tactical'])
ax.text(1.0, tactical_layer_y, '⚡', fontsize=20, ha='center', va='center',
        color=COLORS['tactical'])
ax.text(1.8, tactical_layer_y, 'Tactical Layer (Low-Level)',
        fontsize=12, fontweight='bold', color=COLORS['tactical'], ha='left', va='center')

# 战术层组件
tactical_components = [
    (4.0, tactical_layer_y, 'Real-time Scheduling\nShort-term Execution (Δt=1s)'),
    (7.0, tactical_layer_y, 'Resource Instantiation\nFine-grained Control'),
    (10.5, tactical_layer_y, 'Task Dispatch\nLoad Balancing'),
    (13.5, tactical_layer_y, 'Local Optimization\nPerformance Tuning')
]

for x, y, text in tactical_components:
    add_text_with_background(ax, x, y, text, fontsize=9,
                             box_color=COLORS['tactical'], text_color='white',
                             max_width=15, padding=0.2)

# ==================== 动态依赖图核心 ====================
dynamic_graph_x, dynamic_graph_y = 8.0, 7.5
graph_core = Circle((dynamic_graph_x, dynamic_graph_y), 1.2,
                    facecolor=COLORS['dynamic_graph'], alpha=0.9,
                    edgecolor=COLORS['dark'], linewidth=2)
ax.add_patch(graph_core)

# 动态图核心文本
ax.text(dynamic_graph_x, dynamic_graph_y + 0.3, '🔄', fontsize=24,
        ha='center', va='center', color='white')
ax.text(dynamic_graph_x, dynamic_graph_y, 'Dynamic\nDependency\nGraph',
        ha='center', va='center', fontsize=10, fontweight='bold',
        color='white', linespacing=1.2)

# 动态图连接节点
graph_nodes = [
    (dynamic_graph_x - 2.5, dynamic_graph_y + 1.0, 'Task\nTopology'),
    (dynamic_graph_x + 2.5, dynamic_graph_y + 1.0, 'Resource\nMapping'),
    (dynamic_graph_x - 2.5, dynamic_graph_y - 1.0, 'Dependency\nConstraints'),
    (dynamic_graph_x + 2.5, dynamic_graph_y - 1.0, 'State\nHistory')
]

for x, y, label in graph_nodes:
    node = Circle((x, y), 0.6, facecolor=COLORS['dynamic_graph'], alpha=0.7,
                  edgecolor=COLORS['dark'], linewidth=1.5)
    ax.add_patch(node)
    ax.text(x, y, label, ha='center', va='center', fontsize=8,
            fontweight='bold', color='white')

    # 连接到中心
    ax.plot([x, dynamic_graph_x], [y, dynamic_graph_y], color=COLORS['dynamic_graph'],
            lw=2, alpha=0.6)

# ==================== 工作流处理步骤 ====================
workflow_steps = [
    (2.0, 6.0, 'Sample\nIngestion', COLORS['strategic']),
    (4.0, 6.0, 'Quality\nControl', COLORS['tactical']),
    (6.0, 6.0, 'Data\nPreprocessing', COLORS['tactical']),
    (8.0, 6.0, 'Analysis\nPipeline', COLORS['strategic']),
    (10.0, 6.0, 'Result\nValidation', COLORS['tactical']),
    (12.0, 6.0, 'Report\nGeneration', COLORS['strategic']),
    (14.0, 6.0, 'Delivery &\nArchiving', COLORS['tactical'])
]

for x, y, label, color in workflow_steps:
    step_box = FancyBboxPatch((x - 0.8, y - 0.4), 1.6, 0.8, boxstyle="round,pad=0.1",
                              facecolor=color, alpha=0.8, edgecolor=COLORS['dark'])
    ax.add_patch(step_box)
    ax.text(x, y, label, ha='center', va='center', fontsize=9,
            fontweight='bold', color='white')

# 连接工作流步骤
for i in range(len(workflow_steps) - 1):
    x1, y1 = workflow_steps[i][0], workflow_steps[i][1]
    x2, y2 = workflow_steps[i + 1][0], workflow_steps[i + 1][1]
    ax.annotate('', xy=(x2 - 0.8, y2), xytext=(x1 + 0.8, y1),
                arrowprops=dict(arrowstyle='->', color=COLORS['dark'], lw=1.5))

# ==================== 决策点标识 ====================
decision_points = [
    (3.0, 5.0, 'Strategic Decision:\nResource Allocation'),
    (5.0, 5.0, 'Tactical Decision:\nTask Prioritization'),
    (7.0, 5.0, 'Graph-mediated:\nDependency Resolution'),
    (9.0, 5.0, 'Strategic Decision:\nQoS Adjustment'),
    (11.0, 5.0, 'Tactical Decision:\nError Handling'),
    (13.0, 5.0, 'Strategic Decision:\nDelivery Optimization')
]

for x, y, label in decision_points:
    # 决策点菱形
    diamond_points = np.array([[x, y + 0.2], [x + 0.3, y], [x, y - 0.2], [x - 0.3, y]])
    diamond = patches.Polygon(diamond_points, facecolor=COLORS['decision'], alpha=0.9)
    ax.add_patch(diamond)

    # 决策标签
    add_text_with_background(ax, x, y - 0.5, label, fontsize=7,
                             box_color='lightyellow', text_color=COLORS['dark'],
                             max_width=12, padding=0.15)

# ==================== 层级间通信箭头 ====================
# 战略层到动态图
ax.annotate('', xy=(dynamic_graph_x, dynamic_graph_y + 1.0),
            xytext=(7.0, strategic_layer_y - 0.3),
            arrowprops=dict(arrowstyle='->', color=COLORS['strategic'], lw=2,
                            connectionstyle="arc3,rad=0.2"))
add_text_with_background(ax, 7.0, 10.8, 'Strategic\nGoals', fontsize=7,
                         box_color=COLORS['strategic'], text_color='white')

# 动态图到战术层
ax.annotate('', xy=(6.0, tactical_layer_y - 0.3),
            xytext=(dynamic_graph_x - 1.0, dynamic_graph_y - 0.8),
            arrowprops=dict(arrowstyle='->', color=COLORS['tactical'], lw=2,
                            connectionstyle="arc3,rad=-0.2"))
add_text_with_background(ax, 6.0, 9.0, 'Execution\nPlans', fontsize=7,
                         box_color=COLORS['tactical'], text_color='white')

# 战术层反馈到动态图
ax.annotate('', xy=(dynamic_graph_x + 1.0, dynamic_graph_y - 0.8),
            xytext=(10.0, tactical_layer_y - 0.3),
            arrowprops=dict(arrowstyle='->', color=COLORS['monitoring'], lw=2,
                            connectionstyle="arc3,rad=0.2", linestyle='--'))
add_text_with_background(ax, 10.0, 9.0, 'State\nFeedback', fontsize=7,
                         box_color=COLORS['monitoring'], text_color='white')

# 动态图反馈到战略层
ax.annotate('', xy=(10.5, strategic_layer_y - 0.3),
            xytext=(dynamic_graph_x + 1.0, dynamic_graph_y + 0.8),
            arrowprops=dict(arrowstyle='->', color=COLORS['strategic'], lw=2,
                            connectionstyle="arc3,rad=-0.2", linestyle='--'))
add_text_with_background(ax, 10.5, 10.8, 'Performance\nMetrics', fontsize=7,
                         box_color=COLORS['strategic'], text_color='white')

# ==================== 时间尺度标注 ====================
time_scale_x, time_scale_y = 15.0, 11.5
add_text_with_background(ax, time_scale_x, time_scale_y,
                         'Strategic Time Scale\nΔT = 60 seconds\n(Long-term Planning)',
                         fontsize=8, box_color=COLORS['strategic'], text_color='white')

time_scale_x, time_scale_y = 15.0, 9.8
add_text_with_background(ax, time_scale_x, time_scale_y,
                         'Tactical Time Scale\nΔt = 1 second\n(Real-time Execution)',
                         fontsize=8, box_color=COLORS['tactical'], text_color='white')

# ==================== 关键特性说明 ====================
features = [
    (2.0, 3.0,
     'Hierarchical Decomposition\n• Strategic layer sets goals\n• Tactical layer executes actions\n• Clear separation of concerns'),
    (6.0, 3.0,
     'Dynamic Graph Coordination\n• Real-time dependency tracking\n• Adaptive workflow restructuring\n• Stateful decision making'),
    (10.0, 3.0,
     'Multi-timescale Optimization\n• Strategic: 60s planning horizon\n• Tactical: 1s execution cycle\n• Coordinated adaptation'),
    (14.0, 3.0,
     'Feedback-driven Adaptation\n• Continuous performance monitoring\n• Real-time strategy adjustment\n• Failure recovery mechanisms')
]

for x, y, text in features:
    add_text_with_background(ax, x, y, text, fontsize=8,
                             box_color='lightyellow', text_color=COLORS['dark'],
                             max_width=16, padding=0.3)

# ==================== 图例说明 ====================
legend_elements = [
    patches.Rectangle((0, 0), 1, 1, facecolor=COLORS['strategic'], alpha=0.9,
                      label='Strategic Decisions (ΔT=60s)'),
    patches.Rectangle((0, 0), 1, 1, facecolor=COLORS['tactical'], alpha=0.9,
                      label='Tactical Decisions (Δt=1s)'),
    patches.Circle((0.5, 0.5), 0.5, facecolor=COLORS['dynamic_graph'], alpha=0.9,
                   label='Dynamic Dependency Graph'),
    patches.Polygon(np.array([[0, 0.5], [1, 0.5], [0.5, 0]]),
                    facecolor=COLORS['decision'], alpha=0.9, label='Decision Points'),
    patches.FancyArrow(0, 0, 1, 0, facecolor=COLORS['strategic'],
                       label='Strategic Communication'),
    patches.FancyArrow(0, 0, 1, 0, facecolor=COLORS['tactical'],
                       label='Tactical Communication')
]

ax.legend(handles=legend_elements, loc='lower center',
          bbox_to_anchor=(0.5, 0.02), ncol=3, fontsize=8,
          framealpha=0.9, title='Architecture Legend', title_fontsize=9)

# ==================== 性能指标面板 ====================
metrics_panel_x, metrics_panel_y = 8.0, 1.5
metrics_box = FancyBboxPatch((metrics_panel_x - 3.0, metrics_panel_y - 0.8), 6.0, 1.6,
                             boxstyle="round,pad=0.2", facecolor='white', alpha=0.9,
                             edgecolor=COLORS['dark'], linewidth=1)
ax.add_patch(metrics_box)

metrics_text = [
    (metrics_panel_x - 1.5, metrics_panel_y + 0.3, 'Performance Metrics:'),
    (metrics_panel_x - 1.5, metrics_panel_y + 0.0, '• Dependency Violation Rate: 0.48% (vs 12.34% baseline)'),
    (metrics_panel_x - 1.5, metrics_panel_y - 0.3, '• Resource Utilization: 89.72% (vs 76.45% baseline)'),
    (metrics_panel_x - 1.5, metrics_panel_y - 0.6, '• Decision Latency: Strategic<100ms, Tactical<10ms')
]

for x, y, text in metrics_text:
    ax.text(x, y, text, ha='left', va='center', fontsize=8, color=COLORS['dark'])

plt.tight_layout()
plt.savefig('hierarchical_clinical_workflow.png', dpi=300, bbox_inches='tight',
            facecolor='white', edgecolor='none')
plt.show()

print("Hierarchical clinical workflow diagram with strategic-tactical layers has been generated!")
print("File saved as: hierarchical_clinical_workflow.png")