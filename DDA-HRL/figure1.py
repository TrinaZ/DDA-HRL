import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, ConnectionPatch
import numpy as np

# ==================== 专业配色方案 ====================
COLORS = {
    'meta_controller': '#2E86AB',  # 元控制器 - 蓝色
    'sub_controllers': '#A23B72',  # 子控制器 - 洋红色
    'environment': '#F18F01',  # 环境 - 橙色
    'experience': '#3CBBB1',  # 经验缓冲区 - 青色
    'graph': '#6A4C93',  # 动态图 - 紫色
    'dark': '#1A1A1A',
    'light': '#F8F9FA',
}

plt.rcParams.update({
    'font.size': 10,
    'font.family': 'DejaVu Sans',
})

# 创建图形
fig, ax = plt.subplots(1, 1, figsize=(14, 10))
ax.set_xlim(0, 12)
ax.set_ylim(0, 10)
ax.set_xticks([])
ax.set_yticks([])
for spine in ax.spines.values():
    spine.set_visible(False)

# 主标题
fig.suptitle('Figure 2: DDA-HRL Framework - Temporal Interaction Diagram\n'
             '(Strategic-tactical coordination through dynamic graph mediation)',
             fontsize=15, fontweight='bold', color=COLORS['dark'], y=0.95)

# ==================== 组件定义 ====================
components = {
    'Meta-Controller': {'pos': (2, 8), 'color': COLORS['meta_controller'], 'width': 2.0},
    'Dynamic Graph': {'pos': (6, 8), 'color': COLORS['graph'], 'width': 2.0},
    'Sub-Controllers': {'pos': (10, 8), 'color': COLORS['sub_controllers'], 'width': 2.0},
    'Environment': {'pos': (6, 2), 'color': COLORS['environment'], 'width': 3.0},
    'Experience Buffer': {'pos': (3, 5), 'color': COLORS['experience'], 'width': 1.8},
}

# 绘制组件框
for name, props in components.items():
    x, y = props['pos']
    width = props['width']
    height = 0.8

    # 组件框
    rect = FancyBboxPatch((x - width / 2, y - height / 2), width, height,
                          boxstyle="round,pad=0.2", facecolor=props['color'], alpha=0.9,
                          edgecolor=COLORS['dark'], lw=1.5)
    ax.add_patch(rect)

    # 组件标签
    ax.text(x, y, name, ha='center', va='center', fontsize=11,
            fontweight='bold', color='white')

# ==================== 交互时序 ====================
# 1. 战略规划阶段
ax.text(6, 7.3, 'Strategic Planning Phase (ΔT = 60s)', ha='center', va='center',
        fontsize=12, fontweight='bold', color=COLORS['dark'],
        bbox=dict(boxstyle="round,pad=0.3", facecolor='lightyellow', alpha=0.9))

# 元控制器 → 动态图（制定策略）
ax.annotate('', xy=(6, 7.6), xytext=(2, 7.6),
            arrowprops=dict(arrowstyle='->', color=COLORS['meta_controller'],
                            lw=2, alpha=0.8, shrinkA=5, shrinkB=5))
ax.text(4, 7.7, 'Set Strategic\nSub-goals', ha='center', va='bottom', fontsize=9,
        fontweight='bold', color=COLORS['meta_controller'])

# 动态图 → 子控制器（传递指令）
ax.annotate('', xy=(10, 7.6), xytext=(6, 7.6),
            arrowprops=dict(arrowstyle='->', color=COLORS['graph'],
                            lw=2, alpha=0.8, shrinkA=5, shrinkB=5))
ax.text(8, 7.7, 'Dispatch Tactical\nDirectives', ha='center', va='bottom', fontsize=9,
        fontweight='bold', color=COLORS['graph'])

# 2. 战术执行阶段
ax.text(6, 6.8, 'Tactical Execution Phase (ΔT = 1s)', ha='center', va='center',
        fontsize=12, fontweight='bold', color=COLORS['dark'],
        bbox=dict(boxstyle="round,pad=0.3", facecolor='lightblue', alpha=0.9))

# 子控制器 → 环境（执行动作）
ax.annotate('', xy=(6, 5.2), xytext=(10, 6.4),
            arrowprops=dict(arrowstyle='->', color=COLORS['sub_controllers'],
                            lw=2, alpha=0.8, shrinkA=5, shrinkB=5))
ax.text(8, 5.8, 'Execute Scheduling\nActions', ha='center', va='center', fontsize=9,
        fontweight='bold', color=COLORS['sub_controllers'])

# 环境 → 经验缓冲区（收集经验）
ax.annotate('', xy=(3, 5), xytext=(6, 4.8),
            arrowprops=dict(arrowstyle='->', color=COLORS['environment'],
                            lw=2, alpha=0.8, shrinkA=5, shrinkB=5))
ax.text(4.5, 4.9, 'Store Experience\n(s, a, r, s′)', ha='center', va='center', fontsize=9,
        fontweight='bold', color=COLORS['environment'])

# 3. 学习优化阶段
ax.text(6, 4.3, 'Learning & Optimization Phase (Every 10 Generations)', ha='center', va='center',
        fontsize=12, fontweight='bold', color=COLORS['dark'],
        bbox=dict(boxstyle="round,pad=0.3", facecolor='lightgreen', alpha=0.9))

# 经验缓冲区 → 动态图（采样数据）
ax.annotate('', xy=(6, 4.6), xytext=(3, 4.6),
            arrowprops=dict(arrowstyle='->', color=COLORS['experience'],
                            lw=2, alpha=0.8, shrinkA=5, shrinkB=5))
ax.text(4.5, 4.7, 'Sample Batch\nExperiences', ha='center', va='bottom', fontsize=9,
        fontweight='bold', color=COLORS['experience'])

# 动态图 → 元控制器（反馈更新）
ax.annotate('', xy=(2, 4.6), xytext=(6, 4.6),
            arrowprops=dict(arrowstyle='->', color=COLORS['graph'],
                            lw=2, alpha=0.8, shrinkA=5, shrinkB=5))
ax.text(4, 4.7, 'Update Policy\nParameters', ha='center', va='bottom', fontsize=9,
        fontweight='bold', color=COLORS['graph'])

# ==================== 关键机制标注 ====================
mechanisms = [
    {'pos': (2, 3.5), 'text': 'Strategic Planning\n• Long-horizon optimization\n• Graph-level reasoning',
     'color': COLORS['meta_controller']},
    {'pos': (6, 3.5), 'text': 'Graph Mediation\n• Dynamic dependency tracking\n• Inter-level coordination',
     'color': COLORS['graph']},
    {'pos': (10, 3.5), 'text': 'Tactical Execution\n• Real-time scheduling\n• Resource allocation',
     'color': COLORS['sub_controllers']},
]

for mech in mechanisms:
    x, y = mech['pos']
    bg = FancyBboxPatch((x - 1.8, y - 1.0), 3.6, 2.0,
                        boxstyle="round,pad=0.2", facecolor='white', alpha=0.9,
                        edgecolor=mech['color'], lw=2)
    ax.add_patch(bg)
    ax.text(x, y, mech['text'], ha='center', va='center', fontsize=9,
            color=COLORS['dark'], fontweight='bold')

plt.tight_layout()
plt.savefig('DDAHRL_Interaction_Sequence.pdf', dpi=300, bbox_inches='tight')
plt.show()