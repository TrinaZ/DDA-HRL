import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.path import Path
import numpy as np

# 设置中文字体支持（如果需要显示中文）
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def create_dda_hrl_framework():
    fig, ax = plt.subplots(figsize=(14, 10))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis('off')

    # 颜色定义
    colors = {
        'environment': '#FFE4E1',  # 浅粉色
        'subcontroller': '#E6E6FA',  # 浅紫色
        'metacontroller': '#F0F8FF',  # 浅蓝色
        'constraints': '#FFFACD',  # 浅黄色
        'arrow': '#2F4F4F',  # 深灰色
        'text': '#000000'  # 黑色
    }

    # 1. 环境层 (底部)
    env_box = patches.Rectangle((1, 1), 8, 2, linewidth=2, edgecolor='black',
                                facecolor=colors['environment'], alpha=0.8)
    ax.add_patch(env_box)
    ax.text(5, 2, 'Genomic Workflow Environment\nDynamic Task Dependencies\nG = (V, E, A)',
            ha='center', va='center', fontsize=12, fontweight='bold')

    # 2. Sub-Controller 层 (中间)
    sub_box = patches.Rectangle((1.5, 4), 7, 2, linewidth=2, edgecolor='black',
                                facecolor=colors['subcontroller'], alpha=0.8)
    ax.add_patch(sub_box)
    ax.text(5, 5,
            'Sub-Controller (Tactical Layer)\n• GNN Encoder\n• State Representation: sₜ = (s_res, s_task, s_sys)\n• Action Selection: aₜ = (a_disc, a_cont)',
            ha='center', va='center', fontsize=11)

    # 3. Meta-Controller 层 (顶部)
    meta_box = patches.Rectangle((2, 7), 6, 2, linewidth=2, edgecolor='black',
                                 facecolor=colors['metacontroller'], alpha=0.8)
    ax.add_patch(meta_box)
    ax.text(5, 8,
            'Meta-Controller (Strategic Layer)\n• LSTM (Temporal Processing)\n• Policy Network: Global Policy π\n• Value Network: V(s) Evaluation',
            ha='center', va='center', fontsize=11)

    # 4. 约束框 (右侧)
    constraint_box = patches.Rectangle((8, 4), 1.5, 3, linewidth=2, edgecolor='black',
                                       facecolor=colors['constraints'], alpha=0.8, linestyle='--')
    ax.add_patch(constraint_box)
    ax.text(8.75, 5.5, 'Clinical Constraints\nTAT ≤ 8 hours',
            ha='center', va='center', fontsize=11, rotation=90)

    # 5. 箭头连接
    # 环境 -> Sub-Controller
    ax.arrow(5, 3.2, 0, 0.7, head_width=0.15, head_length=0.15,
             fc=colors['arrow'], ec=colors['arrow'], linewidth=2)
    ax.text(5.2, 3.5, 'Dynamic Dependency Graph', fontsize=10, ha='left')

    # Sub-Controller -> 环境
    ax.arrow(5, 3.9, 0, -0.5, head_width=0.15, head_length=0.15,
             fc=colors['arrow'], ec=colors['arrow'], linewidth=2, linestyle='--')
    ax.text(5.2, 3.7, 'Control Signals\nTask Dispatch', fontsize=10, ha='left')

    # Sub-Controller -> Meta-Controller
    ax.arrow(5, 6.2, 0, 0.7, head_width=0.15, head_length=0.15,
             fc=colors['arrow'], ec=colors['arrow'], linewidth=2)
    ax.text(5.2, 6.5, 'Abstract State Information', fontsize=10, ha='left')

    # Meta-Controller -> Sub-Controller
    ax.arrow(5, 6.8, 0, -0.5, head_width=0.15, head_length=0.15,
             fc=colors['arrow'], ec=colors['arrow'], linewidth=2, linestyle='--')
    ax.text(5.2, 6.3, 'Resource Allocation\nCPU/RAM/Disk', fontsize=10, ha='left')

    # 约束 -> Meta-Controller
    ax.arrow(8.5, 7.5, -1.3, 0, head_width=0.15, head_length=0.15,
             fc=colors['arrow'], ec=colors['arrow'], linewidth=2, linestyle=':')
    ax.text(7.8, 7.7, 'Constraint Influence', fontsize=10, ha='center')

    # 约束 -> Sub-Controller
    ax.arrow(8.5, 4.5, -1.8, 0, head_width=0.15, head_length=0.15,
             fc=colors['arrow'], ec=colors['arrow'], linewidth=2, linestyle=':')
    ax.text(7.3, 4.7, 'Constraint Influence', fontsize=10, ha='center')

    # 标题
    ax.text(5, 9.5, 'DDA-HRL Framework: Dynamic Dependency-Aware Hierarchical Reinforcement Learning',
            ha='center', va='center', fontsize=14, fontweight='bold')

    # 图例
    legend_elements = [
        patches.Patch(facecolor=colors['environment'], edgecolor='black', label='Environment Layer'),
        patches.Patch(facecolor=colors['subcontroller'], edgecolor='black', label='Tactical Layer'),
        patches.Patch(facecolor=colors['metacontroller'], edgecolor='black', label='Strategic Layer'),
        patches.Patch(facecolor=colors['constraints'], edgecolor='black', linestyle='--', label='Constraints'),
        patches.Arrow(0, 0, 0, 0, color=colors['arrow'], linewidth=2, label='Data Flow'),
        patches.Arrow(0, 0, 0, 0, color=colors['arrow'], linewidth=2, linestyle='--', label='Control Flow'),
        patches.Arrow(0, 0, 0, 0, color=colors['arrow'], linewidth=2, linestyle=':', label='Constraint Influence')
    ]

    ax.legend(handles=legend_elements, loc='lower center', bbox_to_anchor=(0.5, -0.05),
              ncol=4, fontsize=10, frameon=False)

    plt.tight_layout()
    plt.savefig('DDA_HRL_Framework.png', dpi=300, bbox_inches='tight', pad_inches=0.5)
    plt.savefig('DDA_HRL_Framework.pdf', bbox_inches='tight', pad_inches=0.5)
    plt.show()

    return fig


# 生成图表
create_dda_hrl_framework()
print("DDA-HRL框架图已生成: DDA_HRL_Framework.png 和 DDA_HRL_Framework.pdf")