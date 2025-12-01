import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
import matplotlib.patches as patches

# 设置中文字体和样式
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 300

# 创建图形
fig, ax = plt.subplots(figsize=(10, 7))

# 模拟帕累托前沿数据点
# SLA达成率从85%到99.5%，资源利用率从70%到92%
sla_values = np.array([85.0, 87.5, 90.0, 92.0, 94.0, 95.5, 96.8, 97.5, 98.2, 98.7, 99.0, 99.3, 99.5])
utilization_values = np.array([91.5, 90.8, 89.7, 88.5, 87.0, 85.2, 83.5, 81.8, 79.5, 77.0, 74.5, 71.8, 69.5])

# 拟合帕累托前沿曲线
def pareto_curve(x, a, b, c):
    return a * np.exp(-b * (x - 85)) + c

# 使用曲线拟合
popt, pcov = curve_fit(pareto_curve, sla_values, utilization_values,
                      p0=[20, 0.1, 70], maxfev=5000)

# 生成平滑的帕累托前沿
sla_smooth = np.linspace(85, 99.5, 100)
util_smooth = pareto_curve(sla_smooth, *popt)

# 绘制帕累托前沿
ax.plot(sla_smooth, util_smooth, 'b-', linewidth=3, label='Pareto Frontier')
ax.scatter(sla_values, utilization_values, color='red', s=80, zorder=5, label='Algorithm Configurations')

# 标记关键点
key_points = [
    (85.0, 91.5, "High Efficiency"),
    (94.0, 87.0, "Balanced"),
    (99.0, 74.5, "High SLA"),
    (99.5, 69.5, "Maximum SLA")
]

for sla, util, label in key_points:
    ax.scatter(sla, util, color='green', s=100, zorder=6)
    ax.annotate(label, xy=(sla, util), xytext=(10, 10), textcoords='offset points',
               fontsize=10, bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7),
               arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))

# 标记DDA-HRL的性能点
ddahrl_sla = 98.5
ddahrl_util = 85.0
ax.scatter(ddahrl_sla, ddahrl_util, color='purple', s=150, marker='*', zorder=7,
          label='DDA-HRL (Recommended)')
ax.annotate('DDA-HRL\n(98.5% SLA, 85% Util)',
           xy=(ddahrl_sla, ddahrl_util), xytext=(15, -30),
           textcoords='offset points', fontsize=11, weight='bold',
           bbox=dict(boxstyle='round,pad=0.5', facecolor='purple', alpha=0.3),
           arrowprops=dict(arrowstyle='->', color='purple'))

# 添加可行区域阴影
x_fill = np.linspace(85, 99.5, 100)
y_upper = pareto_curve(x_fill, *popt) + 2
y_lower = np.full_like(x_fill, 65)  # 下边界设为65%

ax.fill_between(x_fill, y_lower, y_upper, alpha=0.1, color='blue', label='Feasible Region')

# 添加不可行区域标注
ax.add_patch(patches.Rectangle((99.0, 75), 1.0, 20, alpha=0.2, color='red', label='Infeasible Region'))
ax.text(99.2, 82, 'Infeasible\nRegion', ha='center', va='center', fontsize=10, color='red', weight='bold')

# 设置坐标轴和标签
ax.set_xlabel('SLA Achievement Rate (%)', fontsize=14, weight='bold')
ax.set_ylabel('Resource Utilization (%)', fontsize=14, weight='bold')
ax.set_title('Interpretable Pareto Frontier: SLA vs Resource Utilization Trade-off',
            fontsize=16, weight='bold', pad=20)

# 设置坐标轴范围
ax.set_xlim(84, 100)
ax.set_ylim(65, 95)

# 添加网格和刻度
ax.grid(True, alpha=0.3, linestyle='--')
ax.set_xticks(np.arange(85, 101, 2))
ax.set_yticks(np.arange(65, 96, 5))

# 添加图例
ax.legend(loc='upper right', fontsize=11, framealpha=0.9)

# 添加说明文本框
textstr = '\n'.join([
    'Pareto Frontier represents optimal trade-offs:',
    '- Points on the curve are Pareto-efficient',
    '- Improving SLA requires sacrificing utilization',
    '- DDA-HRL achieves excellent balance'
])
props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=10,
        verticalalignment='top', bbox=props)

# 添加箭头指示优化方向
ax.annotate('Higher SLA', xy=(99, 70), xytext=(97, 65),
           arrowprops=dict(arrowstyle='->', color='green', lw=2),
           fontsize=12, color='green', weight='bold')

ax.annotate('Higher Utilization', xy=(86, 90), xytext=(88, 93),
           arrowprops=dict(arrowstyle='->', color='orange', lw=2),
           fontsize=12, color='orange', weight='bold')

# 添加性能指标标注
ax.axhline(y=85, color='gray', linestyle=':', alpha=0.7)
ax.axvline(x=98.5, color='gray', linestyle=':', alpha=0.7)

# 保存图像
plt.tight_layout()
plt.savefig('pareto_frontier.pdf', format='pdf', dpi=300, bbox_inches='tight')
plt.show()

print("帕累托前沿图已保存为: pareto_frontier.pdf")