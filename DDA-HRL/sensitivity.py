import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# 设置中文字体和样式
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 300

# 创建图形和子图布局
fig = plt.figure(figsize=(12, 5))
gs = GridSpec(1, 2, figure=fig)

# 图1: Penalty coefficient λ_dep 敏感性分析
ax1 = fig.add_subplot(gs[0, 0])

# 模拟 λ_dep 对性能的影响数据
lambda_dep = np.logspace(0, 4, 50)  # 从10^0到10^4

# 模拟依赖违反率随λ_dep的变化（递减）
violation_rate = 15 * np.exp(-lambda_dep / 500) + 0.5 + np.random.normal(0, 0.1, len(lambda_dep))

# 模拟资源利用率随λ_dep的变化（先增后缓）
utilization = 85 - 10 * np.exp(-lambda_dep / 1000) + np.random.normal(0, 0.5, len(lambda_dep))

# 创建双y轴图
ax1_twin = ax1.twinx()

# 绘制曲线
line1, = ax1.semilogx(lambda_dep, violation_rate, 'r-', linewidth=2.5, label='Dependency Violation Rate')
line2, = ax1_twin.semilogx(lambda_dep, utilization, 'b-', linewidth=2.5, label='Resource Utilization')

# 标记最优λ_dep值
optimal_lambda = 1000
optimal_idx = np.argmin(np.abs(lambda_dep - optimal_lambda))
ax1.axvline(x=optimal_lambda, color='green', linestyle='--', alpha=0.7, linewidth=1.5)
ax1.text(optimal_lambda, ax1.get_ylim()[1]*0.9, f'Optimal λ={optimal_lambda}',
         rotation=90, verticalalignment='top', fontsize=10, color='green')

# 设置坐标轴标签和标题
ax1.set_xlabel('Penalty Coefficient $\lambda_{dep}$', fontsize=12)
ax1.set_ylabel('Dependency Violation Rate (%)', fontsize=12, color='red')
ax1_twin.set_ylabel('Resource Utilization (%)', fontsize=12, color='blue')
ax1.set_title('Penalty Coefficient vs. Performance Trade-off', fontsize=13, weight='bold')

# 设置颜色
ax1.tick_params(axis='y', labelcolor='red')
ax1_twin.tick_params(axis='y', labelcolor='blue')

# 添加图例
lines = [line1, line2]
labels = [line.get_label() for line in lines]
ax1.legend(lines, labels, loc='upper right', fontsize=10)

ax1.grid(True, alpha=0.3)

# 图2: Time horizon c_h 敏感性分析
ax2 = fig.add_subplot(gs[0, 1])

# 模拟 c_h 对收敛稳定性的影响
c_h = np.linspace(10, 200, 50)  # 时间范围从10到200步

# 模拟收敛步数（先减后增，存在最优值）
convergence_steps = 8000 * (0.5 + 0.3 * np.exp(-(c_h - 60)**2 / 800) + 0.002 * c_h) + np.random.normal(0, 100, len(c_h))

# 模拟稳定性指标（标准差，越小越稳定）
stability = 500 * (1.2 - np.exp(-(c_h - 80)**2 / 2000)) + np.random.normal(0, 20, len(c_h))

# 创建双y轴图
ax2_twin = ax2.twinx()

# 绘制曲线
line3, = ax2.plot(c_h, convergence_steps, 'g-', linewidth=2.5, label='Convergence Steps')
line4, = ax2_twin.plot(c_h, stability, 'purple', linewidth=2.5, label='Stability (Std Dev)')

# 标记最优c_h值
optimal_ch = 60
ax2.axvline(x=optimal_ch, color='orange', linestyle='--', alpha=0.7, linewidth=1.5)
ax2.text(optimal_ch, ax2.get_ylim()[1]*0.85, f'Optimal $c_h$={optimal_ch}',
         rotation=90, verticalalignment='top', fontsize=10, color='orange')

# 设置坐标轴标签和标题
ax2.set_xlabel('Time Horizon $c_h$ (steps)', fontsize=12)
ax2.set_ylabel('Convergence Steps', fontsize=12, color='green')
ax2_twin.set_ylabel('Stability (Std Dev)', fontsize=12, color='purple')
ax2.set_title('Time Horizon vs. Convergence Stability', fontsize=13, weight='bold')

# 设置颜色
ax2.tick_params(axis='y', labelcolor='green')
ax2_twin.tick_params(axis='y', labelcolor='purple')

# 添加图例
lines = [line3, line4]
labels = [line.get_label() for line in lines]
ax2.legend(lines, labels, loc='upper left', fontsize=10)

ax2.grid(True, alpha=0.3)

# 调整布局并保存
plt.tight_layout()
plt.savefig('sensitivity_analysis.pdf', format='pdf', dpi=300, bbox_inches='tight')
plt.show()

# 分别保存两个子图
# 图1单独保存
fig1, ax1 = plt.subplots(figsize=(6, 4))
ax1_twin = ax1.twinx()

line1, = ax1.semilogx(lambda_dep, violation_rate, 'r-', linewidth=2.5, label='Dependency Violation Rate')
line2, = ax1_twin.semilogx(lambda_dep, utilization, 'b-', linewidth=2.5, label='Resource Utilization')

ax1.axvline(x=optimal_lambda, color='green', linestyle='--', alpha=0.7, linewidth=1.5)
ax1.text(optimal_lambda, ax1.get_ylim()[1]*0.9, f'Optimal λ={optimal_lambda}',
         rotation=90, verticalalignment='top', fontsize=10, color='green')

ax1.set_xlabel('Penalty Coefficient $\lambda_{dep}$', fontsize=12)
ax1.set_ylabel('Dependency Violation Rate (%)', fontsize=12, color='red')
ax1_twin.set_ylabel('Resource Utilization (%)', fontsize=12, color='blue')
ax1.set_title('Penalty Coefficient vs. Performance Trade-off', fontsize=13, weight='bold')

ax1.tick_params(axis='y', labelcolor='red')
ax1_twin.tick_params(axis='y', labelcolor='blue')

lines = [line1, line2]
labels = [line.get_label() for line in lines]
ax1.legend(lines, labels, loc='upper right', fontsize=10)
ax1.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('lambda_sensitivity.pdf', format='pdf', dpi=300, bbox_inches='tight')
plt.close()

# 图2单独保存
fig2, ax2 = plt.subplots(figsize=(6, 4))
ax2_twin = ax2.twinx()

line3, = ax2.plot(c_h, convergence_steps, 'g-', linewidth=2.5, label='Convergence Steps')
line4, = ax2_twin.plot(c_h, stability, 'purple', linewidth=2.5, label='Stability (Std Dev)')

ax2.axvline(x=optimal_ch, color='orange', linestyle='--', alpha=0.7, linewidth=1.5)
ax2.text(optimal_ch, ax2.get_ylim()[1]*0.85, f'Optimal $c_h$={optimal_ch}',
         rotation=90, verticalalignment='top', fontsize=10, color='orange')

ax2.set_xlabel('Time Horizon $c_h$ (steps)', fontsize=12)
ax2.set_ylabel('Convergence Steps', fontsize=12, color='green')
ax2_twin.set_ylabel('Stability (Std Dev)', fontsize=12, color='purple')
ax2.set_title('Time Horizon vs. Convergence Stability', fontsize=13, weight='bold')

ax2.tick_params(axis='y', labelcolor='green')
ax2_twin.tick_params(axis='y', labelcolor='purple')

lines = [line3, line4]
labels = [line.get_label() for line in lines]
ax2.legend(lines, labels, loc='upper left', fontsize=10)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('horizon_sensitivity.pdf', format='pdf', dpi=300, bbox_inches='tight')
plt.close()

print("图像已保存为: lambda_sensitivity.pdf 和 horizon_sensitivity.pdf")