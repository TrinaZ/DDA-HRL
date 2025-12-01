import numpy as np
import matplotlib
matplotlib.use('TkAgg')  # Set backend
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

# 设置全局字体和样式
plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 12,
    'axes.titlesize': 14,
    'axes.labelsize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.dpi': 300
})

# 模拟实验数据
epsilon_values = np.linspace(0, 0.5, 50)  # ε范围0-0.5

# 计算模型性能指标
clean_accuracy = 0.85 - 0.3*epsilon_values - 0.8*np.exp(-15*(epsilon_values-0.15)**2)
robust_accuracy = 0.40 + 1.2*epsilon_values - 1.8*epsilon_values**2
training_stability = 0.95 - 0.6*epsilon_values**1.5 + 0.15*np.sin(15*epsilon_values)
adversarial_success = 0.05 + 0.9/(1 + np.exp(-25*(epsilon_values-0.25)))

# 创建图形和双坐标轴
fig, ax1 = plt.subplots(figsize=(10, 8))

# 左Y轴：精度指标
ax1.plot(epsilon_values, clean_accuracy, 'b-', linewidth=2.5, label='Clean Accuracy')
ax1.plot(epsilon_values, robust_accuracy, 'g--', linewidth=2.5, label='Robust Accuracy')
ax1.set_xlabel('Perturbation Strength (ε)', fontweight='bold')
ax1.set_ylabel('Accuracy', fontweight='bold')
ax1.set_ylim(0.3, 0.95)
ax1.grid(True, alpha=0.3)
ax1.legend(loc='upper left')

# 右Y轴：稳定性和对抗性成功率
ax2 = ax1.twinx()
ax2.plot(epsilon_values, training_stability, 'm-.', linewidth=2.5, label='Training Stability')
ax2.plot(epsilon_values, adversarial_success, 'r:', linewidth=2.5, label='Adversarial Success Rate')
ax2.set_ylabel('Stability & Attack Rate', fontweight='bold')
ax2.set_ylim(0, 1.0)
ax2.legend(loc='upper right')

# 标记关键区域和点
ax1.axvspan(0.25, 0.3, alpha=0.2, color='green', label='Optimal Range')
ax1.annotate('Pareto Optimal Point\n(ε=0.28)',
             xy=(0.28, 0.62),
             xytext=(0.35, 0.55),
             arrowprops=dict(arrowstyle="->", color="black", linewidth=1.5),
             bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="black", alpha=0.8))

# 添加理论解释标注
ax1.text(0.05, 0.45, "Low ε: Insufficient Perturbation\n• Limited Robustness Improvement\n• High Clean Accuracy",
         bbox=dict(facecolor='white', alpha=0.8))
ax1.text(0.4, 0.65, "High ε: Excessive Perturbation\n• Training Instability\n• Clean Accuracy Degradation",
         bbox=dict(facecolor='white', alpha=0.8))

# 添加标题和网格
plt.title('Sensitivity Analysis of Perturbation Strength (ε) in Adversarial Training',
          fontsize=16, fontweight='bold', pad=20)
fig.tight_layout()

# 保存为PDF
plt.savefig('epsilon_sensitivity.pdf', bbox_inches='tight')
plt.show()