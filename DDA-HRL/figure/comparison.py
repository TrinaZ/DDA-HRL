import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# 设置中文字体支持（如果需要显示中文）
plt.rcParams['font.sans-serif'] = ['SimHei']  # 使用黑体
plt.rcParams['axes.unicode_minus'] = False    # 正确显示负号

# 创建数据
algorithms = ['HEFT', 'Genetic Algorithm', 'PPO', 'DDAHRL (Ours)']
dependency_violation = [12.34, 8.92, 5.67, 0.48]
resource_utilization = [76.45, 81.23, 85.45, 89.72]
makespan = [1856, 1734, 1623, 1538]

# 创建带子图的图形
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle('Algorithm Performance Comparison (200 Samples)', fontsize=16, fontweight='bold')

# 子图1: 依赖违反率比较
axes[0].bar(algorithms, dependency_violation, color=['lightblue', 'lightgreen', 'orange', 'red'])
axes[0].set_title('Dependency Violation Rate (%)')
axes[0].set_ylabel('Violation Rate (%)')
axes[0].tick_params(axis='x', rotation=45)
# 在条形上添加数值标签
for i, v in enumerate(dependency_violation):
    axes[0].text(i, v + 0.2, str(v), ha='center', va='bottom')

# 子图2: 资源利用率比较
axes[1].bar(algorithms, resource_utilization, color=['lightblue', 'lightgreen', 'orange', 'red'])
axes[1].set_title('Resource Utilization (%)')
axes[1].set_ylabel('Utilization (%)')
axes[1].tick_params(axis='x', rotation=45)
for i, v in enumerate(resource_utilization):
    axes[1].text(i, v + 0.2, str(v), ha='center', va='bottom')

# 子图3: 完成时间比较
axes[2].bar(algorithms, makespan, color=['lightblue', 'lightgreen', 'orange', 'red'])
axes[2].set_title('Makespan (minutes)')
axes[2].set_ylabel('Time (min)')
axes[2].tick_params(axis='x', rotation=45)
for i, v in enumerate(makespan):
    axes[2].text(i, v + 20, str(v), ha='center', va='bottom')

# 调整布局
plt.tight_layout()
plt.show()

# 可选: 保存图像
# plt.savefig('performance_comparison.png', dpi=300, bbox_inches='tight')