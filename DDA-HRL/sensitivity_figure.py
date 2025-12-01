# 生成敏感性分析图表 (lambda_sensitivity.pdf)
import matplotlib.pyplot as plt
import numpy as np

# 参数敏感性数据
lambda_values = [10**1, 10**2, 10**3, 10**4, 10**5]
performance = [72.3, 85.6, 94.2, 91.8, 83.4]  # 综合性能分数
violation_rates = [8.7, 4.2, 0.5, 0.3, 0.2]    # 依赖违反率

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# 左图：性能 vs 惩罚系数
ax1.semilogx(lambda_values, performance, 'bo-', linewidth=2, markersize=8)
ax1.axvline(x=1000, color='red', linestyle='--', alpha=0.7, label='Optimal λ=10³')
ax1.set_xlabel('Penalty Coefficient (λ)')
ax1.set_ylabel('Overall Performance Score')
ax1.set_title('Penalty Coefficient Optimization')
ax1.grid(True, alpha=0.3)
ax1.legend()

# 右图：违反率 vs 惩罚系数
ax2.semilogx(lambda_values, violation_rates, 'ro-', linewidth=2, markersize=8)
ax2.axvline(x=1000, color='red', linestyle='--', alpha=0.7, label='Optimal λ=10³')
ax2.set_xlabel('Penalty Coefficient (λ)')
ax2.set_ylabel('Dependency Violation Rate (%)')
ax2.set_title('Constraint Satisfaction Trade-off')
ax2.grid(True, alpha=0.3)
ax2.legend()

plt.tight_layout()
plt.savefig('lambda_sensitivity.pdf', bbox_inches='tight', dpi=300)
plt.close()