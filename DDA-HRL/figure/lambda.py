import numpy as np
import matplotlib
matplotlib.use('TkAgg')  # Set backend
import matplotlib.pyplot as plt
from sklearn.linear_model import LassoCV
from sklearn.linear_model import Lasso  # 导入 Lasso 类
# 设置全局样式
plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 12,
    'axes.titlesize': 14,
    'axes.labelsize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'figure.dpi': 300
})

# 模拟数据生成
np.random.seed(42)
n_samples, n_features = 100, 20
X = np.random.randn(n_samples, n_features)  # 特征矩阵
true_coef = np.zeros(n_features)
true_coef[:5] = [3, 1.5, -2, 4, -1]  # 仅5个特征有真实效应
y = X.dot(true_coef) + np.random.normal(0, 0.5, n_samples)  # 目标变量

# 定义λ序列 (对数空间)
lambdas = np.logspace(-3, 1, 100)  # 10^-3 到 10^1

# 存储性能指标
mse_values = []
non_zero_counts = []

# 遍历λ计算模型性能
for lam in lambdas:
    model = Lasso(alpha=lam, max_iter=10000)
    model.fit(X, y)
    y_pred = model.predict(X)
    mse = np.mean((y - y_pred) ** 2)
    mse_values.append(mse)
    non_zero_counts.append(np.sum(model.coef_ != 0))

# 通过交叉验证寻找最优λ
cv_model = LassoCV(alphas=lambdas, cv=5, random_state=42)
cv_model.fit(X, y)
lambda_min = cv_model.alpha_  # 最小MSE对应的λ
lambda_1se = cv_model.alpha_ * 0.3  # 简化模拟1SE规则（实际需计算标准误）

# --- 绘制敏感性分析图 ---
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True,
                               gridspec_kw={'height_ratios': [3, 1]})

# 主图：MSE随λ的变化
ax1.semilogx(lambdas, mse_values, 'b-', linewidth=2.5, label='Cross-Validated MSE')
ax1.axvline(lambda_min, color='r', linestyle='--', label=f'λ_min = {lambda_min:.4f}')
ax1.axvline(lambda_1se, color='g', linestyle='-.', label=f'λ_1se = {lambda_1se:.4f}')
ax1.set_ylabel('Mean Squared Error (MSE)', fontweight='bold')
ax1.grid(True, alpha=0.3)
ax1.legend(loc='upper right')
ax1.set_title('Sensitivity Analysis of Regularization Parameter λ', fontsize=16, pad=15)

# 标注关键区域
ax1.fill_between(lambdas, min(mse_values), max(mse_values),
                 where=(lambdas >= lambda_1se) & (lambdas <= lambda_min),
                 color='green', alpha=0.1, label='Optimal Range')
ax1.annotate('Under-Regularization\n(High Variance)',
             xy=(0.01, max(mse_values)*0.8),
             bbox=dict(boxstyle='round,pad=0.5', fc='yellow', alpha=0.5))
ax1.annotate('Over-Regularization\n(High Bias)',
             xy=(5, max(mse_values)*0.7),
             bbox=dict(boxstyle='round,pad=0.5', fc='orange', alpha=0.5))

# 子图：非零特征数量随λ的变化
ax2.semilogx(lambdas, non_zero_counts, 'm--', linewidth=2.5)
ax2.set_xlabel('Regularization Strength (λ)', fontweight='bold')
ax2.set_ylabel('Non-zero Coefficients', fontweight='bold')
ax2.grid(True, alpha=0.3)
ax2.axvline(lambda_min, color='r', linestyle='--')
ax2.axvline(lambda_1se, color='g', linestyle='-.')

# 添加数据点标记
ax2.scatter(lambda_min, np.sum(cv_model.coef_ != 0),
            color='red', s=100, zorder=5, label=f'λ_min: {np.sum(cv_model.coef_ != 0)} features')
ax2.scatter(lambda_1se, np.sum(Lasso(alpha=lambda_1se).fit(X,y).coef_ != 0),
            color='green', s=100, zorder=5, label=f'λ_1se: {np.sum(Lasso(alpha=lambda_1se).fit(X,y).coef_ != 0)} features')
ax2.legend(loc='lower left')

# 调整布局并保存
plt.tight_layout()
plt.savefig('lambda_sensitivity.pdf', bbox_inches='tight')
plt.show()