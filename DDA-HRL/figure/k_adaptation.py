import numpy as np
import matplotlib
matplotlib.use('TkAgg')  # Set backend
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

# 模拟环境状态参数
np.random.seed(42)
timesteps = 200
time = np.arange(timesteps)

# 1. 模拟环境突变指标：残差δ_t 和协方差迹 tr(P_t)
residual = np.zeros(timesteps)
covariance_trace = np.zeros(timesteps)

# 平稳期 (0-70)
residual[:70] = np.random.normal(0.5, 0.1, 70)
covariance_trace[:70] = np.random.normal(2.0, 0.3, 70)

# 环境突变 (70-120)
residual[70:120] = np.random.normal(2.5, 0.4, 50)
covariance_trace[70:120] = np.random.normal(8.0, 1.0, 50)

# 恢复期 (120-200)
residual[120:] = np.random.normal(0.8, 0.2, 80)
covariance_trace[120:] = np.random.normal(3.0, 0.5, 80)

# 2. 计算动态k值 (基于算法规则)
k_values = np.ones(timesteps) * 15  # 初始k=15
k_min, k_max = 5, 30

for t in range(1, timesteps):
    if residual[t] > 2 * np.std(residual[:t]) or covariance_trace[t] > 6.0:
        k_values[t] = max(k_min, 0.7 * k_values[t-1])  # 环境突变时减小k
    elif residual[t] < 0.5 * np.std(residual[:t]) and covariance_trace[t] < 3.0:
        k_values[t] = min(k_max, 1.3 * k_values[t-1])  # 平稳期增大k
    else:
        k_values[t] = k_values[t-1]  # 保持当前k

# 3. 模拟策略冲突率 (PCR)
pcr = 0.4 * (residual / np.max(residual)) + 0.1 * np.random.rand(timesteps)

# --- 绘图设置 ---
plt.figure(figsize=(12, 10))
plt.rcParams.update({"font.size": 12, "font.family": "DejaVu Sans"})

# 子图1: 环境状态指标
ax1 = plt.subplot(3, 1, 1)
ax1.plot(time, residual, 'b-', lw=2, label=r'Prediction Residual $\delta_t$')
ax1.plot(time, covariance_trace, 'r--', lw=2, label=r'Covariance Trace $tr(P_t)$')
ax1.axhline(y=2*np.std(residual), color='gray', linestyle=':', alpha=0.7)  # 残差阈值线
ax1.set_ylabel('Environment Metrics', fontweight='bold')
ax1.legend(loc='upper right')
ax1.grid(True, alpha=0.3)
ax1.set_xticklabels([])

# 标记环境突变区域
ax1.add_patch(Rectangle((70, 0), 50, 10, alpha=0.2, color='red', label='Environment Shift'))
ax1.text(90, 8.5, "Non-Stationary Phase", ha='center', fontweight='bold')

# 子图2: 动态k值
ax2 = plt.subplot(3, 1, 2)
ax2.step(time, k_values, 'g-', where='post', lw=2, label=r'Update Interval $k_t$')
ax2.set_ylabel('Policy Update Interval', fontweight='bold')
ax2.set_ylim(4, 32)
ax2.grid(True, alpha=0.3)
ax2.legend(loc='upper right')
ax2.set_xticklabels([])

# 子图3: 策略冲突率
ax3 = plt.subplot(3, 1, 3)
ax3.plot(time, pcr, 'm-', lw=2, label='Policy Conflict Ratio (PCR)')
ax3.axhline(y=0.1, color='k', linestyle='--', label='Stability Threshold')
ax3.set_ylabel('PCR', fontweight='bold')
ax3.set_xlabel('Timestep', fontweight='bold')
ax3.grid(True, alpha=0.3)
ax3.legend(loc='upper right')

# 全局标题和保存
plt.suptitle('Dynamic Adjustment of High-Level Policy Update Interval $k$', fontsize=16, fontweight='bold')
plt.tight_layout(rect=[0, 0, 1, 0.96])  # 为标题留空间
plt.savefig('k_adaptation.pdf', dpi=300, bbox_inches='tight')
plt.show()
#with reward
import numpy as np
import matplotlib
matplotlib.use('TkAgg')  # Set backend
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

# 模拟环境参数
np.random.seed(42)
timesteps = 200
time = np.arange(timesteps)

# 1. 环境突变指标
residual = np.zeros(timesteps)
covariance_trace = np.zeros(timesteps)

# 平稳期 (0-70)
residual[:70] = np.random.normal(0.5, 0.1, 70)
covariance_trace[:70] = np.random.normal(2.0, 0.3, 70)

# 环境突变 (70-120)
residual[70:120] = np.random.normal(2.5, 0.4, 50)
covariance_trace[70:120] = np.random.normal(8.0, 1.0, 50)

# 恢复期 (120-200)
residual[120:] = np.random.normal(0.8, 0.2, 80)
covariance_trace[120:] = np.random.normal(3.0, 0.5, 80)

# 2. 动态k值计算
k_values = np.ones(timesteps) * 15  # 初始k=15
k_min, k_max = 5, 30

for t in range(1, timesteps):
    if residual[t] > 2 * np.std(residual[:t]) or covariance_trace[t] > 6.0:
        k_values[t] = max(k_min, 0.7 * k_values[t-1])  # 环境突变时减小k
    elif residual[t] < 0.5 * np.std(residual[:t]) and covariance_trace[t] < 3.0:
        k_values[t] = min(k_max, 1.3 * k_values[t-1])  # 平稳期增大k
    else:
        k_values[t] = k_values[t-1]  # 保持当前k

# 3. 策略冲突率(PCR)
pcr = 0.4 * (residual / np.max(residual)) + 0.1 * np.random.rand(timesteps)

# 4. 新增：双层策略奖励曲线
manager_reward = np.zeros(timesteps)
worker_reward = np.zeros(timesteps)

# 高层策略奖励：基于子目标完成度
for t in range(timesteps):
    if t < 70:
        manager_reward[t] = 0.7 * np.exp(-0.1 * t) + 0.3 * np.random.rand()
    elif t < 120:
        manager_reward[t] = 0.3 * np.exp(-0.05 * (t - 70)) + 0.7 * np.random.rand()
    else:
        manager_reward[t] = 0.9 * np.exp(-0.08 * (t - 120)) + 0.1 * np.random.rand()

# 底层策略奖励：基于动作执行效果
worker_reward = 0.8 * (1 - pcr) + 0.2 * np.random.rand(timesteps)

# --- 绘图设置 ---
plt.figure(figsize=(14, 12))
plt.rcParams.update({"font.size": 12, "font.family": "DejaVu Sans"})

# 子图1: 环境状态指标
ax1 = plt.subplot(4, 1, 1)
ax1.plot(time, residual, 'b-', lw=2, label=r'Prediction Residual $\delta_t$')
ax1.plot(time, covariance_trace, 'r--', lw=2, label=r'Covariance Trace $tr(P_t)$')
ax1.axhline(y=2*np.std(residual), color='gray', linestyle=':', alpha=0.7)
ax1.set_ylabel('Environment Metrics', fontweight='bold')
ax1.legend(loc='upper right')
ax1.grid(True, alpha=0.3)
ax1.set_xticklabels([])

# 标记环境突变区域
ax1.add_patch(Rectangle((70, 0), 50, 10, alpha=0.2, color='red', label='Environment Shift'))
ax1.text(90, 8.5, "Non-Stationary Phase", ha='center', fontweight='bold')

# 子图2: 动态k值
ax2 = plt.subplot(4, 1, 2)
ax2.step(time, k_values, 'g-', where='post', lw=2, label=r'Update Interval $k_t$')
ax2.set_ylabel('Policy Update Interval', fontweight='bold')
ax2.set_ylim(4, 32)
ax2.grid(True, alpha=0.3)
ax2.legend(loc='upper right')
ax2.set_xticklabels([])

# 子图3: 策略冲突率
ax3 = plt.subplot(4, 1, 3)
ax3.plot(time, pcr, 'm-', lw=2, label='Policy Conflict Ratio (PCR)')
ax3.axhline(y=0.1, color='k', linestyle='--', label='Stability Threshold')
ax3.set_ylabel('PCR', fontweight='bold')
ax3.set_xlabel('Timestep', fontweight='bold')
ax3.grid(True, alpha=0.3)
ax3.legend(loc='upper right')

# 子图4: 新增的双层策略奖励对比
ax4 = plt.subplot(4, 1, 4)
# 高层策略奖励曲线
ax4.plot(time, manager_reward, 'c-', lw=2.5, label='Manager Reward (High-level)')
# 底层策略奖励曲线
ax4.plot(time, worker_reward, 'y-', lw=2, label='Worker Reward (Low-level)')

# 标记策略更新事件
for t in range(0, timesteps, 10):
    if k_values[t] < 10:  # 高频更新期
        ax4.plot(t, manager_reward[t], 'ro', markersize=4, alpha=0.7)
    elif k_values[t] > 20:  # 低频更新期
        ax4.plot(t, worker_reward[t], 'b^', markersize=4, alpha=0.7)

# 标注关键动态
ax4.text(85, 0.3, "High-frequency updates\nreduce reward lag", ha='center',
         bbox=dict(facecolor='white', alpha=0.8))
ax4.text(150, 0.8, "Stable k-interval\nenables reward alignment", ha='center',
         bbox=dict(facecolor='white', alpha=0.8))

ax4.set_ylabel('Policy Reward', fontweight='bold')
ax4.set_xlabel('Timestep', fontweight='bold')
ax4.grid(True, alpha=0.3)
ax4.legend(loc='lower right')
ax4.set_ylim(0, 1.1)

# 全局标题和保存
plt.suptitle('Dynamic Adjustment of Policy Update Interval with Dual-Strategy Reward Comparison',
             fontsize=16, fontweight='bold')
plt.tight_layout(rect=[0, 0, 1, 0.96])  # 为标题留空间
plt.savefig('k_adaptation_with_rewards.pdf', dpi=300, bbox_inches='tight')
plt.show()