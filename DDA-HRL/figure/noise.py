import numpy as np
import matplotlib
matplotlib.use('TkAgg')  # Set backend
import matplotlib.pyplot as plt
from scipy import signal
from scipy.fft import fft, fftfreq

# 设置全局样式
plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 12,
    'axes.titlesize': 14,
    'axes.labelsize': 12,
    'figure.dpi': 300,
    'figure.figsize': (12, 8)
})

# 生成三种噪声信号
fs = 1000  # 采样率 (Hz)
duration = 2.0  # 信号时长 (秒)
samples = int(fs * duration)
t = np.arange(samples) / fs

# 1. 白噪声 (平坦频谱)
white_noise = np.random.normal(0, 1, samples)

# 2. 粉红噪声 (1/f衰减)
pink_noise = np.zeros(samples)
for i in range(1, samples):
    pink_noise[i] = pink_noise[i-1] + np.random.normal()
pink_noise = pink_noise / np.max(np.abs(pink_noise))

# 3. 布朗噪声 (1/f²衰减)
brown_noise = np.cumsum(np.random.normal(0, 0.5, samples))
brown_noise = brown_noise / np.max(np.abs(brown_noise))

# 计算功率谱密度 (PSD)
def compute_psd(data, fs):
    freqs, psd = signal.welch(
        data,
        fs=fs,
        nperseg=1024,
        window='hann'
    )
    return freqs, psd

freqs_white, psd_white = compute_psd(white_noise, fs)
freqs_pink, psd_pink = compute_psd(pink_noise, fs)
freqs_brown, psd_brown = compute_psd(brown_noise, fs)

# 创建非零频率掩码避免除以0错误
mask = freqs_white > 0
freqs_nonzero = freqs_white[mask]

# --- 绘制双坐标对比图 ---
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))

# 子图1：线性坐标频谱
ax1.loglog(freqs_white, psd_white, 'b-', label='White Noise (1/f⁰)', alpha=0.8)
ax1.loglog(freqs_pink, psd_pink, 'r-', label='Pink Noise (1/f¹)', alpha=0.8)
ax1.loglog(freqs_brown, psd_brown, 'g-', label='Brown Noise (1/f²)', alpha=0.8)

# 添加理论斜率参考线（使用非零频率）
ax1.loglog(freqs_nonzero, 100/freqs_nonzero**0, 'k--', lw=1, label='Theoretical Slope')
ax1.loglog(freqs_nonzero, 10/freqs_nonzero**1, 'k--', lw=1)
ax1.loglog(freqs_nonzero, 1/freqs_nonzero**2, 'k--', lw=1)

ax1.set_title('Power Spectral Density (Linear Scale)')
ax1.set_xlabel('Frequency (Hz)')
ax1.set_ylabel('Power/Frequency (dB/Hz)')
ax1.grid(True, which="both", ls="-", alpha=0.3)
ax1.legend(loc='lower left')
ax1.set_xlim(1, fs/2)  # 忽略直流分量

# 子图2：时域信号对比
time_window = (0, 0.1)  # 查看前100ms
idx = (t >= time_window[0]) & (t <= time_window[1])

ax2.plot(t[idx], white_noise[idx], 'b-', label='White Noise')
ax2.plot(t[idx], pink_noise[idx], 'r-', label='Pink Noise')
ax2.plot(t[idx], brown_noise[idx], 'g-', label='Brown Noise')

ax2.set_title('Time Domain Signals (First 100ms)')
ax2.set_xlabel('Time (s)')
ax2.set_ylabel('Amplitude')
ax2.grid(True, alpha=0.3)
ax2.legend(loc='upper right')

# 修正annotate拼写错误[4,6](@ref)
ax1.annotate('Flat Spectrum',
             xy=(200, 0.1),
             xytext=(300, 0.05),
             arrowprops=dict(arrowstyle="->", color="blue"),
             color='blue')
ax1.annotate('1/f Decay',  # 修正为annotate
             xy=(50, 0.001),
             xytext=(20, 0.0001),
             arrowprops=dict(arrowstyle="->", color="red"),
             color='red')
ax1.annotate('1/f² Decay',
             xy=(10, 1e-5),
             xytext=(5, 1e-4),
             arrowprops=dict(arrowstyle="->", color="green"),
             color='green')

# 调整布局并保存
plt.tight_layout()
plt.savefig('noise_spectrum.pdf', bbox_inches='tight')
plt.show()