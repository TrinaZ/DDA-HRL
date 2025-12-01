import matplotlib
matplotlib.use('TkAgg')  # 设置 Matplotlib 后端为 TkAgg

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch

# 创建画布
fig, ax = plt.subplots(figsize=(12, 8))

# 设置标题
ax.set_title("LSTM Gate Control Structure", fontsize=16, fontweight='bold')

# 定义颜色
input_color = 'lightblue'
hidden_color = 'lightgreen'
cell_color = 'lightcoral'
output_color = 'lightyellow'

# 定义节点位置
x_input = 1
y_input = 4
x_hidden = 4
y_hidden = 4
x_cell = 4
y_cell = 2
x_output = 4
y_output = 0

# 输入节点
input_node = Circle((x_input, y_input), 0.5, edgecolor='black', facecolor=input_color, label='Input (x_t)')
ax.add_patch(input_node)
ax.text(x_input, y_input + 0.7, 'x_t', ha='center', va='bottom', fontsize=12)

# 隐藏状态节点
hidden_node = Circle((x_hidden, y_hidden), 0.5, edgecolor='black', facecolor=hidden_color, label='Hidden State (h_t)')
ax.add_patch(hidden_node)
ax.text(x_hidden, y_hidden + 0.7, 'h_t', ha='center', va='bottom', fontsize=12)

# 单元状态节点
cell_node = Circle((x_cell, y_cell), 0.5, edgecolor='black', facecolor=cell_color, label='Cell State (C_t)')
ax.add_patch(cell_node)
ax.text(x_cell, y_cell + 0.7, 'C_t', ha='center', va='bottom', fontsize=12)

# 输出节点
output_node = Circle((x_output, y_output), 0.5, edgecolor='black', facecolor=output_color, label='Output (h_t)')
ax.add_patch(output_node)
ax.text(x_output, y_output + 0.7, 'h_t', ha='center', va='bottom', fontsize=12)

# 输入门
input_gate = Circle((2.5, 5), 0.5, edgecolor='black', facecolor='lightgray', label='Input Gate (i_t)')
ax.add_patch(input_gate)
ax.text(2.5, 5.7, 'i_t', ha='center', va='bottom', fontsize=12)

# 遗忘门
forget_gate = Circle((5.5, 5), 0.5, edgecolor='black', facecolor='lightgray', label='Forget Gate (f_t)')
ax.add_patch(forget_gate)
ax.text(5.5, 5.7, 'f_t', ha='center', va='bottom', fontsize=12)

# 输出门
output_gate = Circle((8.5, 5), 0.5, edgecolor='black', facecolor='lightgray', label='Output Gate (o_t)')
ax.add_patch(output_gate)
ax.text(8.5, 5.7, 'o_t', ha='center', va='bottom', fontsize=12)

# 连接输入和输入门
ax.add_patch(FancyArrowPatch((x_input, y_input), (2.5, 5), arrowstyle='->', color='black', connectionstyle='arc3,rad=0.2'))
ax.add_patch(FancyArrowPatch((x_hidden, y_hidden), (2.5, 5), arrowstyle='->', color='black', connectionstyle='arc3,rad=0.2'))

# 连接输入和遗忘门
ax.add_patch(FancyArrowPatch((x_input, y_input), (5.5, 5), arrowstyle='->', color='black', connectionstyle='arc3,rad=0.2'))
ax.add_patch(FancyArrowPatch((x_hidden, y_hidden), (5.5, 5), arrowstyle='->', color='black', connectionstyle='arc3,rad=0.2'))

# 连接输入和输出门
ax.add_patch(FancyArrowPatch((x_input, y_input), (8.5, 5), arrowstyle='->', color='black', connectionstyle='arc3,rad=0.2'))
ax.add_patch(FancyArrowPatch((x_hidden, y_hidden), (8.5, 5), arrowstyle='->', color='black', connectionstyle='arc3,rad=0.2'))

# 连接输入门和单元状态
ax.add_patch(FancyArrowPatch((2.5, 5), (x_cell, y_cell), arrowstyle='->', color='black', connectionstyle='arc3,rad=0.2'))

# 连接遗忘门和单元状态
ax.add_patch(FancyArrowPatch((5.5, 5), (x_cell, y_cell), arrowstyle='->', color='black', connectionstyle='arc3,rad=0.2'))

# 连接单元状态和输出门
ax.add_patch(FancyArrowPatch((x_cell, y_cell), (8.5, 5), arrowstyle='->', color='black', connectionstyle='arc3,rad=0.2'))

# 连接输出门和隐藏状态
ax.add_patch(FancyArrowPatch((8.5, 5), (x_output, y_output), arrowstyle='->', color='black', connectionstyle='arc3,rad=0.2'))

# 设置坐标轴
ax.set_xlim(0, 10)
ax.set_ylim(-1, 6)
ax.axis('off')  # 隐藏坐标轴

# 显示图例 - 修改位置到右上角更合适的位置
ax.legend(loc='upper right', bbox_to_anchor=(1.15, 1.0), fontsize=10, borderaxespad=0.5)

# 调整布局，确保图例不会被截断
plt.tight_layout()

# 保存图形到文件
plt.savefig("lstm_structure.png", bbox_inches='tight')
plt.show()