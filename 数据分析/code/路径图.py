import matplotlib
matplotlib.use('Agg')  # 设置非交互式后端
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch
import numpy as np
import os

# 设置输出目录
output_dir = r"C:\Users\Administrator\Desktop\中介效应分析完整版"
os.makedirs(output_dir, exist_ok=True)

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 创建图形
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, aspect='equal')  # 保持纵横比例相等

# 设置数据
a_coef = 0.449
a_p = 0.10  # p > 0.05 (ns)

b_coef = 0.339
b_p = 0.10  # p > 0.05 (ns)

c_coef = 0.673
c_p = 0.10  # p > 0.05 (ns)

c_prime_coef = 0.520
c_p_prime = 0.10  # p > 0.05 (ns)

# 设置显著性标记
def get_sig_marker(p):
    if p < 0.001:
        return '***'
    elif p < 0.01:
        return '**'
    elif p < 0.05:
        return '*'
    else:
        return 'ns'

# 计算显著性标记
a_sig = get_sig_marker(a_p)
b_sig = get_sig_marker(b_p)
c_sig = get_sig_marker(c_p)
c_prime_sig = get_sig_marker(c_p_prime)

# 节点位置
pos_x = {'X': 2, 'M': 8, 'Y': 5}
pos_y = {'X': 8, 'M': 8, 'Y': 2}

# 节点文本
node_labels = {
    'X': '时间条件\n(贫困=1, 富裕=-1)',
    'M': '控制感变化',
    'Y': '冲动消费'
}

# 使用圆形和文字创建更好的节点
circle_radius = 1.0  # 增大圆圈半径
node_color = 'lightblue'
edge_color = 'darkblue'

# 创建圆形节点 - 修复警告：使用facecolor和edgecolor替代color
circle_x = Circle((pos_x['X'], pos_y['X']), circle_radius,
                 facecolor=node_color, edgecolor=edge_color,
                 zorder=10, alpha=0.9, linewidth=1.5)
circle_m = Circle((pos_x['M'], pos_y['M']), circle_radius,
                 facecolor=node_color, edgecolor=edge_color,
                 zorder=10, alpha=0.9, linewidth=1.5)
circle_y = Circle((pos_x['Y'], pos_y['Y']), circle_radius,
                 facecolor=node_color, edgecolor=edge_color,
                 zorder=10, alpha=0.9, linewidth=1.5)

ax.add_patch(circle_x)
ax.add_patch(circle_m)
ax.add_patch(circle_y)

# 添加节点文本 - 设置较小的字体确保文字在圆内
font_size = 9  # 调小字体大小
ax.text(pos_x['X'], pos_y['X'], node_labels['X'], ha='center', va='center',
        fontsize=font_size, zorder=11, color='black')
ax.text(pos_x['M'], pos_y['M'], node_labels['M'], ha='center', va='center',
        fontsize=font_size, zorder=11, color='black')
ax.text(pos_x['Y'], pos_y['Y'], node_labels['Y'], ha='center', va='center',
        fontsize=font_size, zorder=11, color='black')

# 使用FancyArrowPatch绘制路径
arrow_style = "-|>, head_width=0.4, head_length=0.6"
line_width = 2.0

# 路径a: X -> M (蓝色实线)
a_arrow = FancyArrowPatch((pos_x['X']+circle_radius, pos_y['X']),
                          (pos_x['M']-circle_radius, pos_y['M']),
                          arrowstyle=arrow_style, color='blue',
                          linewidth=line_width, zorder=5,
                          connectionstyle="arc3,rad=0.0")
ax.add_patch(a_arrow)

# 路径b: M -> Y (绿色实线)
b_arrow = FancyArrowPatch((pos_x['M']-0.7*circle_radius, pos_y['M']-0.7*circle_radius),
                          (pos_x['Y']+0.7*circle_radius, pos_y['Y']+0.7*circle_radius),
                          arrowstyle=arrow_style, color='green',
                          linewidth=line_width, zorder=5,
                          connectionstyle="arc3,rad=0.0")
ax.add_patch(b_arrow)

# 路径c': X -> Y (红色虚线)
c_arrow = FancyArrowPatch((pos_x['X']+0.7*circle_radius, pos_y['X']-0.7*circle_radius),
                          (pos_x['Y']-0.7*circle_radius, pos_y['Y']+0.7*circle_radius),
                          arrowstyle=arrow_style, color='red',
                          linewidth=line_width, zorder=5,
                          linestyle='dashed',
                          connectionstyle="arc3,rad=0.0")
ax.add_patch(c_arrow)

# 添加路径标签
ax.text((pos_x['X'] + pos_x['M'])/2, pos_y['X']+1.0, f"a = {a_coef:.3f}{a_sig}",
       ha='center', va='center', fontsize=11,
       bbox=dict(facecolor='white', edgecolor='gray', boxstyle='round,pad=0.3', alpha=0.9), zorder=15)

ax.text((pos_x['M'] + pos_x['Y'])/2+0.7, (pos_y['M'] + pos_y['Y'])/2, f"b = {b_coef:.3f}{b_sig}",
       ha='center', va='center', fontsize=11,
       bbox=dict(facecolor='white', edgecolor='gray', boxstyle='round,pad=0.3', alpha=0.9), zorder=15)

ax.text((pos_x['X'] + pos_x['Y'])/2-0.7, (pos_y['X'] + pos_y['Y'])/2, f"c' = {c_prime_coef:.3f}{c_prime_sig}",
       ha='center', va='center', fontsize=11,
       bbox=dict(facecolor='white', edgecolor='gray', boxstyle='round,pad=0.3', alpha=0.9), zorder=15)

# 添加标题
plt.title('控制感在时间贫困与冲动消费关系中的中介作用', fontsize=16, pad=20)

# 添加底部信息框
indirect_effect = 0.156
indirect_effect_ci = [-0.010, 0.393]
mediation_proportion = 23.15

summary_text = (f"总效应 c = {c_coef:.3f}{c_sig}\n"
                f"间接效应 a×b = {indirect_effect:.3f} [95% CI: {indirect_effect_ci[0]:.3f}, {indirect_effect_ci[1]:.3f}]\n"
                f"中介效应比例: {mediation_proportion:.2f}%")

plt.figtext(0.5, 0.1, summary_text, ha='center', va='center', fontsize=12,
           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7, pad=0.7, edgecolor='burlywood'))

# 设置图形边界并确保足够的边距
margin = 2
ax.set_xlim(pos_x['X'] - circle_radius - margin, pos_x['M'] + circle_radius + margin)
ax.set_ylim(pos_y['Y'] - circle_radius - margin, pos_y['X'] + circle_radius + margin)
ax.axis('off')  # 隐藏坐标轴

# 保存图形
plt.tight_layout()
path_file = os.path.join(output_dir, '中介效应路径图_无警告版.png')
plt.savefig(path_file, dpi=300, bbox_inches='tight', pad_inches=0.5)
plt.close()

print(f"已保存中介效应路径图: {path_file}")