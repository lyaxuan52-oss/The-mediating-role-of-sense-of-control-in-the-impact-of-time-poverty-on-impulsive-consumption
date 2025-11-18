# 首先设置matplotlib后端，解决显示问题
import matplotlib

matplotlib.use('Agg')  # 使用非交互式后端，只保存不显示

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# 设置中文显示
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

# 读取实验一数据
file_path = r"实验一数据.xlsx"
exp1_data = pd.read_excel(file_path)

# 计算Pearson相关系数
correlation, p_value = stats.pearsonr(exp1_data['时间贫困感知量表得分'], exp1_data['冲动购买倾向量表得分'])

# 输出相关分析结果
print(f"Pearson相关系数: r = {correlation:.3f}, p = {p_value:.3f}")

# 判断相关强度
if p_value < 0.05:
    if abs(correlation) < 0.3:
        strength = "弱相关"
    elif abs(correlation) < 0.5:
        strength = "中等相关"
    else:
        strength = "强相关"

    if correlation > 0:
        direction = "正"
    else:
        direction = "负"

    print(f"存在显著的{direction}{strength} (p < 0.05)")
else:
    print("相关不显著 (p > 0.05)")

# 创建散点图可视化
plt.figure(figsize=(10, 6))
sns.regplot(x='时间贫困感知量表得分', y='冲动购买倾向量表得分', data=exp1_data,
            scatter_kws={'alpha': 0.5}, line_kws={"color": "red"})

# 添加标题和标签
plt.title(f'时间贫困与冲动消费的相关关系 (r = {correlation:.3f}, p = {p_value:.3f})', fontsize=15)
plt.xlabel('时间贫困感知量表得分', fontsize=12)
plt.ylabel('冲动购买倾向量表得分', fontsize=12)

# 添加相关系数文本
text_x = exp1_data['时间贫困感知量表得分'].min() + 0.1 * (exp1_data['时间贫困感知量表得分'].max() - exp1_data['时间贫困感知量表得分'].min())
text_y = exp1_data['冲动购买倾向量表得分'].max() - 0.1 * (exp1_data['冲动购买倾向量表得分'].max() - exp1_data['冲动购买倾向量表得分'].min())

if p_value < 0.05:
    plt.text(text_x, text_y, f"r = {correlation:.3f}*", fontsize=15)
else:
    plt.text(text_x, text_y, f"r = {correlation:.3f} (ns)", fontsize=15)

# 添加网格线
plt.grid(True, linestyle='--', alpha=0.3)

# 保存图形
plt.tight_layout()
plt.savefig('时间贫困与冲动消费相关散点图.png', dpi=300)

# 创建相关系数热图
plt.figure(figsize=(8, 6))
corr_matrix = exp1_data[['时间贫困感知量表得分', '冲动购买倾向量表得分']].corr()
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', vmin=-1, vmax=1,
            annot_kws={"size": 14}, fmt='.3f')
plt.title('时间贫困与冲动消费相关系数矩阵', fontsize=15)

# 保存热图
plt.tight_layout()
plt.savefig('时间贫困与冲动消费相关热图.png', dpi=300)

print("分析完成！图表已保存在当前目录。")
