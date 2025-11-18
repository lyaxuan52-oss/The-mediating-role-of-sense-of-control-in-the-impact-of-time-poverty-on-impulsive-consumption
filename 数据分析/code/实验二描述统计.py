import pandas as pd
import numpy as np
import matplotlib  # 先导入matplotlib本身

matplotlib.use('Agg')  # 设置非交互式后端，避免GUI问题
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import os

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 1. 读取数据
file_path = r"C:\Users\Administrator\Desktop\论文写作\时间贫困实验\数据分析\实验二数据.xlsx"
df = pd.read_excel(file_path)

# 2. 修改列名为易于理解的中文名称
# 获取原始列名
cols = df.columns.tolist()

# 替换为易于理解的中文名称（前三列）
rename_dict = {
    cols[0]: '组别',
    cols[1]: '性别',
    cols[2]: '年龄'
}

# 对其他列保留原名
for i in range(3, len(cols)):
    rename_dict[cols[i]] = cols[i]

# 应用重命名
df = df.rename(columns=rename_dict)

# 3. 将分类变量转换为有意义的标签
# 组别标签
group_labels = {1: '时间富裕组', 2: '时间贫困组', 3: '控制组'}
df['组别标签'] = df['组别'].map(group_labels)

# 性别标签
gender_labels = {1: '男', 2: '女'}
df['性别标签'] = df['性别'].map(gender_labels)

# 4. 基本描述统计
# 总体统计
print("总体基本统计：")
basic_stats = df.describe()
print(basic_stats)

# 5. 按组别进行分组统计
# 创建分组
groups = df.groupby('组别标签')

# 分组描述性统计
group_stats = groups.describe()
print("\n按组别分组的描述性统计：")
print(group_stats)

# 6. 创建组别统计表格
# 计算每组的基本统计量
group_summary = pd.DataFrame({
    '组别': [],
    '样本量': [],
    '男性数量': [],
    '女性数量': [],
    '年龄均值': [],
    '年龄标准差': [],
    '年龄范围': []
})

# 为每个组添加统计数据
for name, group in groups:
    # 计算性别分布
    gender_counts = group['性别标签'].value_counts()
    male_count = gender_counts.get('男', 0)
    female_count = gender_counts.get('女', 0)

    # 计算年龄统计量
    age_mean = group['年龄'].mean()
    age_std = group['年龄'].std()

    # 修复年龄范围显示 - 强制转换为整数
    age_min = int(group['年龄'].min())
    age_max = int(group['年龄'].max())
    age_range = f"{age_min}-{age_max}"

    # 添加到汇总表
    group_summary = pd.concat([group_summary, pd.DataFrame({
        '组别': [name],
        '样本量': [len(group)],
        '男性数量': [male_count],
        '女性数量': [female_count],
        '男性比例': [f"{male_count / len(group):.2%}"],
        '女性比例': [f"{female_count / len(group):.2%}"],
        '年龄均值': [f"{age_mean:.2f}"],
        '年龄标准差': [f"{age_std:.2f}"],
        '年龄范围': [age_range]
    })], ignore_index=True)

# 添加总计行
total_male = df['性别标签'].value_counts().get('男', 0)
total_female = df['性别标签'].value_counts().get('女', 0)
total_subjects = len(df)

# 修复总体年龄范围显示
total_age_min = int(df['年龄'].min())
total_age_max = int(df['年龄'].max())
total_age_range = f"{total_age_min}-{total_age_max}"

group_summary = pd.concat([group_summary, pd.DataFrame({
    '组别': ['总计'],
    '样本量': [total_subjects],
    '男性数量': [total_male],
    '女性数量': [total_female],
    '男性比例': [f"{total_male / total_subjects:.2%}"],
    '女性比例': [f"{total_female / total_subjects:.2%}"],
    '年龄均值': [f"{df['年龄'].mean():.2f}"],
    '年龄标准差': [f"{df['年龄'].std():.2f}"],
    '年龄范围': [total_age_range]
})], ignore_index=True)

print("\n组别统计表格：")
print(group_summary)

# 保存组别统计表
group_summary.to_csv('实验二组别统计表.csv', index=False, encoding='utf-8-sig')

# 7. 可视化：组别人数分布
plt.figure(figsize=(10, 6))
sns.countplot(x='组别标签', data=df)
plt.title('各组别样本量分布')
plt.xlabel('组别')
plt.ylabel('人数')
plt.savefig('实验二各组别样本量分布.png', dpi=300)
plt.close()

# 8. 可视化：各组性别分布
plt.figure(figsize=(12, 6))
sns.countplot(x='组别标签', hue='性别标签', data=df)
plt.title('各组别性别分布')
plt.xlabel('组别')
plt.ylabel('人数')
plt.legend(title='性别')
plt.savefig('实验二各组别性别分布.png', dpi=300)
plt.close()

# 9. 可视化：各组年龄分布
plt.figure(figsize=(12, 6))
sns.boxplot(x='组别标签', y='年龄', data=df)
plt.title('各组别年龄分布')
plt.xlabel('组别')
plt.ylabel('年龄')
plt.savefig('实验二各组别年龄分布-箱线图.png', dpi=300)
plt.close()

plt.figure(figsize=(15, 6))
sns.violinplot(x='组别标签', y='年龄', data=df, inner='points')
plt.title('各组别年龄分布（小提琴图）')
plt.xlabel('组别')
plt.ylabel('年龄')
plt.savefig('实验二各组别年龄分布-小提琴图.png', dpi=300)
plt.close()

# 10. 统计检验：各组年龄差异
print("\n各组年龄差异检验（单因素方差分析）：")
groups_list = [group['年龄'] for name, group in groups]
f_stat, p_val = stats.f_oneway(*groups_list)
print(f"F值 = {f_stat:.4f}, p值 = {p_val:.4f}")

if p_val < 0.05:
    print("结论：各组年龄存在显著差异")
else:
    print("结论：各组年龄无显著差异")

# 11. 统计检验：各组性别比例差异
print("\n各组性别比例差异检验（卡方检验）：")
# 创建性别与组别的交叉表
gender_group_table = pd.crosstab(df['性别'], df['组别'])
chi2, p, dof, expected = stats.chi2_contingency(gender_group_table)
print(f"卡方值 = {chi2:.4f}, p值 = {p:.4f}, 自由度 = {dof}")

if p < 0.05:
    print("结论：各组性别比例存在显著差异")
else:
    print("结论：各组性别比例无显著差异")

# 12. 创建三线表
# 创建HTML格式的三线表（组别基本信息）
html_table = """
<table border="0" cellpadding="0" cellspacing="0" style="border-collapse: collapse; width: 100%;">
  <tr>
    <td colspan="9" style="border-top:1px solid black; border-bottom:1px solid black; padding: 5px;"><b>表1 实验二各组别基本统计信息</b></td>
  </tr>
  <tr style="border-bottom:1px solid black;">
    <td style="padding: 5px;"><b>组别</b></td>
    <td style="padding: 5px;"><b>样本量</b></td>
    <td style="padding: 5px;"><b>男性数量</b></td>
    <td style="padding: 5px;"><b>女性数量</b></td>
    <td style="padding: 5px;"><b>男性比例</b></td>
    <td style="padding: 5px;"><b>女性比例</b></td>
    <td style="padding: 5px;"><b>年龄均值</b></td>
    <td style="padding: 5px;"><b>年龄标准差</b></td>
    <td style="padding: 5px;"><b>年龄范围</b></td>
  </tr>
"""

# 添加各组数据行
for i, row in group_summary.iterrows():
    html_table += f"""
  <tr{' style="border-bottom:1px solid black;"' if i == len(group_summary) - 1 else ''}>
    <td style="padding: 5px;">{row['组别']}</td>
    <td style="padding: 5px;">{row['样本量']}</td>
    <td style="padding: 5px;">{row['男性数量']}</td>
    <td style="padding: 5px;">{row['女性数量']}</td>
    <td style="padding: 5px;">{row['男性比例']}</td>
    <td style="padding: 5px;">{row['女性比例']}</td>
    <td style="padding: 5px;">{row['年龄均值']}</td>
    <td style="padding: 5px;">{row['年龄标准差']}</td>
    <td style="padding: 5px;">{row['年龄范围']}</td>
  </tr>
"""

html_table += """
</table>
"""

# 保存HTML表格
with open('实验二组别基本信息三线表.html', 'w', encoding='utf-8') as f:
    f.write(html_table)

print("\n实验二组内组间描述统计分析完成！所有图表和结果已保存到当前目录。")
print("生成的三线表已保存为HTML文件，可以打开后复制到Word文档中使用。")