import pandas as pd
import numpy as np
import matplotlib

matplotlib.use('Agg')  # 设置非交互式后端
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import statsmodels.api as sm
from statsmodels.formula.api import ols
from statsmodels.stats.multicomp import pairwise_tukeyhsd

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 1. 读取数据
file_path = r"C:\Users\Administrator\Desktop\论文写作\时间贫困实验\数据分析\实验二数据.xlsx"
df = pd.read_excel(file_path)

# 获取列名
cols = df.columns.tolist()

# 2. 修改列名为易于理解的中文名称
rename_dict = {
    cols[0]: '组别',
    cols[1]: '性别',
    cols[2]: '年龄',
    cols[4]: '时间贫困感知'  # 假设第五列是操纵有效性分数
}
df = df.rename(columns=rename_dict)

# 3. 将分组变量转换为类别标签
group_labels = {1: '时间富裕组', 2: '时间贫困组', 3: '控制组'}
df['组别标签'] = df['组别'].map(group_labels)

# 4. 描述性统计
group_stats = df.groupby('组别标签')['时间贫困感知'].agg(['count', 'mean', 'std'])
group_stats.columns = ['样本量', '均值', '标准差']


# 添加95%置信区间
def ci95(x):
    return stats.sem(x) * stats.t.ppf(0.975, len(x) - 1)


group_stats['95%CI'] = df.groupby('组别标签')['时间贫困感知'].apply(ci95)
group_stats['95%CI下限'] = group_stats['均值'] - group_stats['95%CI']
group_stats['95%CI上限'] = group_stats['均值'] + group_stats['95%CI']

print("\n各组时间贫困感知描述性统计：")
print(group_stats)

# 5. 单因素方差分析
formula = '时间贫困感知 ~ C(组别标签)'
model = ols(formula, data=df).fit()
anova_table = sm.stats.anova_lm(model, typ=2)

print("\n单因素方差分析结果：")
print(anova_table)

# 6. 事后比较 - Tukey HSD
tukey = pairwise_tukeyhsd(df['时间贫困感知'], df['组别标签'], alpha=0.05)
tukey_results = pd.DataFrame(data=tukey._results_table.data[1:],
                             columns=tukey._results_table.data[0])

print("\nTukey HSD事后比较结果：")
print(tukey_results)

# 7. 可视化 - 箱线图
plt.figure(figsize=(10, 6))
sns.boxplot(x='组别标签', y='时间贫困感知', data=df,
            order=['时间贫困组', '控制组', '时间富裕组'])
plt.title('各组时间贫困感知得分对比', fontsize=14)
plt.xlabel('实验组别', fontsize=12)
plt.ylabel('时间贫困感知得分', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.7)
plt.savefig('操纵有效性检验-箱线图.png', dpi=300)
plt.close()

# 8. 可视化 - 条形图（带误差线）
plt.figure(figsize=(10, 6))
ax = sns.barplot(x='组别标签', y='时间贫困感知', data=df,
                 order=['时间贫困组', '控制组', '时间富裕组'],
                 capsize=0.1, err_kws={'linewidth': 1.5})

# 添加数据标签
for i, p in enumerate(ax.patches):
    height = p.get_height()
    ax.text(p.get_x() + p.get_width() / 2., height + 0.1,
            f'{height:.2f}', ha="center")

# 添加显著性标记
if 'p-adj' in tukey_results.columns:
    pairs = list(tukey_results['group1'] + ' vs ' + tukey_results['group2'])
    p_values = list(tukey_results['p-adj'])
    y_max = df['时间贫困感知'].max() * 1.1

    significant_pairs = []
    for pair, p in zip(pairs, p_values):
        if p < 0.05:
            significant_pairs.append(pair)

    # 在图上添加显著性标记
    if significant_pairs:
        text = "显著差异对：\n" + "\n".join(significant_pairs)
        plt.text(0.7, y_max * 0.9, text, fontsize=10)

plt.title('各组时间贫困感知均值对比', fontsize=14)
plt.xlabel('实验组别', fontsize=12)
plt.ylabel('时间贫困感知得分', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.7)
plt.savefig('操纵有效性检验-条形图.png', dpi=300)
plt.close()

# 9. 创建ANOVA结果三线表
# 创建易读的ANOVA结果表格
anova_formatted = pd.DataFrame({
    '变异来源': ['组间', '组内', '总计'],
    '平方和': [anova_table['sum_sq'].iloc[0], anova_table['sum_sq'].iloc[1],
            anova_table['sum_sq'].iloc[0] + anova_table['sum_sq'].iloc[1]],
    '自由度': [anova_table['df'].iloc[0], anova_table['df'].iloc[1],
            anova_table['df'].iloc[0] + anova_table['df'].iloc[1]],
    '均方': [anova_table['sum_sq'].iloc[0] / anova_table['df'].iloc[0],
           anova_table['sum_sq'].iloc[1] / anova_table['df'].iloc[1], ''],
    'F值': [anova_table['F'].iloc[0], '', ''],
    'p值': [anova_table['PR(>F)'].iloc[0], '', ''],
    '效应量η²': [anova_table['sum_sq'].iloc[0] / (anova_table['sum_sq'].iloc[0] + anova_table['sum_sq'].iloc[1]), '', '']
})

# 格式化数值
anova_formatted['平方和'] = anova_formatted['平方和'].apply(lambda x: f"{x:.2f}" if x != '' else '')
anova_formatted['均方'] = anova_formatted['均方'].apply(lambda x: f"{x:.2f}" if x != '' else '')
anova_formatted['F值'] = anova_formatted['F值'].apply(lambda x: f"{x:.2f}" if x != '' else '')
anova_formatted['效应量η²'] = anova_formatted['效应量η²'].apply(lambda x: f"{x:.3f}" if x != '' else '')


# 格式化p值
def format_p(p):
    if p == '':
        return ''
    elif p < 0.001:
        return "< .001"
    elif p < 0.01:
        return "< .01"
    elif p < 0.05:
        return "< .05"
    else:
        return f"{p:.3f}"


anova_formatted['p值'] = anova_formatted['p值'].apply(format_p)

# 10. 创建三线表HTML输出
anova_html_table = """
<table border="0" cellpadding="0" cellspacing="0" style="border-collapse: collapse; width: 100%;">
  <tr>
    <td colspan="7" style="border-top:1px solid black; border-bottom:1px solid black; padding: 5px;"><b>表3 时间贫困感知的单因素方差分析结果</b></td>
  </tr>
  <tr style="border-bottom:1px solid black;">
    <td style="padding: 5px;"><b>变异来源</b></td>
    <td style="padding: 5px;"><b>平方和</b></td>
    <td style="padding: 5px;"><b>自由度</b></td>
    <td style="padding: 5px;"><b>均方</b></td>
    <td style="padding: 5px;"><b>F值</b></td>
    <td style="padding: 5px;"><b>p值</b></td>
    <td style="padding: 5px;"><b>效应量η²</b></td>
  </tr>
"""

# 添加ANOVA结果行
for i, row in anova_formatted.iterrows():
    border = ' style="border-bottom:1px solid black;"' if i == len(anova_formatted) - 1 else ''
    anova_html_table += f"""
  <tr{border}>
    <td style="padding: 5px;">{row['变异来源']}</td>
    <td style="padding: 5px;">{row['平方和']}</td>
    <td style="padding: 5px;">{row['自由度']}</td>
    <td style="padding: 5px;">{row['均方']}</td>
    <td style="padding: 5px;">{row['F值']}</td>
    <td style="padding: 5px;">{row['p值']}</td>
    <td style="padding: 5px;">{row['效应量η²']}</td>
  </tr>
"""

anova_html_table += """
</table>
"""

# 保存ANOVA三线表HTML
with open('时间贫困感知方差分析结果三线表.html', 'w', encoding='utf-8') as f:
    f.write(anova_html_table)

# 11. 创建描述性统计三线表
group_stats_reset = group_stats.reset_index()
desc_html_table = """
<table border="0" cellpadding="0" cellspacing="0" style="border-collapse: collapse; width: 100%;">
  <tr>
    <td colspan="6" style="border-top:1px solid black; border-bottom:1px solid black; padding: 5px;"><b>表4 各组时间贫困感知得分的描述性统计</b></td>
  </tr>
  <tr style="border-bottom:1px solid black;">
    <td style="padding: 5px;"><b>组别</b></td>
    <td style="padding: 5px;"><b>样本量</b></td>
    <td style="padding: 5px;"><b>均值</b></td>
    <td style="padding: 5px;"><b>标准差</b></td>
    <td style="padding: 5px;"><b>95%CI下限</b></td>
    <td style="padding: 5px;"><b>95%CI上限</b></td>
  </tr>
"""

# 添加各组描述统计行
for i, row in group_stats_reset.iterrows():
    border = ' style="border-bottom:1px solid black;"' if i == len(group_stats_reset) - 1 else ''
    desc_html_table += f"""
  <tr{border}>
    <td style="padding: 5px;">{row['组别标签']}</td>
    <td style="padding: 5px;">{int(row['样本量'])}</td>
    <td style="padding: 5px;">{row['均值']:.2f}</td>
    <td style="padding: 5px;">{row['标准差']:.2f}</td>
    <td style="padding: 5px;">{row['95%CI下限']:.2f}</td>
    <td style="padding: 5px;">{row['95%CI上限']:.2f}</td>
  </tr>
"""

desc_html_table += """
</table>
"""

# 保存描述统计三线表HTML
with open('时间贫困感知描述统计三线表.html', 'w', encoding='utf-8') as f:
    f.write(desc_html_table)

# 12. 创建事后比较三线表
tukey_html_table = """
<table border="0" cellpadding="0" cellspacing="0" style="border-collapse: collapse; width: 100%;">
  <tr>
    <td colspan="6" style="border-top:1px solid black; border-bottom:1px solid black; padding: 5px;"><b>表5 时间贫困感知的Tukey HSD事后比较结果</b></td>
  </tr>
  <tr style="border-bottom:1px solid black;">
    <td style="padding: 5px;"><b>组别1</b></td>
    <td style="padding: 5px;"><b>组别2</b></td>
    <td style="padding: 5px;"><b>均值差</b></td>
    <td style="padding: 5px;"><b>95%CI下限</b></td>
    <td style="padding: 5px;"><b>95%CI上限</b></td>
    <td style="padding: 5px;"><b>p值</b></td>
  </tr>
"""

# 添加事后比较结果行
for i, row in tukey_results.iterrows():
    border = ' style="border-bottom:1px solid black;"' if i == len(tukey_results) - 1 else ''
    p_val = row['p-adj'] if 'p-adj' in tukey_results.columns else row['p-adj']
    p_formatted = format_p(p_val)
    reject = "是" if row['reject'] else "否"

    mean_diff = float(row['meandiff']) if isinstance(row['meandiff'], (int, float)) else float(
        row['meandiff'].replace(',', '.'))

    tukey_html_table += f"""
  <tr{border}>
    <td style="padding: 5px;">{row['group1']}</td>
    <td style="padding: 5px;">{row['group2']}</td>
    <td style="padding: 5px;">{mean_diff:.2f}</td>
    <td style="padding: 5px;">{float(row['lower']):.2f}</td>
    <td style="padding: 5px;">{float(row['upper']):.2f}</td>
    <td style="padding: 5px;">{p_formatted}</td>
  </tr>
"""

tukey_html_table += """
</table>
"""

# 保存事后比较三线表HTML
with open('时间贫困感知事后比较三线表.html', 'w', encoding='utf-8') as f:
    f.write(tukey_html_table)

print("\n操纵有效性检验完成！所有结果和图表已保存到当前目录。")