import pandas as pd
import numpy as np
import statsmodels.api as sm
import os
import matplotlib
matplotlib.use('Agg')  # 设置非交互式后端，避免GUI问题
import matplotlib.pyplot as plt
import seaborn as sns

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 1. 数据导入
file_path = r"C:\Users\Administrator\Desktop\论文写作\时间贫困实验\数据分析\实验一数据.xlsx"
df = pd.read_excel(file_path)

# 获取列名
col_names = df.columns.tolist()
time_poverty_col = col_names[2]
impulsive_consumption_col = col_names[3]

# 创建一个新的DataFrame，只包含我们需要的两列，并重命名（使用英文名称避免错误）
analysis_df = df[[time_poverty_col, impulsive_consumption_col]].copy()
analysis_df.columns = ['time_poverty', 'impulsive_consumption']

# 删除包含缺失值的行
analysis_df = analysis_df.dropna()

# 2. 简单线性回归: 时间贫困 -> 冲动消费
# 使用statsmodels的API而不是公式接口
X = analysis_df['time_poverty']
X = sm.add_constant(X)  # 添加常数项
y = analysis_df['impulsive_consumption']

model = sm.OLS(y, X).fit()
print("\n简单线性回归结果 (时间贫困 -> 冲动消费):")
print(model.summary())

# 保存回归结果
with open('实验一回归分析结果.txt', 'w', encoding='utf-8') as f:
    f.write(model.summary().as_text())

# 3. 可视化回归结果
plt.figure(figsize=(10, 6))
sns.regplot(x='time_poverty', y='impulsive_consumption', data=analysis_df,
            scatter_kws={'alpha':0.5}, line_kws={'color':'red'})
plt.title('时间贫困与冲动消费的回归关系')
plt.xlabel('时间贫困')
plt.ylabel('冲动消费')
plt.grid(True, linestyle='--', alpha=0.7)
plt.savefig('实验一回归分析图.png', dpi=300)
plt.close()  # 关闭图形，不显示

# 4. 输出关键回归指标
results_table = pd.DataFrame({
    '统计指标': ['R方', '调整R方', 'F值', 'p值', '时间贫困系数', '常数项', '样本量'],
    '数值': [model.rsquared, model.rsquared_adj, model.fvalue,
           model.f_pvalue, model.params['time_poverty'], model.params['const'], model.nobs]
})

print("\n回归关键指标：")
print(results_table)
results_table.to_csv('实验一回归关键指标.csv', index=False, encoding='utf-8-sig')

# 5. 残差分析
plt.figure(figsize=(12, 5))

# 残差vs拟合值散点图
plt.subplot(1, 2, 1)
plt.scatter(model.fittedvalues, model.resid, alpha=0.5)
plt.axhline(y=0, color='r', linestyle='-')
plt.title('残差vs拟合值')
plt.xlabel('拟合值')
plt.ylabel('残差')
plt.grid(True, linestyle='--', alpha=0.7)

# QQ图检验残差正态性
plt.subplot(1, 2, 2)
import scipy.stats as stats
stats.probplot(model.resid, dist="norm", plot=plt)
plt.title('残差QQ图')
plt.grid(True, linestyle='--', alpha=0.7)

plt.tight_layout()
plt.savefig('实验一残差分析.png', dpi=300)
plt.close()  # 关闭图形，不显示

# 6. 创建APA格式的结果表格（三线表）
# 格式化p值和其他值
def format_p(p):
    if p < 0.001:
        return "< .001"
    elif p < 0.01:
        return "< .01"
    elif p < 0.05:
        return "< .05"
    else:
        return f"{p:.3f}"

def format_number(x):
    return f"{x:.3f}"

apa_table = pd.DataFrame({
    '预测变量': ['常数项', '时间贫困'],
    'B': [format_number(model.params['const']), format_number(model.params['time_poverty'])],
    '标准误': [format_number(model.bse['const']), format_number(model.bse['time_poverty'])],
    't值': [format_number(model.tvalues['const']), format_number(model.tvalues['time_poverty'])],
    'p': [format_p(model.pvalues['const']), format_p(model.pvalues['time_poverty'])],
    '95% CI下限': [format_number(model.conf_int().iloc[0, 0]), format_number(model.conf_int().iloc[1, 0])],
    '95% CI上限': [format_number(model.conf_int().iloc[0, 1]), format_number(model.conf_int().iloc[1, 1])]
})

# 添加R方和F值信息
model_info = pd.DataFrame({
    '预测变量': [f"R² = {model.rsquared:.3f}", f"F({model.df_model}, {model.df_resid}) = {model.fvalue:.3f}, p {format_p(model.f_pvalue)}"],
    'B': ["", ""],
    '标准误': ["", ""],
    't值': ["", ""],
    'p': ["", ""],
    '95% CI下限': ["", ""],
    '95% CI上限': ["", ""]
})

# 合并表格
final_table = pd.concat([apa_table, model_info])

# 保存为CSV
final_table.to_csv('实验一回归结果三线表.csv', index=False, encoding='utf-8-sig')

# 生成HTML格式的三线表（可以复制到Word）
html_table = """
<table border="0" cellpadding="0" cellspacing="0" style="border-collapse: collapse; width: 100%;">
  <tr>
    <td colspan="7" style="border-top:1px solid black; border-bottom:1px solid black; padding: 5px;"><b>表1 时间贫困与冲动消费的回归分析结果</b></td>
  </tr>
  <tr style="border-bottom:1px solid black;">
    <td style="padding: 5px;"><b>预测变量</b></td>
    <td style="padding: 5px;"><b>B</b></td>
    <td style="padding: 5px;"><b>SE</b></td>
    <td style="padding: 5px;"><b>t</b></td>
    <td style="padding: 5px;"><b>p</b></td>
    <td style="padding: 5px;"><b>95% CI下限</b></td>
    <td style="padding: 5px;"><b>95% CI上限</b></td>
  </tr>
"""

# 添加主体行
for i, row in apa_table.iterrows():
    html_table += f"""
  <tr>
    <td style="padding: 5px;">{row['预测变量']}</td>
    <td style="padding: 5px;">{row['B']}</td>
    <td style="padding: 5px;">{row['标准误']}</td>
    <td style="padding: 5px;">{row['t值']}</td>
    <td style="padding: 5px;">{row['p']}</td>
    <td style="padding: 5px;">{row['95% CI下限']}</td>
    <td style="padding: 5px;">{row['95% CI上限']}</td>
  </tr>
"""

# 添加模型信息行
html_table += f"""
  <tr>
    <td colspan="7" style="border-bottom:1px solid black; padding: 5px;">
      <i>注.</i> R² = {model.rsquared:.3f}, F({model.df_model}, {model.df_resid}) = {model.fvalue:.3f}, p {format_p(model.f_pvalue)}
    </td>
  </tr>
</table>
"""

# 保存HTML表格
with open('实验一回归结果三线表.html', 'w', encoding='utf-8') as f:
    f.write(html_table)

print("\n实验一回归分析完成! 所有图表和结果已保存到当前目录。")
print("生成的三线表已保存为HTML文件，可以打开后复制到Word文档中使用。")