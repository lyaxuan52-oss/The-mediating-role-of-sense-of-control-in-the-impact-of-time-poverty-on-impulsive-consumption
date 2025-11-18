import pandas as pd
import numpy as np
import matplotlib

matplotlib.use('Agg')  # 设置非交互式后端
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from statsmodels.formula.api import ols
from scipy import stats
import statsmodels.formula.api as smf
import os

# 设置输出目录为桌面上的专用文件夹
output_dir = r"C:\Users\Administrator\Desktop\中介效应分析完整版_迫选量表"
os.makedirs(output_dir, exist_ok=True)
print(f"将保存所有文件到: {output_dir}")

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

try:
    # 1. 读取数据
    file_path = r"C:\Users\Administrator\Desktop\论文写作\时间贫困实验\数据分析\实验二数据.xlsx"
    df = pd.read_excel(file_path)
    print("成功读取数据")

    # 获取列名
    cols = df.columns.tolist()

    # 2. 修改列名为易于理解的中文名称 - 修改此处使用第9列作为冲动消费指标
    rename_dict = {
        cols[0]: '组别',
        cols[3]: '控制感前测',
        cols[5]: '控制感后测',
        cols[6]: '控制感变化',
        cols[8]: '冲动消费'  # 修改为使用第9列数据
    }
    df = df.rename(columns=rename_dict)

    # 3. 进行直接对比编码，聚焦时间贫困vs时间富裕的对比
    # 创建对比编码变量：时间贫困组=1，时间富裕组=-1，控制组=0
    df['时间对比'] = 0  # 默认值为0（控制组）
    df.loc[df['组别'] == 2, '时间对比'] = 1  # 时间贫困组 = 1
    df.loc[df['组别'] == 1, '时间对比'] = -1  # 时间富裕组 = -1

    # 4. 将分组变量转换为类别标签(用于展示)
    group_labels = {1: '时间富裕组', 2: '时间贫困组', 3: '控制组'}
    df['组别标签'] = df['组别'].map(group_labels)

    # 5. 描述性统计
    desc_stats = df.groupby('组别标签')[['控制感变化', '冲动消费']].agg(['count', 'mean', 'std'])
    print("\n各组描述性统计：")
    print(desc_stats)


    # 添加95%置信区间函数
    def ci95(x):
        return stats.sem(x) * stats.t.ppf(0.975, len(x) - 1)


    # 创建更详细的描述性统计表
    detailed_desc = {}
    for var in ['控制感变化', '冲动消费']:
        group_data = df.groupby('组别标签')[var].agg(['count', 'mean', 'std'])
        group_data['95%CI'] = df.groupby('组别标签')[var].apply(ci95)
        group_data['95%CI下限'] = group_data['mean'] - group_data['95%CI']
        group_data['95%CI上限'] = group_data['mean'] + group_data['95%CI']
        detailed_desc[var] = group_data

    # 6. 中介效应检验 - 聚焦时间贫困vs时间富裕对比
    # 6.1 总效应检验（c路径）
    model_c = smf.ols('冲动消费 ~ 时间对比', data=df).fit()
    print("\n总效应检验（c路径）:")
    print(model_c.summary().tables[1])

    # 6.2 自变量对中介变量的效应（a路径）
    model_a = smf.ols('控制感变化 ~ 时间对比', data=df).fit()
    print("\n自变量对中介变量的效应（a路径）:")
    print(model_a.summary().tables[1])

    # 6.3 中介变量对因变量的效应（b路径）和直接效应（c'路径）
    model_b_cprime = smf.ols('冲动消费 ~ 时间对比 + 控制感变化', data=df).fit()
    print("\n中介变量对因变量的效应（b路径）和直接效应（c'路径）:")
    print(model_b_cprime.summary().tables[1])

    # 7. Bootstrap估计间接效应
    n_bootstrap = 5000
    np.random.seed(42)  # 设置随机种子以复现结果

    # 存储Bootstrap结果
    indirect_effects = []

    n = len(df)
    print("\n开始Bootstrap分析...")
    for i in range(n_bootstrap):
        # 进度报告
        if i % 1000 == 0:
            print(f"  Bootstrap进度: {i}/{n_bootstrap}")

        # 有放回地抽样
        indices = np.random.randint(0, n, n)
        bootstrap_sample = df.iloc[indices]

        # 路径a
        model_a_boot = smf.ols('控制感变化 ~ 时间对比', data=bootstrap_sample).fit()
        a_effect = model_a_boot.params['时间对比']

        # 路径b
        model_b_boot = smf.ols('冲动消费 ~ 时间对比 + 控制感变化', data=bootstrap_sample).fit()
        b_effect = model_b_boot.params['控制感变化']

        # 间接效应 a×b
        indirect_effect = a_effect * b_effect
        indirect_effects.append(indirect_effect)

    # 计算间接效应统计量
    indirect_effect_point = np.mean(indirect_effects)
    indirect_effect_ci = np.percentile(indirect_effects, [2.5, 97.5])
    print("Bootstrap分析完成!")

    # 总效应和直接效应
    total_effect = model_c.params['时间对比']
    direct_effect = model_b_cprime.params['时间对比']

    # 计算中介效应比例
    if total_effect != 0:
        mediation_proportion = indirect_effect_point / total_effect
    else:
        mediation_proportion = 0

    # 8. 输出中介效应分析结果
    print("\n中介效应分析结果 (时间贫困vs时间富裕):")
    print(f"总效应 (c路径): {total_effect:.4f}")
    print(f"对控制感变化的效应 (a路径): {model_a.params['时间对比']:.4f}")
    print(f"控制感变化对冲动消费的效应 (b路径): {model_b_cprime.params['控制感变化']:.4f}")
    print(f"直接效应 (c'路径): {direct_effect:.4f}")
    print(f"间接效应 (a×b): {indirect_effect_point:.4f}")
    print(f"间接效应95%置信区间: [{indirect_effect_ci[0]:.4f}, {indirect_effect_ci[1]:.4f}]")
    print(f"中介效应比例: {mediation_proportion:.4f} ({mediation_proportion * 100:.2f}%)")

    # 判断中介效应类型
    if (indirect_effect_ci[0] > 0 and indirect_effect_ci[1] > 0) or (
            indirect_effect_ci[0] < 0 and indirect_effect_ci[1] < 0):
        if direct_effect != 0 and (model_b_cprime.pvalues['时间对比'] < 0.05):
            mediation_type = "部分中介"
        else:
            mediation_type = "完全中介"
    else:
        mediation_type = "不存在显著的中介效应"

    print(f"中介效应类型: {mediation_type}")

    print("\n开始保存结果文件...")

    # 9. 输出三线表格式的结果
    # 1) 描述性统计三线表
    desc_html_table = """
    <table border="0" cellpadding="0" cellspacing="0" style="border-collapse: collapse; width: 100%;">
      <tr>
        <td colspan="7" style="border-top:1px solid black; border-bottom:1px solid black; padding: 5px;"><b>表1 各组控制感变化和冲动消费(迫选得分)的描述性统计</b></td>
      </tr>
      <tr style="border-bottom:1px solid black;">
        <td style="padding: 5px;"><b>变量</b></td>
        <td style="padding: 5px;"><b>组别</b></td>
        <td style="padding: 5px;"><b>样本量</b></td>
        <td style="padding: 5px;"><b>均值</b></td>
        <td style="padding: 5px;"><b>标准差</b></td>
        <td style="padding: 5px;"><b>95%CI下限</b></td>
        <td style="padding: 5px;"><b>95%CI上限</b></td>
      </tr>
    """

    variables = ['控制感变化', '冲动消费']
    for i, var in enumerate(variables):
        var_data = detailed_desc[var]
        for j, (group, row) in enumerate(var_data.iterrows()):
            # 添加分割线，仅在变量之间
            if j == 0 and i > 0:
                border = ' style="border-top:1px solid #CCCCCC;"'
            else:
                border = ''

            desc_html_table += f"""
      <tr{border}>
        <td style="padding: 5px;">{var if j == 0 else ''}</td>
        <td style="padding: 5px;">{group}</td>
        <td style="padding: 5px;">{int(row['count'])}</td>
        <td style="padding: 5px;">{row['mean']:.2f}</td>
        <td style="padding: 5px;">{row['std']:.2f}</td>
        <td style="padding: 5px;">{row['95%CI下限']:.2f}</td>
        <td style="padding: 5px;">{row['95%CI上限']:.2f}</td>
      </tr>
    """

    desc_html_table += """
    </table>
    """

    desc_file = os.path.join(output_dir, '中介效应描述性统计三线表_迫选.html')
    with open(desc_file, 'w', encoding='utf-8') as f:
        f.write(desc_html_table)
    print(f"已保存HTML文件: {desc_file}")


    # 2) 中介效应回归分析三线表
    # 格式化p值函数
    def format_p(p):
        if p < 0.001:
            return "< .001"
        elif p < 0.01:
            return f"= {p:.3f}**"
        elif p < 0.05:
            return f"= {p:.3f}*"
        else:
            return f"= {p:.3f}"


    # 总效应模型 c路径 - 使用实际值而不是代码
    c_html_table = f"""
    <table border="0" cellpadding="0" cellspacing="0" style="border-collapse: collapse; width: 100%;">
      <tr>
        <td colspan="5" style="border-top:1px solid black; border-bottom:1px solid black; padding: 5px;"><b>表2 总效应模型（c路径）: 冲动消费(迫选得分) ~ 时间条件</b></td>
      </tr>
      <tr style="border-bottom:1px solid black;">
        <td style="padding: 5px;"><b>预测变量</b></td>
        <td style="padding: 5px;"><b>系数</b></td>
        <td style="padding: 5px;"><b>标准误</b></td>
        <td style="padding: 5px;"><b>t值</b></td>
        <td style="padding: 5px;"><b>p值</b></td>
      </tr>
      <tr>
        <td style="padding: 5px;">常数项</td>
        <td style="padding: 5px;">{model_c.params['Intercept']:.3f}</td>
        <td style="padding: 5px;">{model_c.bse['Intercept']:.3f}</td>
        <td style="padding: 5px;">{model_c.tvalues['Intercept']:.3f}</td>
        <td style="padding: 5px;">{format_p(model_c.pvalues['Intercept'])}</td>
      </tr>
      <tr style="border-bottom:1px solid black;">
        <td style="padding: 5px;">时间对比(贫困vs富裕)</td>
        <td style="padding: 5px;">{model_c.params['时间对比']:.3f}</td>
        <td style="padding: 5px;">{model_c.bse['时间对比']:.3f}</td>
        <td style="padding: 5px;">{model_c.tvalues['时间对比']:.3f}</td>
        <td style="padding: 5px;">{format_p(model_c.pvalues['时间对比'])}</td>
      </tr>
      <tr>
        <td colspan="5" style="padding: 5px;">R² = {model_c.rsquared:.3f}, 调整R² = {model_c.rsquared_adj:.3f}, F({model_c.df_model:.0f}, {model_c.df_resid:.0f}) = {model_c.fvalue:.3f}, p {format_p(model_c.f_pvalue)}</td>
      </tr>
    </table>
    """

    c_file = os.path.join(output_dir, '中介效应总效应模型三线表_迫选.html')
    with open(c_file, 'w', encoding='utf-8') as f:
        f.write(c_html_table)
    print(f"已保存HTML文件: {c_file}")

    # a路径模型
    a_html_table = f"""
    <table border="0" cellpadding="0" cellspacing="0" style="border-collapse: collapse; width: 100%;">
      <tr>
        <td colspan="5" style="border-top:1px solid black; border-bottom:1px solid black; padding: 5px;"><b>表3 a路径模型: 控制感变化 ~ 时间条件</b></td>
      </tr>
      <tr style="border-bottom:1px solid black;">
        <td style="padding: 5px;"><b>预测变量</b></td>
        <td style="padding: 5px;"><b>系数</b></td>
        <td style="padding: 5px;"><b>标准误</b></td>
        <td style="padding: 5px;"><b>t值</b></td>
        <td style="padding: 5px;"><b>p值</b></td>
      </tr>
      <tr>
        <td style="padding: 5px;">常数项</td>
        <td style="padding: 5px;">{model_a.params['Intercept']:.3f}</td>
        <td style="padding: 5px;">{model_a.bse['Intercept']:.3f}</td>
        <td style="padding: 5px;">{model_a.tvalues['Intercept']:.3f}</td>
        <td style="padding: 5px;">{format_p(model_a.pvalues['Intercept'])}</td>
      </tr>
      <tr style="border-bottom:1px solid black;">
        <td style="padding: 5px;">时间对比(贫困vs富裕)</td>
        <td style="padding: 5px;">{model_a.params['时间对比']:.3f}</td>
        <td style="padding: 5px;">{model_a.bse['时间对比']:.3f}</td>
        <td style="padding: 5px;">{model_a.tvalues['时间对比']:.3f}</td>
        <td style="padding: 5px;">{format_p(model_a.pvalues['时间对比'])}</td>
      </tr>
      <tr>
        <td colspan="5" style="padding: 5px;">R² = {model_a.rsquared:.3f}, 调整R² = {model_a.rsquared_adj:.3f}, F({model_a.df_model:.0f}, {model_a.df_resid:.0f}) = {model_a.fvalue:.3f}, p {format_p(model_a.f_pvalue)}</td>
      </tr>
    </table>
    """

    a_file = os.path.join(output_dir, '中介效应a路径模型三线表_迫选.html')
    with open(a_file, 'w', encoding='utf-8') as f:
        f.write(a_html_table)
    print(f"已保存HTML文件: {a_file}")

    # b和c'路径模型
    bc_html_table = f"""
    <table border="0" cellpadding="0" cellspacing="0" style="border-collapse: collapse; width: 100%;">
      <tr>
        <td colspan="5" style="border-top:1px solid black; border-bottom:1px solid black; padding: 5px;"><b>表4 b和c'路径模型: 冲动消费(迫选得分) ~ 时间条件 + 控制感变化</b></td>
      </tr>
      <tr style="border-bottom:1px solid black;">
        <td style="padding: 5px;"><b>预测变量</b></td>
        <td style="padding: 5px;"><b>系数</b></td>
        <td style="padding: 5px;"><b>标准误</b></td>
        <td style="padding: 5px;"><b>t值</b></td>
        <td style="padding: 5px;"><b>p值</b></td>
      </tr>
      <tr>
        <td style="padding: 5px;">常数项</td>
        <td style="padding: 5px;">{model_b_cprime.params['Intercept']:.3f}</td>
        <td style="padding: 5px;">{model_b_cprime.bse['Intercept']:.3f}</td>
        <td style="padding: 5px;">{model_b_cprime.tvalues['Intercept']:.3f}</td>
        <td style="padding: 5px;">{format_p(model_b_cprime.pvalues['Intercept'])}</td>
      </tr>
      <tr>
        <td style="padding: 5px;">时间对比(c')</td>
        <td style="padding: 5px;">{model_b_cprime.params['时间对比']:.3f}</td>
        <td style="padding: 5px;">{model_b_cprime.bse['时间对比']:.3f}</td>
        <td style="padding: 5px;">{model_b_cprime.tvalues['时间对比']:.3f}</td>
        <td style="padding: 5px;">{format_p(model_b_cprime.pvalues['时间对比'])}</td>
      </tr>
      <tr style="border-bottom:1px solid black;">
        <td style="padding: 5px;">控制感变化(b)</td>
        <td style="padding: 5px;">{model_b_cprime.params['控制感变化']:.3f}</td>
        <td style="padding: 5px;">{model_b_cprime.bse['控制感变化']:.3f}</td>
        <td style="padding: 5px;">{model_b_cprime.tvalues['控制感变化']:.3f}</td>
        <td style="padding: 5px;">{format_p(model_b_cprime.pvalues['控制感变化'])}</td>
      </tr>
      <tr>
        <td colspan="5" style="padding: 5px;">R² = {model_b_cprime.rsquared:.3f}, 调整R² = {model_b_cprime.rsquared_adj:.3f}, F({model_b_cprime.df_model:.0f}, {model_b_cprime.df_resid:.0f}) = {model_b_cprime.fvalue:.3f}, p {format_p(model_b_cprime.f_pvalue)}</td>
      </tr>
    </table>
    """

    bc_file = os.path.join(output_dir, '中介效应b和c路径模型三线表_迫选.html')
    with open(bc_file, 'w', encoding='utf-8') as f:
        f.write(bc_html_table)
    print(f"已保存HTML文件: {bc_file}")

    # 3) 中介效应结果三线表
    indirect_effect_se = np.std(indirect_effects)

    med_html_table = """
    <table border="0" cellpadding="0" cellspacing="0" style="border-collapse: collapse; width: 100%;">
      <tr>
        <td colspan="5" style="border-top:1px solid black; border-bottom:1px solid black; padding: 5px;"><b>表5 Bootstrap法估计的中介效应(5000次抽样)</b></td>
      </tr>
      <tr style="border-bottom:1px solid black;">
        <td style="padding: 5px;"><b>效应</b></td>
        <td style="padding: 5px;"><b>点估计值</b></td>
        <td style="padding: 5px;"><b>标准误</b></td>
        <td style="padding: 5px;"><b>95%CI下限</b></td>
        <td style="padding: 5px;"><b>95%CI上限</b></td>
      </tr>
    """

    # 计算标准误
    total_effect_se = model_c.bse['时间对比']
    direct_effect_se = model_b_cprime.bse['时间对比']

    med_html_table += f"""
      <tr>
        <td style="padding: 5px;">总效应(c)</td>
        <td style="padding: 5px;">{total_effect:.3f}</td>
        <td style="padding: 5px;">{total_effect_se:.3f}</td>
        <td style="padding: 5px;">{total_effect - 1.96 * total_effect_se:.3f}</td>
        <td style="padding: 5px;">{total_effect + 1.96 * total_effect_se:.3f}</td>
      </tr>
      <tr>
        <td style="padding: 5px;">直接效应(c')</td>
        <td style="padding: 5px;">{direct_effect:.3f}</td>
        <td style="padding: 5px;">{direct_effect_se:.3f}</td>
        <td style="padding: 5px;">{direct_effect - 1.96 * direct_effect_se:.3f}</td>
        <td style="padding: 5px;">{direct_effect + 1.96 * direct_effect_se:.3f}</td>
      </tr>
      <tr style="border-bottom:1px solid black;">
        <td style="padding: 5px;">间接效应(a×b)</td>
        <td style="padding: 5px;">{indirect_effect_point:.3f}</td>
        <td style="padding: 5px;">{indirect_effect_se:.3f}</td>
        <td style="padding: 5px;">{indirect_effect_ci[0]:.3f}</td>
        <td style="padding: 5px;">{indirect_effect_ci[1]:.3f}</td>
      </tr>
    """

    # 添加中介效应占比和类型
    med_html_table += f"""
      <tr>
        <td colspan="5" style="padding: 5px;"><b>中介效应比例:</b> {mediation_proportion * 100:.2f}% (间接效应/总效应)</td>
      </tr>
      <tr>
        <td colspan="5" style="padding: 5px;"><b>中介效应类型:</b> {mediation_type}</td>
      </tr>
    </table>
    """

    med_file = os.path.join(output_dir, '中介效应结果三线表_迫选.html')
    with open(med_file, 'w', encoding='utf-8') as f:
        f.write(med_html_table)
    print(f"已保存HTML文件: {med_file}")

    # 10. 可视化 - 中介效应路径图
    print("\n开始绘制图表...")
    try:
        plt.figure(figsize=(12, 8))

        # 节点位置 - 改进布局使图更清晰
        x = [0.2, 0.8, 0.5]
        y = [0.5, 0.5, 0.2]  # 调整垂直位置，使三个节点形成一个倒三角形

        # 增大节点之间的距离
        node_size = 3500  # 稍微增大节点尺寸
        node_color = 'lightblue'

        # 绘制节点 - 添加边缘线使节点更清晰
        plt.scatter(x, y, s=node_size, c=node_color, zorder=2, edgecolors='black', linewidth=1.5)

        # 添加节点标签 - 调整字体大小
        plt.text(x[0], y[0], '时间条件\n(贫困=1, 富裕=-1)', ha='center', va='center', fontsize=14)
        plt.text(x[1], y[1], '控制感变化', ha='center', va='center', fontsize=14)
        plt.text(x[2], y[2], '冲动消费\n(迫选得分)', ha='center', va='center', fontsize=14)  # 修改标签

        # 绘制箭头 - 使用不同样式区分路径
        plt.annotate('', xy=(x[1], y[1]), xytext=(x[0], y[0]),
                     arrowprops=dict(arrowstyle='->', color='blue', lw=2), zorder=1)  # a路径，蓝色
        plt.annotate('', xy=(x[2], y[2]), xytext=(x[1], y[1]),
                     arrowprops=dict(arrowstyle='->', color='green', lw=2), zorder=1)  # b路径，绿色
        plt.annotate('', xy=(x[2], y[2]), xytext=(x[0], y[0]),
                     arrowprops=dict(arrowstyle='->', color='red', lw=2, linestyle='--'), zorder=1)  # c'路径，红色虚线


        # 添加显著性标记函数
        def get_sig_stars(p):
            if p < 0.001:
                return "***"
            elif p < 0.01:
                return "**"
            elif p < 0.05:
                return "*"
            else:
                return "ns"


        # 添加路径系数，改进标签位置避免重叠
        a_coef = model_a.params['时间对比']
        b_coef = model_b_cprime.params['控制感变化']
        c_coef = model_c.params['时间对比']
        c_prime_coef = model_b_cprime.params['时间对比']

        a_p = model_a.pvalues['时间对比']
        b_p = model_b_cprime.pvalues['控制感变化']
        c_p = model_c.pvalues['时间对比']
        c_prime_p = model_b_cprime.pvalues['时间对比']

        a_sig = get_sig_stars(a_p)
        b_sig = get_sig_stars(b_p)
        c_sig = get_sig_stars(c_p)
        c_prime_sig = get_sig_stars(c_prime_p)

        # 调整系数标签位置，使其不重叠
        plt.text((x[0] + x[1]) / 2, (y[0] + y[1]) / 2 + 0.07, f"a = {a_coef:.3f}{a_sig}",
                 ha='center', fontsize=14, bbox=dict(facecolor='white', alpha=0.7, boxstyle='round,pad=0.2'))
        plt.text((x[1] + x[2]) / 2 + 0.07, (y[1] + y[2]) / 2, f"b = {b_coef:.3f}{b_sig}",
                 ha='center', fontsize=14, bbox=dict(facecolor='white', alpha=0.7, boxstyle='round,pad=0.2'))
        plt.text((x[0] + x[2]) / 2 - 0.12, (y[0] + y[2]) / 2, f"c' = {c_prime_coef:.3f}{c_prime_sig}",
                 ha='center', fontsize=14, bbox=dict(facecolor='white', alpha=0.7, boxstyle='round,pad=0.2'))

        plt.title('控制感在时间贫困与冲动消费关系中的中介作用\n(冲动消费采用情境模拟投射迫选得分)', fontsize=16, pad=20)

        # 添加底部信息框，调整位置和样式
        summary_text = (f"总效应 c = {c_coef:.3f}{c_sig}\n"
                        f"间接效应 a×b = {indirect_effect_point:.3f} [95% CI: {indirect_effect_ci[0]:.3f}, {indirect_effect_ci[1]:.3f}]\n"
                        f"中介效应比例: {mediation_proportion * 100:.2f}%")

        plt.figtext(0.5, 0.02, summary_text, ha='center', fontsize=13,
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7, pad=0.7))

        plt.axis('off')
        plt.tight_layout()

        path_file = os.path.join(output_dir, '中介效应路径图_迫选.png')
        plt.savefig(path_file, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"已保存图片: {path_file}")
    except Exception as e:
        print(f"路径图保存出错: {e}")

    # 11. 可视化 - 组间差异条形图
    try:
        plt.figure(figsize=(15, 6))

        plt.subplot(1, 3, 1)
        sns.barplot(x='组别标签', y='冲动消费', data=df,
                    order=['时间贫困组', '控制组', '时间富裕组'],
                    capsize=0.1, err_kws={'linewidth': 1.5})
        plt.title('各组冲动消费得分(迫选得分)', fontsize=14)  # 修改标题
        plt.xlabel('实验组别', fontsize=12)
        plt.ylabel('冲动消费得分', fontsize=12)
        plt.grid(True, linestyle='--', alpha=0.7)

        plt.subplot(1, 3, 2)
        sns.barplot(x='组别标签', y='控制感变化', data=df,
                    order=['时间贫困组', '控制组', '时间富裕组'],
                    capsize=0.1, err_kws={'linewidth': 1.5})
        plt.title('各组控制感变化', fontsize=14)
        plt.xlabel('实验组别', fontsize=12)
        plt.ylabel('控制感变化量', fontsize=12)
        plt.grid(True, linestyle='--', alpha=0.7)

        plt.subplot(1, 3, 3)
        colors = {'时间贫困组': 'red', '控制组': 'green', '时间富裕组': 'blue'}
        for group, group_df in df.groupby('组别标签'):
            plt.scatter(group_df['控制感变化'], group_df['冲动消费'],
                        label=group, color=colors[group], alpha=0.7)

        sns.regplot(x='控制感变化', y='冲动消费', data=df,
                    scatter=False, ci=None, color='black', line_kws={'linestyle': '--'})

        plt.title('控制感变化与冲动消费关系(迫选得分)', fontsize=14)  # 修改标题
        plt.xlabel('控制感变化', fontsize=12)
        plt.ylabel('冲动消费得分', fontsize=12)
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.legend()

        plt.tight_layout()

        bar_file = os.path.join(output_dir, '中介效应组间差异_迫选.png')
        plt.savefig(bar_file, dpi=300)
        plt.close()
        print(f"已保存图片: {bar_file}")
    except Exception as e:
        print(f"条形图保存出错: {e}")

    # 12. 验证文件是否存在
    print("\n验证保存的文件是否存在:")
    files = [desc_file, c_file, a_file, bc_file, med_file, path_file, bar_file]
    for file in files:
        print(f"  {os.path.basename(file)}: {'存在' if os.path.exists(file) else '不存在'}")

    print("\n中介效应分析完成！所有结果和图表已保存到:", output_dir)

    # 尝试自动打开输出文件夹
    try:
        import subprocess

        subprocess.run(['explorer', output_dir])
        print("已自动打开结果文件夹")
    except Exception as e:
        print(f"无法自动打开文件夹: {e}")

except Exception as e:
    print(f"\n程序出错: {e}")
    import traceback

    traceback.print_exc()