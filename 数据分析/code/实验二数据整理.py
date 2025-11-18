import pandas as pd
import numpy as np
import os



# 定义文件路径（根据实际位置调整）
file_path_A = r"C:\Users\Administrator\Desktop\论文写作\时间贫困实验\数据分析\整合data\问卷2-A.xlsx"  # 时间富裕组
file_path_B = r"C:\Users\Administrator\Desktop\论文写作\时间贫困实验\数据分析\整合data\问卷2-B.xlsx"  # 时间贫困组
file_path_C = r"C:\Users\Administrator\Desktop\论文写作\时间贫困实验\数据分析\整合data\问卷2-C.xlsx"  # 控制组


# 函数：处理每个组的数据
def process_group_data(file_path, group_code):
    # 读取数据
    data = pd.read_excel(file_path)

    # 提取基本信息
    processed_data = pd.DataFrame()
    processed_data['组别'] = [group_code] * len(data)  # 添加组别编码
    processed_data['性别'] = data.iloc[:, 0]
    processed_data['年龄'] = data.iloc[:, 1]

    # 计算控制感前测得分
    control_pre_items = data.iloc[:, 2:6].copy()
    # 第4题反向计分
    control_pre_items.iloc[:, 3] = 6 - control_pre_items.iloc[:, 3]  # 5+1-原始分数
    processed_data['控制感前测'] = control_pre_items.mean(axis=1)

    # 计算操作有效性检验分数
    manipulation_check = data.iloc[:, 7:10].copy()
    processed_data['操作有效性检验'] = manipulation_check.mean(axis=1)

    # 计算控制感后测得分
    control_post_items = data.iloc[:, 10:14].copy()
    # 第4题反向计分
    control_post_items.iloc[:, 3] = 6 - control_post_items.iloc[:, 3]  # 5+1-原始分数
    processed_data['控制感后测'] = control_post_items.mean(axis=1)

    # 计算控制感变化
    processed_data['控制感变化'] = processed_data['控制感后测'] - processed_data['控制感前测']

    # 计算冲动购买倾向得分
    impulse_items = data.iloc[:, 14:23].copy()
    # 第8题反向计分（在数据中是第22列，索引为7）
    impulse_items.iloc[:, 7] = 6 - impulse_items.iloc[:, 7]  # 5+1-原始分数
    processed_data['冲动购买倾向'] = impulse_items.mean(axis=1)

    # 提取模拟投射选择
    processed_data['模拟投射选择'] = data.iloc[:, 23]

    return processed_data


# 处理三个组的数据
data_group_1 = process_group_data(file_path_A, 1)  # 时间富裕组
data_group_2 = process_group_data(file_path_B, 2)  # 时间贫困组
data_group_3 = process_group_data(file_path_C, 3)  # 控制组

# 合并三个组的数据
combined_data = pd.concat([data_group_1, data_group_2, data_group_3], ignore_index=True)

# 按组别排序
combined_data = combined_data.sort_values(by='组别')

# 保存合并后的数据
combined_data.to_excel("实验二数据.xlsx", index=False)

# 输出描述性统计信息
print("实验二数据处理完成，各组样本量：")
print(combined_data['组别'].value_counts())
print("\n描述性统计：")
print(combined_data.describe())

# 按组别查看各变量的均值
group_means = combined_data.groupby('组别').mean()
print("\n各组均值：")
print(group_means)