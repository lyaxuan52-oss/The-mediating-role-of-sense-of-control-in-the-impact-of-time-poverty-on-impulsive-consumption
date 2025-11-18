import pandas as pd
import numpy as np


# 导入原始数据（使用原始字符串处理路径）
file_path = r"C:\Users\Administrator\Desktop\论文写作\时间贫困实验\数据分析\整合data\问卷1.xlsx"
raw_data = pd.read_excel(file_path)

# 创建新的数据框架存储处理后的数据
exp1_data = pd.DataFrame()

# 提取性别和年龄（修正：性别在第七列，年龄在第八列）
exp1_data['性别'] = raw_data.iloc[:, 6]  # 第七列，索引为6
exp1_data['年龄'] = raw_data.iloc[:, 7]  # 第八列，索引为7

# 计算时间贫困感知量表得分
# 提取第9-17列数据（索引从0开始，所以是8-16）
time_poverty_items = raw_data.iloc[:, 8:17].copy()

# 第5题反向计分（在数据中是第13列，索引为12）
time_poverty_items.iloc[:, 4] = 8 - time_poverty_items.iloc[:, 4]  # 7+1-原始分数

# 计算平均分
exp1_data['时间贫困感知量表得分'] = time_poverty_items.mean(axis=1)

# 计算冲动购买倾向量表得分
# 提取第18-26列数据（索引从0开始，所以是17-25）
impulse_buying_items = raw_data.iloc[:, 17:26].copy()

# 第8题反向计分（在数据中是第25列，索引为7）
impulse_buying_items.iloc[:, 7] = 6 - impulse_buying_items.iloc[:, 7]  # 5+1-原始分数

# 计算平均分
exp1_data['冲动购买倾向量表得分'] = impulse_buying_items.mean(axis=1)

# 保存处理后的数据
exp1_data.to_excel("实验一数据.xlsx", index=False)

# 输出描述性统计信息
descriptive_stats = exp1_data.describe()
print("实验一数据处理完成，描述性统计结果：")
print(descriptive_stats)