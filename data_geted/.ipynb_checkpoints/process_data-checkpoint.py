import sqlite3
import os
import json
import pandas as pd
import random


# 创建标签映射字典  Classifier_utils里有
# label_map = {"LOW": 0, "MEDIUM": 1, "HIGH": 2, "CRITICAL": 3}

train_set = 0.6
test_set = 0.2
val_set = 0.2
"""
对表格加工
"""
def Ordered_Database():
    # 连接数据库
    conn = sqlite3.connect('CVE_bugs.db')
    cursor = conn.cursor()

    # 创建临时表
    cursor.execute('''
        CREATE TABLE temp_CVE_data AS
        SELECT * FROM CVE_data
        ORDER BY cve_id ASC;
    ''')

    # 清空原始表
    cursor.execute('DELETE FROM CVE_data;')

    # 将排序后的数据插入原始表
    cursor.execute('''
        INSERT INTO CVE_data (cve_id, description, score)
        SELECT cve_id, description, score
        FROM temp_CVE_data;
    ''')

    # 提交事务
    conn.commit()
    print("排序完成！")

    # 关闭连接
    conn.close()


#筛选表格，去除掉没有数据的CVE
def Screen():
    conn =sqlite3.connect('CVE_bugs.db')
    cursor = conn.cursor()

    column_name = 'score'
    values_to_filter = ('N/A', -1.0)
    query = f"SELECT * FROM CVE_data WHERE {column_name} NOT IN (?, ?)"
    cursor.execute(query, (values_to_filter[0], values_to_filter[1]))
    results = cursor.fetchall()
    new_conn, new_cursor = CreatedTable()
    for row in results:
        new_cursor.execute('INSERT INTO CVE_data (cve_id, description, score) VALUES (?,?,?)', (row[1], row[2], row[3]))
    new_conn.commit()
    print("筛选完成！")

def CreatedTable():
    # 检查是否存在数据库
    db_file_path = 'CVE_bugs_Screened.db'

    if os.path.exists(db_file_path):
        # 存在则删除原来所有数据库文件
        os.remove(db_file_path)
        print("检查到并删除原有数据库")
    else:
        print("新建一个数据库")
    # 连接数据库
    conn = sqlite3.connect('CVE_bugs_Screened.db')
    cursor = conn.cursor()

    # 定义创建表的句子
    create_table_sql = '''
          CREATE TABLE IF NOT EXISTS CVE_data (
              id INTEGER PRIMARY KEY,
              cve_id TEXT NOT NULL,
              description TEXT NOT NULL,
              score REAL
          )
          '''
    cursor.execute(create_table_sql)
    conn.commit()
    return conn, cursor


def to_json():
    conn = sqlite3.connect('CVE_bugs_Screened.db')
    cursor = conn.cursor()
    cursor.execute("SELECT cve_id, description, score FROM CVE_data")
    rows = cursor.fetchall()
    conn.close()

    # 将格式变成字典类型
    result = []
    score_count = {}  # 用于统计每个评分的数量

    for row in rows:
        # cve_id = row[0]
        description = row[1]
        score = row[2]

        cve_dict = {
            # "cve_id": cve_id,
            "description": description,
            "score": score
        }

        result.append(cve_dict)

        # 统计每个评分的数量
        if score in score_count:
            score_count[score] += 1
        else:
            score_count[score] = 1

    # 存到 JSON 文件中
    json_file_path = "CVE_bugs_Screened.json"
    with open(json_file_path, 'w') as json_file:
        json.dump(result, json_file, indent=2)

    print("数据存储到 JSON 文件成功！")

    # 读取 JSON 文件并处理描述文本
    with open(json_file_path, 'r') as json_file:
        data = json.load(json_file)

    # 处理描述文本中的 '\r\n\r'
    for item in data:
        item['description'] = item['description'].replace('\r\n\r', '')
        item['description'] = item['description'].replace('\n', '')
        item['description'] = item['description'].replace('\t', '')

    # 重新写入 JSON 文件
    with open(json_file_path, 'w') as json_file:
        json.dump(data, json_file, indent=2)

    print("已经去除 JSON 文件中描述文本符号！")

    # 打印每个评分的漏洞数量
    print("每个评分的漏洞数量：")
    for score, count in score_count.items():
        print(f"Score {score}: {count}")


# def to_json():
#     conn = sqlite3.connect('CVE_bugs_Screened.db')
#     cursor = conn.cursor()
#     cursor.execute("SELECT * FROM CVE_data")
#     rows = cursor.fetchall()
#     conn.close()
#
#     # 将格式变成字典类型
#     result = []
#     for row in rows:
#         cve_dict = {
#             # "cve_id": row[1],
#             "description": row[2],
#             "score": row[3]
#         }
#         result.append(cve_dict)
#
#     # 存到 JSON 文件中
#     json_file_path = "CVE_bugs_Screened.json"
#     with open(json_file_path, 'w') as json_file:
#         json.dump(result, json_file, indent=2)
#
#     print("数据存储到 JSON 文件成功！")
#
#     # 读取 JSON 文件并处理描述文本
#     with open(json_file_path, 'r') as json_file:
#         data = json.load(json_file)
#
#     # 处理描述文本中的 '\r\n\r'
#     for item in data:
#         item['description'] = item['description'].replace('\r\n\r', '')
#         item['description'] = item['description'].replace('\n', '')
#         item['description'] = item['description'].replace('\t', '')
#
#     # 重新写入 JSON 文件
#     with open(json_file_path, 'w') as json_file:
#         json.dump(data, json_file, indent=2)
#
#     print("已经去除 JSON 文件中描述文本符号！")

def split_data(data, train_ratio, test_ratio, val_ratio):
    total_samples = len(data)
    train_size = int(train_ratio * total_samples)
    test_size = int(test_ratio * total_samples)
    val_size = int(val_ratio * total_samples)
    # val_size = total_samples - train_size - test_size

    # 打乱数据
    # random.shuffle(data)

    # 划分数据集
    train_data = data[:train_size]
    test_data = data[train_size:train_size + test_size]
    val_data = data[train_size + test_size:train_size + test_size + val_size]
    # val_data = data[train_size + test_size:]

    return train_data, test_data, val_data

def write_tsv_file(data, filename):
    with open(filename, 'w', encoding='utf-8') as f:
        # 写入标题行，包括 description 和 score
        f.write("description\tlabel\n")
        for item in data:
            line = '\t'.join(map(str, item.values())) + '\n'
            f.write(line)

def json_to_tsv(json_file, train_ratio, test_ratio, val_ratio):
    with open(json_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 划分数据集
    train_data, test_data, val_data = split_data(data, train_ratio, test_ratio, val_ratio)


    # 写入 TSV 文件
    write_tsv_file(train_data, '../Utils/train.tsv')
    print("training data size : " + str(len(train_data)))
    write_tsv_file(test_data, '../Utils/test.tsv')
    print("testing data size : " + str(len(test_data)))
    write_tsv_file(val_data, '../Utils/dev.tsv')
    print("valing data size : " + str(len(val_data)))

    print("数据集转换完成！")




# def to_json():
#     conn = sqlite3.connect('CVE_bugs_Screened.db')
#     cursor = conn.cursor()
#     cursor.execute("SELECT * FROM CVE_data")
#     rows = cursor.fetchall()
#     conn.close()
#     #将格式变成字典类型
#     result = []
#     for row in rows:
#         cve_dict = {
#             "cve_id" : row[1],
#             "description" : row[2],
#             "score" : row[3]
#         }
#         result.append(cve_dict)
#
#     #存到json文件中
#     json_file_path = "CVE_bugs_Screened.json"
#     with open(json_file_path, 'w') as json_file:
#         json.dump(result, json_file, indent=2)
#
#     print("数据存储到json文件成功！")

# def train_test_dev():
#     conn = sqlite3.connect('CVE_bugs_Screened.db')
#     cursor = conn.cursor()
#     cursor.execute("SELECT * FROM CVE_data")
#     data = cursor.fetchall()
#
#     # 假设数据库中的列名为 'sentence' 和 'label'
#     df = pd.read_sql_query("SELECT description, score FROM CVE_data", conn)
#
#     # 创建标签映射字典
#     label_map = {"LOW": 0, "MEDIUM": 1, "HIGH": 2, "CRITICAL": 3}
#
#     # 将标签映射为整数
#     df['score'] = df['score'].map(label_map)
#
#     # 转换为列表形式的数据
#     data = df.values.tolist()
#
#     # 随机化数据
#     random.shuffle(data)
#
#     # 计算划分的边界索引
#     total_samples = len(data)
#     train_size = int(0.7 * total_samples)
#     test_size = int(0.15 * total_samples)
#     val_size = total_samples - train_size - test_size
#
#     # 划分数据集
#     train_data = data[:train_size]
#     test_data = data[train_size:train_size + test_size]
#     val_data = data[train_size + test_size:]
#
#     # 训练集文件
#     with open('train_1.tsv', 'w', encoding='utf-8') as f_train:
#         for item in train_data:
#             line = '\t'.join(map(str, item)).rstrip() + '\n'  # 去除末尾的换行符
#             f_train.write(line)
#
#     # 测试集文件
#     with open('test.tsv', 'w', encoding='utf-8') as f_test:
#         for item in test_data:
#             line = '\t'.join(map(str, item)).rstrip() + '\n'  # 假设数据是列表形式
#             f_test.write(line)
#
#     # 验证集文件
#     with open('dev.tsv', 'w', encoding='utf-8') as f_val:
#         for item in val_data:
#             line = '\t'.join(map(str, item)).rstrip() + '\n'  # 假设数据是列表形式
#             f_val.write(line)
#
#     conn.close()





# def extract_des_and_score():
#     # 读取JSON文件并提取description和score到两个不同的列表
#     json_file_path = "./CVE_bugs_Screened.json"
#     with open(json_file_path, 'r') as json_file:
#         json_data = json.load(json_file)
#
#     descriptions = [item["description"] for item in json_data]
#     scores = [item["score"] for item in json_data]
#
#     return descriptions, scores

    # print("Descriptions列表:", descriptions)
    # print("Scores列表:", scores)





if __name__ == "__main__":
    # Ordered_Database()
    Screen()
    to_json()
    # 调用函数将 JSON 文件转换为 TSV 文件
    json_to_tsv('CVE_bugs_Screened.json',train_set, test_set, val_set)
    # extract_des_and_score()
    # train_test_dev()
