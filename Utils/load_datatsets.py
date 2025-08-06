import os
import sys
import csv
import json
import random

from .Classifier_utils import InputExample, convert_examples_to_features, convert_features_to_tensors, convert_examples_to_features_xlnet


def read_tsv(filename):
    with open(filename, "r", encoding='utf-8') as f:
            reader = csv.reader(f, delimiter="\t")
            lines = []
            for line in reader:
                lines.append(line)
            return lines

def load_tsv_dataset(filename, set_type):
    """
    文件内数据格式: sentence  label
    """
    examples = []
    lines = read_tsv(filename)
    for (i, line) in enumerate(lines):
        try:
            # if i == 0:
            #     continue
            guid = i
            text_a = line[0].lower()
            label = line[1]
            examples.append(
                InputExample(guid=guid, text_a=text_a, text_b=None, label=label))
        except IndexError:
            # print(f"Issue with line {i}: {line}. Skipping...")
            continue
    return examples


def load_data(x, y, tokenizer, max_length, batch_size, label_list):
    x = x
    y = y

    features = convert_examples_to_features(
        x, y, label_list, max_length, tokenizer)

    dataloader = convert_features_to_tensors(features, batch_size)

    examples_len = len(x)

    return dataloader, examples_len

def load_data_xlnet(x, y, tokenizer, max_length, batch_size, label_list):
    x = x
    y = y

    features = convert_examples_to_features_xlnet(
        x, y, label_list, max_length, tokenizer)

    dataloader = convert_features_to_tensors(features, batch_size)

    examples_len = len(x)

    return dataloader, examples_len

def json_to_data():
    # 获取数据
    data_json = "./data_geted/severity_data/CVE_bugs_Screened_ne.json"

    x = []
    y = []

    # 读取JSON文件并提取description和score
    with open(data_json, 'r', encoding='utf-8') as f:
        data = json.load(f)
        for item in data:
            # 提取description和score字段
            description = item.get('description', '')
            labels = item.get('score', '')

            # 添加到x和y列表中
            x.append(description)
            y.append(labels)

    # 打乱数据
    combined = list(zip(x, y))
    random.shuffle(combined)
    x, y = zip(*combined)

    return list(x), list(y)

def json_to_data_test():
    # 获取数据
    data_json = "./data_geted/sampled_vulnerabilities.json"

    x = []
    y = []

    # 读取JSON文件并提取description和score
    with open(data_json, 'r') as f:
        data = json.load(f)
        for item in data:
            # 提取description和score字段
            description = item.get('description', '')
            labels = item.get('score', '')

            # 添加到x和y列表中
            x.append(description)
            y.append(labels)


    return x,y