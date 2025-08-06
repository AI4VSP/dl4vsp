# coding=utf-8

import numpy as np
import torch
from torch.utils.data import (DataLoader, RandomSampler, TensorDataset)
import re
from tqdm import tqdm


class InputExample(object):
    """单句子分类的 Example 类"""

    def __init__(self, guid, text_a, text_b=None, label=None):
        """Constructs a InputExample.

        Args:
            guid: Unique id for the example.
            text_a: string. The untokenized text of the first sequence. For single
            sequence tasks, only this sequence must be specified.
            text_b: (Optional) string. The untokenized text of the second sequence.
            Only must be specified for sequence pair tasks.
            label: (Optional) string. The label of the example. This should be
            specified for train and dev examples, but not for test examples.
        """
        self.guid = guid
        self.text_a = text_a
        self.text_b = text_b
        self.label = label


class InputFeatures(object):
    """A single set of features of data."""

    def __init__(self, idx, input_ids, input_mask, segment_ids, label_id):
        self.idx = idx
        self.input_ids = input_ids
        self.input_mask = input_mask
        self.segment_ids = segment_ids
        self.label_id = label_id


def convert_examples_to_features(x, y, label_list, max_seq_length,
                                 tokenizer):
    """Convert examples to features for multi-class classification.

    Args:
        x: List of input texts.
        y: List of label indices, where each index corresponds to the label of one sample.
        label_list: List of all possible labels.
        max_seq_length: Maximum sequence length.
        tokenizer: Tokenizer object.

    Returns:
        features: List of InputFeatures.
    """
    label_map = {label: i for i, label in enumerate(label_list)}
    features = []
    idx = 0
    for xi, yi in zip(x, y):
        #数据预处理
        text_row = xi
        text = re.sub(r'[^a-zA-Z\s]', '', text_row)
        tokens_a_row = tokenizer.tokenize(text)
        with open("./Utils/stop_words.txt", 'r', encoding='utf-8') as file:
            stopwords = file.read().splitlines()
        tokens_a = [word for word in tokens_a_row if word.lower() not in stopwords]

        if len(tokens_a) > max_seq_length - 2:
            tokens_a = tokens_a[:(max_seq_length - 2)]

        tokens = ["[CLS]"] + tokens_a + ["[SEP]"]
        segment_ids = [0] * len(tokens)

        input_ids = tokenizer.convert_tokens_to_ids(tokens)
        input_mask = [1] * len(input_ids)
        padding = [0] * (max_seq_length - len(input_ids))

        input_ids += padding
        input_mask += padding
        segment_ids += padding

        assert len(input_ids) == max_seq_length
        assert len(input_mask) == max_seq_length
        assert len(segment_ids) == max_seq_length

        label_id = label_map[yi]

        features.append(
            InputFeatures(idx=idx,
                          input_ids=input_ids,
                          input_mask=input_mask,
                          segment_ids=segment_ids,
                          label_id=label_id))  # 使用整数标签索引
        idx += 1

    return features

def convert_examples_to_features_xlnet(x, y, label_list, max_seq_length, tokenizer):
    """Convert examples to features for multi-class classification.

    Args:
        x: List of input texts.
        y: List of label indices, where each index corresponds to the label of one sample.
        label_list: List of all possible labels.
        max_seq_length: Maximum sequence length.
        tokenizer: Tokenizer object.

    Returns:
        features: List of InputFeatures.
    """
    label_map = {label: i for i, label in enumerate(label_list)}
    features = []
    idx = 0

    for xi, yi in zip(x, y):
        # 数据预处理
        text_row = xi.lower()
        text = re.sub(r'[^a-zA-Z\s]', '', text_row)
        tokens_a_row = tokenizer.tokenize(text)
        with open("./Utils/stop_words.txt", 'r', encoding='utf-8') as file:
            stopwords = file.read().splitlines()
        tokens_a = [word for word in tokens_a_row if word.lower() not in stopwords]


        tokens = []
        segment_ids = []

        for token in tokens_a:
            tokens.append(token)
            segment_ids.append(0)  # 假设所有 tokens_a 都属于段落0

        tokens.append("[SEP]")
        segment_ids.append(0)

        # 如果有 tokens_b 的情况（这里假设 tokens_b 是 xi 的另一部分）
        tokens_b = []  # 这里你可以根据实际情况提取 tokens_b
        if tokens_b:
            for token in tokens_b:
                tokens.append(token)
                segment_ids.append(1)  # 假设所有 tokens_b 都属于段落1
            tokens.append("[SEP]")
            segment_ids.append(1)

        tokens.append("[CLS]")
        segment_ids.append(2)  # 假设 CLS 属于段落2

        input_ids = tokenizer.convert_tokens_to_ids(tokens)
        input_mask = [1] * len(input_ids)
        padding = [0] * (max_seq_length - len(input_ids))

        input_ids += padding
        input_mask += padding
        segment_ids += padding

        assert len(input_ids) == max_seq_length
        assert len(input_mask) == max_seq_length
        assert len(segment_ids) == max_seq_length

        label_id = label_map[yi]

        features.append(
            InputFeatures(idx=idx,
                          input_ids=input_ids,
                          input_mask=input_mask,
                          segment_ids=segment_ids,
                          label_id=label_id))  # 使用整数标签索引
        idx += 1

    return features


def _truncate_seq_pair(tokens_a, tokens_b, max_length):
    """ 截断句子a和句子b，使得二者之和不超过 max_length """

    while True:
        total_length = len(tokens_a) + len(tokens_b)
        if total_length <= max_length:
            break
        if len(tokens_a) > len(tokens_b):
            tokens_a.pop()
        else:
            tokens_b.pop()


def convert_features_to_tensors(features, batch_size):
    """ 将 features 转化为 tensor，并塞入迭代器
    Args:
        features: InputFeatures, 样本 features 信息
        batch_size: batch 大小
    Returns:
        dataloader: 以 batch_size 为基础的迭代器
    """
    all_idx_ids = torch.tensor(
        [f.idx for f in features], dtype=torch.long)
    all_input_ids = torch.tensor(
        [f.input_ids for f in features], dtype=torch.long)
    all_input_mask = torch.tensor(
        [f.input_mask for f in features], dtype=torch.long)
    all_segment_ids = torch.tensor(
        [f.segment_ids for f in features], dtype=torch.long)
    all_label_ids = torch.tensor(
        [f.label_id for f in features], dtype=torch.long)

    data = TensorDataset(all_idx_ids, all_input_ids, all_input_mask,
                         all_segment_ids, all_label_ids)

    sampler = RandomSampler(data)
    # if data_type == "test":
    #     dataloader = DataLoader(data, sampler=sampler, batch_size=batch_size)
    # else:
    dataloader = DataLoader(data, sampler=sampler, batch_size=batch_size, drop_last=True)

    return dataloader
