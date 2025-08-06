# coding=utf-8
import random
import numpy as np
import time
from tqdm import tqdm
import os
import json

import torch
import torch.nn as nn
from collections import defaultdict

from pytorch_pretrained_bert.tokenization import BertTokenizer
from pytorch_pretrained_bert.modeling import BertConfig, WEIGHTS_NAME, CONFIG_NAME
from pytorch_pretrained_bert.optimization import BertAdam
from transformers import AutoTokenizer, AutoModel

from Utils.utils import get_device
from Utils.load_datatsets import load_data, load_data_xlnet, json_to_data, json_to_data_test

from train_evalute import train, evaluate
from sklearn.model_selection import KFold
from sklearn.model_selection import StratifiedShuffleSplit

from Downstream_Models.LSTM import LSTM
from Downstream_Models.LSTMATT import LSTMATT
from Downstream_Models.CNN import CNN
from Downstream_Models.MLP import MLP
from Downstream_Models.Linear import Linear
from datetime import datetime

import warnings
warnings.filterwarnings("ignore", category=UserWarning, message="This overload of add_ is deprecated")
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn.metrics")


def main(config, model_times, label_list):
    global model
    global tokenizer
    gpu_ids = [int(device_id) for device_id in config.gpu_ids.split()]
    device, n_gpu = get_device(gpu_ids[0])
    if n_gpu > 1:
        n_gpu = len(gpu_ids)
    import torch
    print(f"当前设备: {torch.cuda.get_device_name(device)}")

    config.train_batch_size = config.train_batch_size // config.gradient_accumulation_steps

    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    if n_gpu > 0:
        torch.cuda.manual_seed_all(config.seed)
    tokenizer_path_map = {
        "Bert": "./Bert/bert_config",
        "Roberta": "./Roberta/roberta_config",
        "CodeBert": "./CodeBert/codebert_config",
        "Albert": "./Albert/albert_config",
        "XLNet": "./xlnet/xlnet_config"
    }

    for prefix, path in tokenizer_path_map.items():
        if config.model_name.startswith(prefix):
            tokenizer = AutoTokenizer.from_pretrained(path)
            break
    else:
        raise ValueError(f"Unsupported model name: {config.model_name}")

    num_classes = len(label_list)
    print("num_classes numbers: ", num_classes)
    x_row, y_row = json_to_data()
    x = x_row
    y= y_row

    if config.do_train:

        criterion = nn.CrossEntropyLoss()
        criterion = criterion.to(device)

        train_num = 0
        print("model name is {}".format(config.model_name))

        from sklearn.model_selection import StratifiedKFold
        stratified_kfold = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
        folds = list(stratified_kfold.split(x, y))

        output_model_file = os.path.normpath(os.path.join(config.output_dir, WEIGHTS_NAME))
        output_config_file = os.path.normpath(os.path.join(config.output_dir, CONFIG_NAME))

        for i, (train_indices, test_indices) in enumerate(folds):
            print(f"^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^第{i + 1}折")
            x_train = [x[idx] for idx in train_indices]
            y_train = [y[idx] for idx in train_indices]
            x_test = [x[idx] for idx in test_indices]
            y_test = [y[idx] for idx in test_indices]

            model_class_map = {
                "LSTM": LSTM,
                "CNN": CNN,
                "LSTMATT": LSTMATT,
                "MLP": MLP,
                "Linear": Linear
            }

            base_model_path_map = {
                "Roberta": "./Roberta/roberta_config",
                "Bert": "./Bert/bert_config",
                "CodeBert": "./CodeBert/codebert_config",
                "Albert": "./Albert/albert_config",
                "XLNet": "./xlnet/xlnet_config"
            }

            model_name = config.model_name
            for prefix in base_model_path_map:
                if model_name.startswith(prefix):
                    base_path = base_model_path_map[prefix]
                    base_model = AutoModel.from_pretrained(base_path)
                    sub_model_type = model_name[len(prefix):]
                    break
            else:
                raise ValueError(f"Unsupported model name: {model_name}")

            if sub_model_type in model_class_map:
                model_class = model_class_map[sub_model_type]

                kwargs = {
                    "config": config,
                    "base_model": base_model,
                    "num_classes": num_classes,
                    "input_size": 768
                }

                if model_class == LSTM or model_class == LSTMATT:
                    kwargs["rnn_hidden_size"] = config.hidden_size
                if model_class == CNN:
                    kwargs["n_filters"] = config.filter_num
                    kwargs["filter_sizes"] = [int(val) for val in config.filter_sizes.split()]

                model = model_class(**kwargs)
            else:
                raise ValueError(f"Unsupported sub model type: {sub_model_type}")

            model.to(device)

            if n_gpu > 1:
                model = torch.nn.DataParallel(model, device_ids=gpu_ids)

            """ 优化器准备 """
            param_optimizer = list(model.named_parameters())
            no_decay = ['bias', 'LayerNorm.bias', 'LayerNorm.weight']
            optimizer_grouped_parameters = [
                {'params': [p for n, p in param_optimizer if not any(
                    nd in n for nd in no_decay)], 'weight_decay': 0.01},
                {'params': [p for n, p in param_optimizer if any(
                    nd in n for nd in no_decay)], 'weight_decay': 0.0}
            ]

            train_dataloader, train_examples_len = load_data(
                x=x_train, y=y_train, tokenizer=tokenizer, max_length=config.max_seq_length, batch_size=config.train_batch_size, label_list=label_list)
            test_dataloader, test_examples_len = load_data(
                x=x_test, y=y_test, tokenizer=tokenizer, max_length=config.max_seq_length, batch_size=config.test_batch_size, label_list=label_list)

            num_train_optimization_steps = int(
                train_examples_len / config.train_batch_size / config.gradient_accumulation_steps) * config.num_train_epochs

            optimizer = BertAdam(optimizer_grouped_parameters,
                                 lr=config.learning_rate,
                                 warmup=config.warmup_proportion,
                                 t_total=num_train_optimization_steps)

            train(config, config.num_train_epochs, n_gpu, model, train_dataloader, optimizer,
                  criterion, config.gradient_accumulation_steps, device, label_list, output_model_file, output_config_file,
                  config.log_dir, config.print_step)

            res = torch.load(output_model_file)
            model.load_state_dict(res, False)
            model.to(device)

            test_loss, test_acc, test_report, test_auc = evaluate(config, model, test_dataloader, criterion, device, label_list)

            print(f"-------------- Test {train_num + 1:02}-------------")
            print(f'\t  Loss: {test_loss: .3f} | Acc: {test_acc * 100: .3f} %')

            for label in label_list:
                print('\t {}: Precision: {} | recall: {} | f1 score: {}'.format(
                    label, test_report[label]['precision'], test_report[label]['recall'], test_report[label]['f1-score']))
            print_list = ['macro avg', 'weighted avg']

            for label in print_list:
                print('\t {}: Precision: {} | recall: {} | f1 score: {}'.format(
                    label, test_report[label]['precision'], test_report[label]['recall'], test_report[label]['f1-score']))
            print('\n\n')

            train_num+=1

    end_time = datetime.now()
    formatted_time = end_time.strftime("%Y-%m-%d %H:%M:%S")
    print("结束时间:", formatted_time)

