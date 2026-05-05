# coding: UTF-8
import torch
import torch.nn as nn
from transformers import BertModel, BertTokenizer
import yaml
import os



class Config(object):
    """配置参数"""

    def __init__(self, dataset_name):
        # 读取 YAML 配置文件
        yaml_path = 'config.yaml'
        if not os.path.exists(yaml_path):
            raise FileNotFoundError(f"找不到配置文件: {yaml_path}")

        with open(yaml_path, 'r', encoding='utf-8') as f:
            yaml_cfg = yaml.safe_load(f)

        # 从 YAML 加载参数
        self.model_name = yaml_cfg.get('model_name', 'bert')
        self.dataset_dir = yaml_cfg.get('dataset_dir', dataset_name)

        self.train_path = os.path.join(self.dataset_dir, 'data', 'train_cleaned.txt')
        self.dev_path = os.path.join(self.dataset_dir, 'data', 'dev_cleaned.txt')
        self.test_path = os.path.join(self.dataset_dir, 'data', 'test_cleaned.txt')
        class_file = os.path.join(self.dataset_dir, 'data', 'class.txt')

        self.class_list = [x.strip() for x in open(class_file, encoding='utf-8').readlines()]
        self.num_classes = len(self.class_list)

        self.save_path = os.path.join(self.dataset_dir, 'saved_dict', self.model_name + '.ckpt')
        os.makedirs(os.path.dirname(self.save_path), exist_ok=True)

        # 设备配置
        self.device = torch.device('xpu' if hasattr(torch, 'xpu') and torch.xpu.is_available() else 'cpu')

        # 训练参数
        self.require_improvement = yaml_cfg.get('require_improvement', 1000)
        self.num_epochs = yaml_cfg.get('num_epochs', 3)
        self.batch_size = yaml_cfg.get('batch_size', 128)
        self.pad_size = yaml_cfg.get('pad_size', 32)
        self.learning_rate = float(yaml_cfg.get('learning_rate', 5e-5))

        # BERT 参数
        self.bert_path = yaml_cfg.get('bert_path', 'bert-base-chinese')
        self.tokenizer = BertTokenizer.from_pretrained(self.bert_path)
        self.hidden_size = yaml_cfg.get('hidden_size', 768)


class Model(nn.Module):
    def __init__(self, config):
        super(Model, self).__init__()
        self.bert = BertModel.from_pretrained(config.bert_path)
        for param in self.bert.parameters():
            param.requires_grad = True
        self.fc = nn.Linear(config.hidden_size, config.num_classes)

    def forward(self, x):
        context = x[0]  # input_ids
        mask = x[2]  # attention_mask
        outputs = self.bert(context, attention_mask=mask)
        pooled = outputs.pooler_output  # [batch_size, hidden_size]

        out = self.fc(pooled)
        return out