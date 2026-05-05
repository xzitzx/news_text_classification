# coding: UTF-8
import torch
from torch.utils.data import Dataset, DataLoader
import time
from datetime import timedelta


def get_time_dif(start_time):
    """获取已使用时间"""
    end_time = time.time()
    time_dif = end_time - start_time
    return timedelta(seconds=int(round(time_dif)))


class MyTextDataset(Dataset):

    def __init__(self, filepath, config):
        self.data = []

        label_to_idx = {label: idx for idx, label in enumerate(config.class_list)}

        # 读取清洗好的 txt 文件
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                lin = line.strip()
                if not lin:
                    continue
                parts = lin.split(maxsplit=1)
                if len(parts) == 2:
                    content, label_str = parts[0], parts[1]
                    if label_str in label_to_idx:
                        self.data.append((content, label_to_idx[label_str]))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


def collate_fn(batch, config):
    """
    批处理函数：将 batch 中零散的数据整合，并使用 Tokenizer 转为模型输入格式
    """
    texts = [item[0] for item in batch]
    labels = [item[1] for item in batch]
    encoded_inputs = config.tokenizer(
        texts,
        padding='max_length',  # 自动填充到相同长度
        truncation=True,  # 超出截断
        max_length=config.pad_size,  # 最大长度
        return_tensors='pt'  # 返回 PyTorch Tensor 格式
    )

    input_ids = encoded_inputs['input_ids'].to(config.device)
    attention_mask = encoded_inputs['attention_mask'].to(config.device)
    labels = torch.tensor(labels, dtype=torch.long).to(config.device)
    seq_len = torch.sum(attention_mask, dim=1).to(config.device)
    x = (input_ids, seq_len, attention_mask)

    return x, labels


def build_dataset(config):
    """实例化三个数据集"""
    print("正在加载训练集...")
    train_dataset = MyTextDataset(config.train_path, config)
    print("正在加载验证集...")
    dev_dataset = MyTextDataset(config.dev_path, config)
    print("正在加载测试集...")
    test_dataset = MyTextDataset(config.test_path, config)
    return train_dataset, dev_dataset, test_dataset


def build_dataloader(dataset, config, is_train=False):
    """构建 PyTorch 原生的 DataLoader"""
    collate = lambda batch: collate_fn(batch, config)

    dataloader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=is_train,
        collate_fn=collate
    )
    return dataloader