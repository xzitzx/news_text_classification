# coding: UTF-8
import torch
from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn
import os
from fastapi.middleware.cors import CORSMiddleware
from models.bert import Model, Config
import intel_extension_for_pytorch as ipex

# 初始化 FastAPI 应用
app = FastAPI(title="中文文本分类模型 API", description="基于 BERT 的新闻文本分类接口")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 允许所有来源
    allow_credentials=True,
    allow_methods=["*"],  # 允许所有请求方法 (GET, POST 等)
    allow_headers=["*"],  # 允许所有请求头
)
# 全局加载模型与配置
print("正在初始化配置与模型")
dataset_name = 'data_clean'
config = Config(dataset_name)

# 实例化模型并加载训练好的权重
model = Model(config).to(config.device)
# 加载权重文件
ckpt_path = config.save_path
if not os.path.exists(ckpt_path):
    raise FileNotFoundError(f"找不到模型权重文件: {ckpt_path}")

model.load_state_dict(torch.load(ckpt_path, map_location=config.device))
model.eval()
print("API 服务已准备就绪")


# 定义前端传入的数据格式
class Item(BaseModel):
    text: str


# 预测接口
@app.post("/predict", summary="文本分类预测接口")
def predict(item: Item):
    text = item.text
    encoded_inputs = config.tokenizer.batch_encode_plus(
        [text],
        padding='max_length',
        truncation=True,
        max_length=config.pad_size,
        return_tensors='pt'
    )
    input_ids = encoded_inputs['input_ids'].to(config.device)
    attention_mask = encoded_inputs['attention_mask'].to(config.device)
    seq_len = torch.sum(attention_mask, dim=1).to(config.device)
    x = (input_ids, seq_len, attention_mask)

    with torch.no_grad():
        outputs = model(x)
        # 获取最大概率对应的类别索引
        predic_idx = torch.max(outputs.data, 1)[1].cpu().numpy()[0]
    chinese_labels = ["市场", "房地产", "股市", "教育", "互联网", "法律", "国际", "体育", "游戏", "娱乐圈"]
    label_name = chinese_labels[predic_idx]

    return {
        "status": "success",
        "input_text": text,
        "predicted_label": label_name
    }

# 启动服务的入口
if __name__ == '__main__':
    uvicorn.run(app="app:app", host="127.0.0.1", port=8000, reload=True)