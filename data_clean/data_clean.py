import pandas as pd
import re
import zhconv
from sklearn.model_selection import train_test_split
import os
import glob


INPUT_DIR = '../datas/data1'
OUTPUT_DIR = 'data'


def clean_text(text):
    if not isinstance(text, str):
        return ""

    # 1. 繁体转简体
    text = zhconv.convert(text, 'zh-cn')

    # 2. 清除平台前缀 (正则匹配)
    prefix_pattern = r'^(新浪新闻|网易资讯|知乎热榜|B站热评|抖音头条)[:：]?\s*'
    text = re.sub(prefix_pattern, '', text)

    # 3. 去除 HTML 标签
    html_pattern = r'<[^>]+>'
    text = re.sub(html_pattern, '', text)

    # 4. 删除无效字符和特殊符号
    special_chars_pattern = r'[★※◆→◎#￥%]'
    text = re.sub(special_chars_pattern, '', text)

    # 5. 清除文本中内容重复 (连续重叠词去重)
    text = re.sub(r'(.+?)\1+', r'\1', text)

    return text.strip()


def process_data(input_dir, output_dir):
    print(f"从目录 '{input_dir}' 读取多个原始数据文件...")

    all_dfs = []
    # 获取目录下所有名为 data_part_ 开头的文件路径
    file_pattern = os.path.join(input_dir, 'data_part_*')
    file_list = glob.glob(file_pattern)

    if not file_list:
        print(f"错误: 在 {input_dir} 下找不到任何数据文件")
        return

    # 循环读取所有切片文件
    for file_path in file_list:
        try:
            df_part = pd.read_csv(file_path, encoding='utf-8')
            all_dfs.append(df_part)
        except Exception as e:
            print(f"读取文件 {file_path} 时出错: {e}")
    df = pd.concat(all_dfs, ignore_index=True)
    initial_count = len(df)
    print(f"共读取了 {len(file_list)} 个文件，合并后包含 {initial_count} 条原始数据。")

    TEXT_COLUMN = 'title'
    LABEL_COLUMN = 'label'

    if TEXT_COLUMN not in df.columns or LABEL_COLUMN not in df.columns:
        print(f"错误: 找不到列名 '{TEXT_COLUMN}' 或 '{LABEL_COLUMN}'。")
        print(f"当前文件的列名为: {list(df.columns)}")
        return

    df.dropna(subset=[TEXT_COLUMN, LABEL_COLUMN], inplace=True)
    df.drop_duplicates(subset=[TEXT_COLUMN], inplace=True)
    print("进行文本清洗")
    df[TEXT_COLUMN] = df[TEXT_COLUMN].apply(clean_text)
    df = df[df[TEXT_COLUMN] != ""]
    print(f"清洗完成。清洗后剩余 {len(df)} 条有效数据。")
    print("正在按 8:1:1 划分数据集...")
    train_df, temp_df = train_test_split(df, test_size=0.2, stratify=df[LABEL_COLUMN], random_state=42)
    dev_df, test_df = train_test_split(temp_df, test_size=0.5, stratify=temp_df[LABEL_COLUMN], random_state=42)
    print(f"划分结果 - 训练集: {len(train_df)}条, 验证集: {len(dev_df)}条, 测试集: {len(test_df)}条")

    # 4. 保存为 txt 格式 (文本 \t 标签)
    os.makedirs(output_dir, exist_ok=True)

    def save_to_txt(dataframe, filename):
        path = os.path.join(output_dir, filename)
        with open(path, 'w', encoding='utf-8') as f:
            for _, row in dataframe.iterrows():
                clean_content = str(row[TEXT_COLUMN]).replace('\n', ' ').replace('\t', ' ')
                f.write(f"{clean_content}\t{row[LABEL_COLUMN]}\n")
        print(f"已保存: {path}")

    save_to_txt(train_df, 'train.txt')
    save_to_txt(dev_df, 'dev.txt')
    save_to_txt(test_df, 'test.txt')
    print("完成")


if __name__ == "__main__":
    process_data(INPUT_DIR, OUTPUT_DIR)