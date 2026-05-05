import os


def generate_class_txt(data_dir):
    train_file = os.path.join(data_dir, 'train.txt')
    class_file = os.path.join(data_dir, 'class.txt')

    if not os.path.exists(train_file):
        print(f"错误：找不到文件 {train_file}")
        return

    unique_labels = set()

    print(f"正在从 {train_file} 中提取类别...")
    # 读取 train.txt，提取第二列的标签
    with open(train_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            parts = line.split('\t')
            if len(parts) == 2:
                label = parts[1]
                unique_labels.add(label)

    sorted_labels = sorted(list(unique_labels))
    print(f"提取完毕！共发现 {len(sorted_labels)} 个不重复的类别。")
    with open(class_file, 'w', encoding='utf-8') as f:
        for label in sorted_labels:
            f.write(f"{label}\n")

    print(f"类别名单已成功保存至：{class_file}")
    print("-----------------------------------")
    print("当前数据集包含的类别有：")
    for i, label in enumerate(sorted_labels):
        print(f"{i}: {label}")
    print("-----------------------------------")


if __name__ == "__main__":
    DATA_DIR = 'data_clean/data'
    generate_class_txt(DATA_DIR)