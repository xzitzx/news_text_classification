import os


def clean_exact_noise(input_path, output_path):
    cleaned_count = 0
    total_count = 0

    print(f"正在清洗文件: {input_path}")

    with open(input_path, 'r', encoding='utf-8') as fin, \
            open(output_path, 'w', encoding='utf-8') as fout:

        for line in fin:
            total_count += 1

            if "噪声数据1" in line:
                cleaned_count += 1
                continue

            fout.write(line)

    print("清洗完成")
    print(f"总数据量: {total_count}")
    print(f"删除数量: {cleaned_count}")
    print(f"保存至: {output_path}")


if __name__ == "__main__":
    INPUT_FILE = './data/dev.txt'
    OUTPUT_FILE = './data/dev_cleaned.txt'

    clean_exact_noise(INPUT_FILE, OUTPUT_FILE)