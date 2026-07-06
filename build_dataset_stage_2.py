"""
[!warning] 注意，这个处理脚本过时了不使用

构建第二阶段的训练集、验证集和测试集
使用 GDPH 数据作为训练集和验证集，ZJH 数据作为测试集
确保其他待预测的标签不出现在模型的输入部分
确保格式和表格数据特征与第一阶段一致
"""

import json
import os
import random
from pathlib import Path

# 定义待预测的标签列
PREDICTION_LABELS = [
    "ROP",
    "分区",
    "分期",
    "Plus（0=无、1=有、2=AP-ROP）",
    "是否治疗",
    "是否复发",
]

# 定义最终使用的标签
FINAL_LABEL = "是否治疗"

# 定义标签映射，处理不同医院的标签列名
LABEL_MAPPING = {"是否治疗": "是否治疗", "有无治疗": "是否治疗", "有无rop": "ROP"}

# 定义统一的特征列名映射
# 以 GDPH 的列名为标准，ZJH 的列名映射到 GDPH 的列名
ZJH2GDPH_COLUMN_MAPPING = {
    # ZJH 可能的列名映射到 GDPH 的列名
    "性别": "性别（0=男，1=女）",
    "出生体重": "出生体重（g）",
    "出生胎龄": "出生胎龄（周）",
    "阿氏评分1min": "阿氏评分 1min",
    "阿氏评分5min": "阿氏评分 5min",
    "小于胎龄": "小于胎龄",
    "宫内窘迫": "宫内窘迫",
    "出生窒息": "出生窒息",
    "新生儿呼吸窘迫综合症": "新生儿呼吸窘迫综合症",
    "支气管肺发育不良": "支气管肺发育不良",
    "支气管肺发育不良 ": "支气管肺发育不良",
    "非创伤性新生儿脑室内出血": "非创伤性新生儿脑室内出血",
    "败血症": "败血症",
    "缺血缺氧性脑病": "缺血缺氧性脑病",
    "新生儿肺炎": "新生儿肺炎",
    "坏死性小肠结肠炎": "坏死性小肠结肠炎",
    "动脉导管未闭": "动脉导管未闭",
    "动脉导管未闭 ": "动脉导管未闭",
    "病理性黄疸": "病理性黄疸",
    "母亲年龄": "母亲年龄",
    "剖宫产术新生儿": "剖宫产术新生儿",
    "剖宫产术新生儿 ": "剖宫产术新生儿",
    "多胎妊娠": "多胎妊娠",
    "多胎妊娠 ": "多胎妊娠",
    "试管婴儿IVF-ET": "试管婴儿IVF-ET",
    "妊娠期高血压": "妊娠期高血压",
    " 妊娠期高血压": "妊娠期高血压",
    "妊娠期糖尿病": "妊娠期糖尿病",
    " 妊娠期糖尿病": "妊娠期糖尿病",
    "宫内感染": "宫内感染",
    "宫内感染 ": "宫内感染",
    "糖皮质激素治疗": "糖皮质激素治疗",
    "糖皮质激素治疗 ": "糖皮质激素治疗",
    "机械辅助呼吸": "机械辅助呼吸",
    " 机械辅助呼吸": "机械辅助呼吸",
    "白细胞计数G/L": "白细胞计数G/L",
    "红细胞计数T/L": "红细胞计数T/L",
    "血红蛋白量G/L": "血红蛋白量G/L",
    " 血红蛋白量G/L": "血红蛋白量G/L",
    "血细胞压积HCT": "血细胞压积HCT",
    " 血细胞压积HCT": "血细胞压积HCT",
    "血小板计数G/L": "血小板计数G/L",
    "中性粒细胞计数G/L": "中性粒细胞计数G/L",
    "淋巴细胞计数G/L": "淋巴细胞计数G/L",
    "单核细胞计数G/L": "单核细胞计数G/L",
    "总胆红素umol/L": "总胆红素umol/L",
    " 总胆红素umol/L": "总胆红素umol/L",
    " 性别（0=男，1=女）": "性别（0=男，1=女）",
}

# 新数据集到GDPH标准列名的映射
SFY2GDPH_COLUMN_MAPPING = {
    # 基本信息
    "SEX（女0男1）": "性别（0=男，1=女）",
    "性别": "性别（0=男，1=女）",
    "出生胎龄": "出生胎龄（周）",
    "胎龄": "出生胎龄（周）",
    "出生体重(g)": "出生体重（g）",
    "出生体重": "出生体重（g）",
    # 阿氏评分
    "阿氏评分1M": "阿氏评分 1min",
    "阿氏评分5M": "阿氏评分 5min",
    # 并发症
    "新生儿呼吸窘迫综合征": "新生儿呼吸窘迫综合症",  # 注意"征"和"症"的区别
    "支气管肺发育不良": "支气管肺发育不良",
    "肺炎": "新生儿肺炎",
    "败血症": "败血症",
    "坏死性小肠结肠炎": "坏死性小肠结肠炎",
    "动脉导管未闭": "动脉导管未闭",
    "病理性黄疸": "病理性黄疸",
    "缺血缺氧性脑病": "缺血缺氧性脑病",
    "窒息": "出生窒息",
    "宫内窘迫": "宫内窘迫",
    "小于胎龄": "小于胎龄",  # 如果存在的话
    # 母亲因素
    "母亲年龄": "母亲年龄",
    "剖宫产": "剖宫产术新生儿",
    "多胎": "多胎妊娠",
    "试管": "试管婴儿IVF-ET",
    "妊娠期高血压": "妊娠期高血压",
    "妊娠期糖尿病": "妊娠期糖尿病",
    "感染": "宫内感染",
    # 治疗相关
    "机械辅助呼吸（时长）": "机械辅助呼吸",
    # 实验室指标
    "白细胞计数": "白细胞计数G/L",
    "红细胞计数": "红细胞计数T/L",
    "血红蛋白": "血红蛋白量G/L",
    "血小板": "血小板计数G/L",
    "红细胞比容": "血细胞压积HCT",
    "总胆红素": "总胆红素umol/L",
    # 保留原有的映射以保持兼容性
    "中性粒细胞计数G/L": "中性粒细胞计数G/L",
    "淋巴细胞计数G/L": "淋巴细胞计数G/L",
    "单核细胞计数G/L": "单核细胞计数G/L",
}

# 定义标准特征列名（从 GDPH 数据集提取）
STANDARD_FEATURES = [
    "性别（0=男，1=女）",
    "出生体重（g）",
    "出生胎龄（周）",
    "阿氏评分 1min",
    "阿氏评分 5min",
    "小于胎龄",
    "宫内窘迫",
    "出生窒息",
    "新生儿呼吸窘迫综合症",
    "支气管肺发育不良",
    "非创伤性新生儿脑室内出血",
    "败血症",
    "缺血缺氧性脑病",
    "新生儿肺炎",
    "坏死性小肠结肠炎",
    "动脉导管未闭",
    "病理性黄疸",
    "母亲年龄",
    "剖宫产术新生儿",
    "多胎妊娠",
    "试管婴儿IVF-ET",
    "妊娠期高血压",
    "妊娠期糖尿病",
    "宫内感染",
    "糖皮质激素治疗",
    "机械辅助呼吸",
    "白细胞计数G/L",
    "红细胞计数T/L",
    "血红蛋白量G/L",
    "血细胞压积HCT",
    "血小板计数G/L",
    "中性粒细胞计数G/L",
    "淋巴细胞计数G/L",
    "单核细胞计数G/L",
    "总胆红素umol/L",
]


def load_dataset(dataset_path):
    """加载数据集"""
    with open(dataset_path, "r", encoding="utf-8") as f:
        return json.load(f)


def process_sample(sample, all_samples, mapping: dict):
    """处理单个样本，确保其他待预测标签不出现在输入中"""
    # 提取图像目录
    image_dir = sample.get("image_dir", "")

    # 提取图像列表
    images = []
    if image_dir and os.path.exists(image_dir):
        for img_file in os.listdir(image_dir):
            if img_file.endswith((".jpg", ".jpeg", ".png", ".bmp")):
                images.append(os.path.join(image_dir, img_file))

    # 提取表格数据，排除其他待预测标签
    tabular_data = {}

    # 构建临时映射，处理不同医院的列名差异
    temp_data = {}
    for key, value in sample.items():
        if key not in PREDICTION_LABELS and key not in [
            "image_dir",
            "ID",
            "姓名",
            "检查时间",
        ]:
            # 应用列名映射，去除前后空格
            clean_key = key.strip()
            mapped_key = mapping.get(key, mapping.get(clean_key, clean_key))
            # 确保映射后的键在标准特征中
            if mapped_key in STANDARD_FEATURES:
                temp_data[mapped_key] = value

    # 按照标准特征列名构建表格数据，确保所有样本的特征列一致
    for feature in STANDARD_FEATURES:
        tabular_data[feature] = temp_data.get(feature, "")

    # 提取最终标签，处理不同医院的标签列名
    label = ""

    # 首先尝试从当前样本中提取标签
    for key, value in sample.items():
        if key in LABEL_MAPPING:
            label_value = sample.get(key, "")
            # 检查标签值是否为有效的数字或字符串，包括0值
            str_value = str(label_value).strip()
            if str_value not in ["nan", "NaN", ""]:
                label = str_value
                break

    # 如果标签为空或nan，尝试使用同一个ID的其他样本的标签值来填充
    if not label or label in ["nan", "NaN", ""]:
        sample_id = sample.get("ID", "")
        if sample_id:
            for other_sample in all_samples:
                if other_sample.get("ID", "") == sample_id and other_sample != sample:
                    for key, value in other_sample.items():
                        if key in LABEL_MAPPING:
                            label_value = other_sample.get(key, "")
                            str_value = str(label_value).strip()
                            if str_value not in ["nan", "NaN", ""]:
                                label = str_value
                                break
                    if label and label not in ["nan", "NaN", ""]:
                        break

    # 确保标签不为空或nan
    if not label or label in ["nan", "NaN", ""]:
        label = ""

    return {
        "images": images,
        "tabular_data": tabular_data,
        "label": label,
        "ID": sample.get("ID", ""),
        "检查时间": sample.get("检查时间", ""),
    }


def process_sample_external_sfy(sample, all_samples):
    """处理单个样本，确保其他待预测标签不出现在输入中"""
    # 提取图像目录
    image_dir = sample.get("image_dir", "")

    # 提取图像列表
    images = []
    if image_dir and os.path.exists(image_dir):
        for img_file in os.listdir(image_dir):
            if img_file.endswith((".jpg", ".jpeg", ".png", ".bmp")):
                images.append(os.path.join(image_dir, img_file))

    # 提取表格数据，排除其他待预测标签
    tabular_data = {}

    # 构建临时映射，处理不同医院的列名差异
    temp_data = {}
    for key, value in sample.items():
        if key not in PREDICTION_LABELS and key not in [
            "image_dir",
            "ID",
            "姓名",
            "检查时间",
        ]:
            # 应用列名映射，去除前后空格
            clean_key = key.strip()
            mapped_key = SFY2GDPH_COLUMN_MAPPING.get(
                key, SFY2GDPH_COLUMN_MAPPING.get(clean_key, clean_key)
            )
            # 确保映射后的键在标准特征中
            if mapped_key in STANDARD_FEATURES:
                temp_data[mapped_key] = value

    # 按照标准特征列名构建表格数据，确保所有样本的特征列一致
    for feature in STANDARD_FEATURES:
        tabular_data[feature] = temp_data.get(feature, "")

    # 提取最终标签，处理不同医院的标签列名
    label = ""

    # 首先尝试从当前样本中提取标签
    for key, value in sample.items():
        if key in LABEL_MAPPING:
            label_value = sample.get(key, "")
            # 检查标签值是否为有效的数字或字符串，包括0值
            str_value = str(label_value).strip()
            if str_value not in ["nan", "NaN", ""]:
                label = str_value
                break

    # 确保标签不为空或nan
    if not label or label in ["nan", "NaN", ""]:
        label = ""

    return {
        "images": images,
        "tabular_data": tabular_data,
        "label": label,
        "ID": sample.get("ID", ""),
        "检查时间": sample.get("检查时间", ""),
    }


def split_dataset(dataset, val_ratio=0.2):
    """将数据集分割为训练集和验证集"""
    random.shuffle(dataset)
    split_idx = int(len(dataset) * (1 - val_ratio))
    return dataset[:split_idx], dataset[split_idx:]


def main():
    # 定义路径，这是 precess_stage_1.py 处理后的数据集路径
    gdph_path = Path("processed_dataset_stage_2/GDPH/dataset.json")
    zjh_path = Path("processed_dataset_stage_2/ZJH/dataset.json")
    output_dir = Path("processed_dataset_stage_2/splits")
    output_dir.mkdir(parents=True, exist_ok=True)

    # 加载数据集
    print("加载 GDPH 数据集...")
    gdph_dataset = load_dataset(gdph_path)

    print("加载 ZJH 数据集...")
    zjh_dataset = load_dataset(zjh_path)

    # 处理样本
    print("处理 GDPH 样本...")
    processed_gdph = []
    for sample in gdph_dataset:
        processed_sample = process_sample(sample, gdph_dataset, ZJH2GDPH_COLUMN_MAPPING)
        if processed_sample["images"]:
            processed_gdph.append(processed_sample)

    print("处理 ZJH 样本...")
    processed_zjh = []
    for sample in zjh_dataset:
        processed_sample = process_sample(sample, zjh_dataset, ZJH2GDPH_COLUMN_MAPPING)
        if processed_sample["images"]:
            processed_zjh.append(processed_sample)

    # 分割训练集和验证集
    print("分割训练集和验证集...")
    train_set, val_set = split_dataset(processed_gdph)

    # 测试集使用 ZJH 数据
    test_set = processed_zjh

    # 保存数据集
    print("保存数据集...")

    with open(output_dir / "train.json", "w", encoding="utf-8") as f:
        json.dump(train_set, f, ensure_ascii=False, indent=2)

    with open(output_dir / "val.json", "w", encoding="utf-8") as f:
        json.dump(val_set, f, ensure_ascii=False, indent=2)

    with open(output_dir / "test.json", "w", encoding="utf-8") as f:
        json.dump(test_set, f, ensure_ascii=False, indent=2)

    print(f"训练集大小: {len(train_set)}")
    print(f"验证集大小: {len(val_set)}")
    print(f"测试集大小: {len(test_set)}")
    print("数据集构建完成！")


def main_external_sfy():
    # 定义路径，这是 precess_stage_1.py 处理后的数据集路径
    sfy_path = Path("processed_dataset_external_sfy/dataset.json")
    output_dir = Path("processed_dataset_external_sfy")
    output_dir.mkdir(parents=True, exist_ok=True)

    # 加载数据集
    print("加载 SFY 数据集...")
    sfy_dataset = load_dataset(sfy_path)

    # 处理样本
    print("处理 SFY 样本...")
    processed_sfy = []
    for sample in sfy_dataset:
        processed_sample = process_sample_external_sfy(sample, sfy_dataset)
        if processed_sample["images"]:
            processed_sfy.append(processed_sample)

    # 保存数据集
    print("保存数据集...")

    with open(output_dir / "test.json", "w", encoding="utf-8") as f:
        json.dump(processed_sfy, f, ensure_ascii=False, indent=2)

    print(f"测试集大小: {len(processed_sfy)}")
    print("数据集构建完成！")


if __name__ == "__main__":
    main_external_sfy()
