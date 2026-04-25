import json
import os
import random
from pathlib import Path


class DataProcessor:
    def __init__(self, gdph_json, zjh_json):
        self.gdph_json = gdph_json
        self.zjh_json = zjh_json
        self.gdph_data = []
        self.zjh_data = []
        self.train_data = []
        self.val_data = []
        self.test_data = []

    def load_data(self):
        """加载两个JSON文件的数据"""
        with open(self.gdph_json, "r", encoding="utf-8") as f:
            gdph_data = json.load(f)

        with open(self.zjh_json, "r", encoding="utf-8") as f:
            zjh_data = json.load(f)
        return gdph_data, zjh_data

    def map_labels(self, item):
        """映射标签，确保一致性"""
        # # 提取ROP标签
        # rop_label = None

        # 此处需要提取的标签是：
        need_cure = None

        if "是否治疗" in item or "有无治疗" in item:
            target = item.get("有无治疗", item.get("是否治疗", 0))
            if target == "nan":
                return False, None, None
            else:
                need_cure = int(float(target))

        # # 检查不同可能的键名
        # if "ROP" in item:
        #     rop_label = int(float(item["ROP"]))
        # elif "有无ROP" in item:
        #     rop_label = int(float(item["有无ROP"]))

        # 提取其他标签信息
        other_labels = {
            "分区": item.get("分区", 0),
            "分期": item.get("分期", 0),
            "Plus": item.get("Plus（0=无、1=有、2=AP-ROP）", 0),
            "ROP": item.get("ROP", item.get("有无ROP", 0)),
            # "是否治疗": item.get("是否治疗", item.get("有无治疗", 0)),
            "是否复发": item.get("是否复发", 0),
        }

        return True, need_cure, other_labels

    def safe_float_conversion(self, value):
        """安全地将值转换为浮点数"""
        if value is None:
            return 0.0
        try:
            # 清理字符串，移除非数字字符
            cleaned_value = "".join(
                c for c in str(value) if c.isdigit() or c == "." or c == "-"
            )
            return float(cleaned_value)
        except (ValueError, TypeError):
            return 0.0

    def extract_tabular_features(self, item):
        """提取表格特征"""
        features = {}

        # 基本特征
        features["性别"] = self.safe_float_conversion(
            item.get(" 性别（0=男，1=女）", 0)
        )
        features["出生体重"] = self.safe_float_conversion(item.get("出生体重（g）", 0))
        features["出生胎龄"] = self.safe_float_conversion(item.get("出生胎龄（周）", 0))

        # 阿氏评分
        features["阿氏评分1min"] = self.safe_float_conversion(
            item.get("阿氏评分 1min", 0)
        )
        features["阿氏评分5min"] = self.safe_float_conversion(
            item.get("阿氏评分 5min", 0)
        )

        # 并发症
        features["小于胎龄"] = self.safe_float_conversion(item.get("小于胎龄", 0))
        features["宫内窘迫"] = self.safe_float_conversion(item.get("宫内窘迫", 0))
        features["出生窒息"] = self.safe_float_conversion(item.get("出生窒息", 0))
        features["新生儿呼吸窘迫综合症"] = self.safe_float_conversion(
            item.get("新生儿呼吸窘迫综合症", 0)
        )
        features["支气管肺发育不良"] = self.safe_float_conversion(
            item.get("支气管肺发育不良 ", 0)
        )
        features["非创伤性新生儿脑室内出血"] = self.safe_float_conversion(
            item.get("非创伤性新生儿脑室内出血", 0)
        )
        features["败血症"] = self.safe_float_conversion(item.get("败血症", 0))
        features["缺血缺氧性脑病"] = self.safe_float_conversion(
            item.get("缺血缺氧性脑病", 0)
        )
        features["新生儿肺炎"] = self.safe_float_conversion(item.get("新生儿肺炎", 0))
        features["坏死性小肠结肠炎"] = self.safe_float_conversion(
            item.get("坏死性小肠结肠炎", 0)
        )
        features["动脉导管未闭"] = self.safe_float_conversion(
            item.get("动脉导管未闭 ", 0)
        )
        features["病理性黄疸"] = self.safe_float_conversion(item.get("病理性黄疸", 0))

        # 母亲因素
        features["母亲年龄"] = self.safe_float_conversion(item.get("母亲年龄", 0))
        features["剖宫产术新生儿"] = self.safe_float_conversion(
            item.get("剖宫产术新生儿 ", 0)
        )
        features["多胎妊娠"] = self.safe_float_conversion(item.get("多胎妊娠 ", 0))
        features["试管婴儿IVF-ET"] = self.safe_float_conversion(
            item.get("试管婴儿IVF-ET", 0)
        )
        features["妊娠期高血压"] = self.safe_float_conversion(
            item.get("妊娠期高血压", 0)
        )
        features["妊娠期糖尿病"] = self.safe_float_conversion(
            item.get("妊娠期糖尿病", 0)
        )
        features["宫内感染"] = self.safe_float_conversion(item.get("宫内感染 ", 0))
        features["糖皮质激素治疗"] = self.safe_float_conversion(
            item.get("糖皮质激素治疗 ", 0)
        )

        # 实验室指标
        features["白细胞计数"] = self.safe_float_conversion(
            item.get("白细胞计数G/L", 0)
        )
        features["红细胞计数"] = self.safe_float_conversion(
            item.get("红细胞计数T/L", 0)
        )
        features["血红蛋白量"] = self.safe_float_conversion(
            item.get("血红蛋白量G/L", 0)
        )
        features["血细胞压积"] = self.safe_float_conversion(
            item.get("血细胞压积HCT", 0)
        )
        features["血小板计数"] = self.safe_float_conversion(
            item.get("血小板计数G/L", 0)
        )
        features["中性粒细胞计数"] = self.safe_float_conversion(
            item.get("中性粒细胞计数G/L", 0)
        )
        features["淋巴细胞计数"] = self.safe_float_conversion(
            item.get("淋巴细胞计数G/L", 0)
        )
        features["单核细胞计数"] = self.safe_float_conversion(
            item.get("单核细胞计数G/L", 0)
        )
        features["总胆红素"] = self.safe_float_conversion(item.get("总胆红素umol/L", 0))

        return features

    def process_datasets(self):
        """处理两个数据集，分别保存"""
        raw_gdph_data, raw_zjh_data = self.load_data()

        # 处理GDPH数据
        for item in raw_gdph_data:
            if item["image_dir"]:
                success, need_cure, other_labels = self.map_labels(item)
                if success:
                    features = self.extract_tabular_features(item)
                    self.gdph_data.append(
                        {
                            "image_dir": item["image_dir"],
                            "label": need_cure,
                            "other_labels": other_labels,
                            "tabular_features": features,
                        }
                    )

        # 处理ZJH数据
        for item in raw_zjh_data:
            if item["image_dir"]:
                success, need_cure, other_labels = self.map_labels(item)
                if success:
                    features = self.extract_tabular_features(item)
                    self.zjh_data.append(
                        {
                            "image_dir": item["image_dir"],
                            "label": need_cure,
                            "other_labels": other_labels,
                            "tabular_features": features,
                        }
                    )

        print(f"GDPH数据集大小: {len(self.gdph_data)}")
        print(
            f"GDPH阳性样本数量: {sum(1 for item in self.gdph_data if item['label'] == 1)}"
        )
        print(
            f"GDPH阴性样本数量: {sum(1 for item in self.gdph_data if item['label'] == 0)}"
        )
        print(f"ZJH数据集大小: {len(self.zjh_data)}")
        print(
            f"ZJH阳性样本数量: {sum(1 for item in self.zjh_data if item['label'] == 1)}"
        )
        print(
            f"ZJH阴性样本数量: {sum(1 for item in self.zjh_data if item['label'] == 0)}"
        )

    def balance_dataset(self, data, max_ratio=1.5):
        """平衡数据集，将阴性样本数量减少到与阳性样本数量的比率不超过max_ratio"""
        # 按标签分组
        positive_samples = [item for item in data if item["label"] == 1]
        negative_samples = [item for item in data if item["label"] == 0]

        # 计算当前比率
        current_ratio = (
            len(negative_samples) / len(positive_samples)
            if len(positive_samples) > 0
            else 0
        )
        print(f"当前阴性样本与阳性样本的比率: {current_ratio:.2f}")

        # 如果比率超过max_ratio，进行降采样
        if current_ratio > max_ratio:
            # 计算需要保留的阴性样本数量
            max_negative_samples = int(len(positive_samples) * max_ratio)
            # 随机选择阴性样本
            random.shuffle(negative_samples)
            negative_samples = negative_samples[:max_negative_samples]
            # 更新数据集
            balanced_data = positive_samples + negative_samples
            # 打乱数据集
            random.shuffle(balanced_data)

            print(f"降采样后数据集大小: {len(balanced_data)}")
            print(f"阳性样本数量: {len(positive_samples)}")
            print(f"阴性样本数量: {len(negative_samples)}")
            print(
                f"降采样后阴性样本与阳性样本的比率: {len(negative_samples) / len(positive_samples):.2f}"
            )
            return balanced_data
        return data

    def split_data(self, train_size=0.8, val_size=0.2):
        """拆分数据集为训练集、验证集和测试集
        GDPH作为训练和验证集，ZJH作为测试集
        """
        # 平衡GDPH数据集
        balanced_gdph = self.balance_dataset(self.gdph_data, max_ratio=1.5)

        # 打乱GDPH数据
        random.seed(42)
        random.shuffle(balanced_gdph)

        # 计算GDPH训练和验证集的大小
        total_gdph = len(balanced_gdph)
        train_count = int(total_gdph * train_size)
        val_count = total_gdph - train_count

        # 分配GDPH数据到训练和验证集
        self.train_data = balanced_gdph[:train_count]
        self.val_data = balanced_gdph[train_count:]

        # 使用ZJH数据作为测试集
        # 平衡ZJH数据集
        balanced_zjh = self.balance_dataset(self.zjh_data, max_ratio=1.5)
        self.test_data = balanced_zjh

        # 打印各集合的标签分布
        def count_labels(data):
            positive = sum(1 for item in data if item["label"] == 1)
            negative = sum(1 for item in data if item["label"] == 0)
            return positive, negative

        train_pos, train_neg = count_labels(self.train_data)
        val_pos, val_neg = count_labels(self.val_data)
        test_pos, test_neg = count_labels(self.test_data)

        print(
            f"训练集大小: {len(self.train_data)}, 正样本: {train_pos}, 负样本: {train_neg}"
        )
        print(f"验证集大小: {len(self.val_data)}, 正样本: {val_pos}, 负样本: {val_neg}")
        print(
            f"测试集大小: {len(self.test_data)}, 正样本: {test_pos}, 负样本: {test_neg}"
        )

    def save_split_data(self, output_dir):
        """保存拆分后的数据集"""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        with open(output_dir / "train_data.json", "w", encoding="utf-8") as f:
            json.dump(self.train_data, f, ensure_ascii=False, indent=2)

        with open(output_dir / "val_data.json", "w", encoding="utf-8") as f:
            json.dump(self.val_data, f, ensure_ascii=False, indent=2)

        with open(output_dir / "test_data.json", "w", encoding="utf-8") as f:
            json.dump(self.test_data, f, ensure_ascii=False, indent=2)

        print(f"拆分后的数据已保存到 {output_dir}")


if __name__ == "__main__":
    # 初始化数据处理器
    processor = DataProcessor(
        "processed_dataset/GDPH/dataset.json", "processed_dataset/ZJH/dataset.json"
    )

    # 处理数据集
    processor.process_datasets()

    # 拆分数据集
    processor.split_data()

    # 保存拆分后的数据
    processor.save_split_data("processed_dataset_version_2/combined")
