import json
import os
import yaml
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from pathlib import Path


class ROPDataset(Dataset):
    def __init__(
        self,
        data_file,
        config: str,
        transform=None,
        use_denoise=False,
        only_table: bool = False,
    ):
        """初始化数据集"""
        with open(data_file, "r", encoding="utf-8") as f:
            self.data = json.load(f)

        # 加载配置文件
        with open(config, "r", encoding="utf-8") as f:
            self.config = yaml.safe_load(f)

        self.only_table = only_table
        # 选择预处理步骤
        if transform:
            self.transform = transform
        else:
            if use_denoise:
                # 新的预处理步骤，包含降噪处理
                self.transform = transforms.Compose(
                    [
                        transforms.Resize((224, 224)),
                        transforms.GaussianBlur(
                            kernel_size=3, sigma=(0.1, 2.0)
                        ),  # 降噪处理
                        transforms.ToTensor(),
                        transforms.Normalize(
                            mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                        ),
                    ]
                )
            else:
                # 原始的预处理步骤
                self.transform = transforms.Compose(
                    [
                        transforms.Resize((224, 224)),
                        transforms.ToTensor(),
                        transforms.Normalize(
                            mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                        ),
                    ]
                )

        # 定义需要归一化的实值特征索引
        # 根据JSON文件分析，实值特征包括：
        # 出生体重, 出生胎龄, 阿氏评分1min, 阿氏评分5min, 母亲年龄,
        # 白细胞计数, 红细胞计数, 血红蛋白量, 血细胞压积, 血小板计数,
        # 中性粒细胞计数, 淋巴细胞计数, 单核细胞计数, 总胆红素
        self.continuous_feature_indices = [
            1,
            2,
            3,
            4,
            17,
            25,
            26,
            27,
            28,
            29,
            30,
            31,
            32,
            33,
        ]

        # 计算实值特征的均值和标准差
        self.calculate_continuous_stats()

    def calculate_continuous_stats(self):
        """计算实值特征的均值和标准差"""
        all_continuous_features = []

        for item in self.data:
            features = list(item["tabular_features"].values())
            continuous_features = [features[i] for i in self.continuous_feature_indices]
            all_continuous_features.append(continuous_features)

        all_continuous_features = torch.tensor(
            all_continuous_features, dtype=torch.float32
        )
        self.mean = torch.mean(all_continuous_features, dim=0)
        self.std = torch.std(all_continuous_features, dim=0)
        # 避免除以零
        self.std[self.std == 0] = 1.0

    def __len__(self):
        """返回数据集大小"""
        return len(self.data)

    def __getitem__(self, idx):
        """获取单个样本"""
        item = self.data[idx]

        # 加载图像
        image_dir = item["image_dir"]
        # 构建完整的图像路径
        if image_dir.startswith("raw_dataset"):
            image_dir = os.path.join(
                self.config["raw_data_path"], image_dir.split("raw_dataset/")[-1]
            )
        images = []

        if not self.only_table:
            # 检查图像目录是否存在
            if os.path.exists(image_dir) and os.path.isdir(image_dir):
                # 遍历图像目录中的所有图像文件
                for file in os.listdir(image_dir):
                    if file.endswith((".jpg", ".jpeg", ".png", ".bmp")):
                        image_path = os.path.join(image_dir, file)
                        try:
                            # 尝试打开图像
                            image = Image.open(image_path)
                            # 确保图像可以被转换为RGB
                            image = image.convert("RGB")
                            if self.transform:
                                image = self.transform(image)
                            images.append(image)
                        except Exception as e:
                            print(f"加载图像 {image_path} 失败: {e}")
                            # 继续处理其他图像，跳过损坏的图像
                            continue
            else:
                print(f"图像目录不存在: {image_dir}")

            # 计算实际图像数目
            image_count = len(images)

            # 如果没有图像，返回空列表
            if not images:
                return (
                    torch.tensor([]),
                    torch.tensor([]),
                    torch.tensor(item["label"]),
                    torch.tensor(0),
                )

            # 转换图像列表为张量
            images = torch.stack(images)

        # 提取表格特征
        tabular_features = list(item["tabular_features"].values())
        tabular_features = torch.tensor(tabular_features, dtype=torch.float32)

        # 对实值特征进行归一化
        for i, idx in enumerate(self.continuous_feature_indices):
            tabular_features[idx] = (tabular_features[idx] - self.mean[i]) / self.std[i]

        # 提取标签
        label = torch.tensor(item["label"], dtype=torch.float32)

        if self.only_table:
            return [], tabular_features, label, torch.tensor(0)

        return images, tabular_features, label, torch.tensor(image_count)


def collate_fn(batch):
    """自定义 collation 函数，处理不同长度的图像列表"""
    images_list, tabular_features_list, labels_list, image_counts_list = zip(*batch)

    # 过滤掉没有图像的样本
    valid_samples = [
        (img, tab, lbl, count)
        for img, tab, lbl, count in zip(
            images_list, tabular_features_list, labels_list, image_counts_list
        )
        if img.numel() > 0
    ]

    if not valid_samples:
        return None, None, None, None

    images_list, tabular_features_list, labels_list, image_counts_list = zip(
        *valid_samples
    )

    # 计算最大图像数量
    max_images = max(img.shape[0] for img in images_list)

    # 填充图像列表
    padded_images = []
    for img in images_list:
        if img.shape[0] < max_images:
            # 填充零图像
            pad = torch.zeros(
                (max_images - img.shape[0], img.shape[1], img.shape[2], img.shape[3])
            )
            img = torch.cat([img, pad], dim=0)
        padded_images.append(img)

    padded_images = torch.stack(padded_images)
    tabular_features = torch.stack(tabular_features_list)
    labels = torch.stack(labels_list)
    image_counts = torch.stack(image_counts_list)

    return padded_images, tabular_features, labels, image_counts


def get_data_loader(
    data_file,
    config,
    batch_size=32,
    shuffle=True,
    use_denoise=False,
    only_table: bool = False,
):
    """获取数据加载器"""
    dataset = ROPDataset(
        data_file, config, use_denoise=use_denoise, only_table=only_table
    )
    if not only_table:
        data_loader = DataLoader(
            dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn
        )
    else:
        data_loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
    return data_loader


if __name__ == "__main__":
    # 测试数据加载器
    config = None
    train_loader = get_data_loader(
        "processed_dataset/combined/train_data.json", config, batch_size=4
    )

    for i, (images, tabular_features, labels, image_counts) in enumerate(train_loader):
        if images is not None:
            print(f"批次 {i + 1}")
            print(f"图像形状: {images.shape}")
            print(f"表格特征形状: {tabular_features.shape}")
            print(f"标签形状: {labels.shape}")
            print(f"图像计数: {image_counts}")
            print(f"标签: {labels}")
        if i >= 2:  # 只测试前3个批次
            break
