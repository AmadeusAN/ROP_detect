import os
import argparse

# 设置多GPU支持，使用GPU1和2
os.environ["CUDA_VISIBLE_DEVICES"] = "1,2"

import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import roc_auc_score, accuracy_score, precision_recall_curve
import numpy as np
from pathlib import Path
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter

from data_loader import get_data_loader
from model import ROPModel


class Trainer:
    def __init__(self, config):
        """初始化训练器"""
        self.config = config

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 加载数据
        self.train_loader = get_data_loader(
            config["train_data"], batch_size=config["batch_size"], shuffle=True
        )
        self.val_loader = get_data_loader(
            config["val_data"], batch_size=config["batch_size"], shuffle=False
        )
        self.test_loader = get_data_loader(
            config["test_data"], batch_size=config["batch_size"], shuffle=False
        )

        # 初始化模型
        # 表格特征维度为34
        self.model = ROPModel(tabular_feature_dim=34)

        # 多GPU数据并行
        if torch.cuda.device_count() > 1:
            print(f"使用 {torch.cuda.device_count()} 个GPU进行训练")
            self.model = nn.DataParallel(self.model, device_ids=[0, 1])

        self.model.to(self.device)

        # 定义损失函数和优化器
        self.criterion = nn.BCELoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=config["lr"])

        # 保存最佳模型的路径
        self.best_model_path = Path(config["save_dir"]) / "best_model.pth"
        # 确保保存目录存在
        self.best_model_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"模型保存路径: {self.best_model_path}")

        # 最佳验证指标
        self.best_val_auc = float("nan")

        # 初始化tensorboard writer
        self.writer = SummaryWriter(log_dir=os.path.join(config["save_dir"], "logs"))

    def train_epoch(self, epoch):
        """训练一个 epoch"""
        self.model.train()
        running_loss = 0.0

        # 添加进度条
        with tqdm(total=len(self.train_loader), desc="Training", unit="batch") as pbar:
            for i, (images, tabular_features, labels) in enumerate(self.train_loader):
                if images is None:
                    pbar.update(1)
                    continue

                # 移动到设备
                images = images.to(self.device)
                tabular_features = tabular_features.to(self.device)
                labels = labels.to(self.device)

                # 清零梯度
                self.optimizer.zero_grad()

                # 前向传播
                outputs = self.model(images, tabular_features)

                # 计算损失，确保输入和目标的尺寸匹配
                loss = self.criterion(outputs, labels.float())

                # 反向传播
                loss.backward()

                # 更新参数
                self.optimizer.step()

                running_loss += loss.item()

                # 更新进度条
                pbar.update(1)
                pbar.set_postfix({"loss": "{:.4f}".format(loss.item())})

                # 记录tensorboard日志
                step = epoch * len(self.train_loader) + i
                self.writer.add_scalar("Train/Loss", loss.item(), step)

        return running_loss / len(self.train_loader)

    def evaluate(self, data_loader, desc="Evaluating"):
        """评估模型"""
        self.model.eval()
        running_loss = 0.0
        all_labels = []
        all_preds = []

        with torch.no_grad():
            # 添加进度条
            with tqdm(total=len(data_loader), desc=desc, unit="batch") as pbar:
                for images, tabular_features, labels in data_loader:
                    if images is None:
                        pbar.update(1)
                        continue

                    # 移动到设备
                    images = images.to(self.device)
                    tabular_features = tabular_features.to(self.device)
                    labels = labels.to(self.device)

                    # 前向传播
                    outputs = self.model(images, tabular_features)

                    # 计算损失
                    loss = self.criterion(outputs, labels.float())
                    running_loss += loss.item()

                    # 收集标签和预测
                    all_labels.extend(labels.cpu().numpy())
                    # 处理标量情况
                    output = outputs.squeeze().cpu().numpy()
                    if output.ndim == 0:
                        all_preds.append(output)
                    else:
                        all_preds.extend(output)

                    # 更新进度条
                    pbar.update(1)
                    pbar.set_postfix({"loss": "{:.4f}".format(loss.item())})

        # 计算AUC
        if len(set(all_labels)) >= 2:
            auc = roc_auc_score(all_labels, all_preds)
        else:
            auc = float("nan")
            print("警告：标签中只包含一个类别，无法计算AUC")

        return running_loss / len(data_loader), auc, all_labels, all_preds

    def train(self):
        """训练模型"""
        for epoch in range(self.config["epochs"]):
            # 训练
            train_loss = self.train_epoch(epoch)

            # 验证
            val_loss, val_auc, _, _ = self.evaluate(self.val_loader, desc="Validating")

            print(f"Epoch {epoch+1}/{self.config['epochs']}")
            print(f"Train Loss: {train_loss:.4f}")
            print(f"Val Loss: {val_loss:.4f}, Val AUC: {val_auc:.4f}")
            print("-" * 50)

            # 记录tensorboard日志
            self.writer.add_scalar("Train/Epoch Loss", train_loss, epoch)
            self.writer.add_scalar("Val/Loss", val_loss, epoch)
            self.writer.add_scalar("Val/AUC", val_auc, epoch)

            # 保存最佳模型
            # 即使val_auc为nan，也保存模型，以便测试
            if val_auc > self.best_val_auc or np.isnan(self.best_val_auc):
                self.best_val_auc = val_auc
                # 保存模型时处理DataParallel包装的情况
                if isinstance(self.model, nn.DataParallel):
                    torch.save(self.model.module.state_dict(), self.best_model_path)
                else:
                    torch.save(self.model.state_dict(), self.best_model_path)
                print(f"保存最佳模型，Val AUC: {val_auc:.4f}")

    def test(self):
        """测试模型"""
        # 加载最佳模型
        # 加载模型时处理DataParallel包装的情况
        if isinstance(self.model, nn.DataParallel):
            self.model.module.load_state_dict(torch.load(self.best_model_path))
        else:
            self.model.load_state_dict(torch.load(self.best_model_path))

        # 测试
        test_loss, test_auc, all_labels, all_preds = self.evaluate(
            self.test_loader, desc="Testing"
        )

        # 计算最佳阈值
        precision, recall, thresholds = precision_recall_curve(all_labels, all_preds)
        f1_scores = 2 * (precision * recall) / (precision + recall)
        best_threshold = thresholds[np.argmax(f1_scores)]

        # 计算最佳阈值下的准确率
        best_preds = [1 if p >= best_threshold else 0 for p in all_preds]
        best_acc = accuracy_score(all_labels, best_preds)

        print(f"Test Loss: {test_loss:.4f}")
        print(f"Test AUC: {test_auc:.4f}")
        print(f"Best Threshold: {best_threshold:.4f}")
        print(f"Best Accuracy: {best_acc:.4f}")

        # 记录tensorboard日志
        self.writer.add_scalar("Test/Loss", test_loss, 0)
        self.writer.add_scalar("Test/AUC", test_auc, 0)
        self.writer.add_scalar("Test/Accuracy", best_acc, 0)
        self.writer.add_scalar("Test/Best Threshold", best_threshold, 0)

        # 关闭tensorboard writer
        self.writer.close()

        return test_auc, best_acc


if __name__ == "__main__":
    # 解析命令行参数
    parser = argparse.ArgumentParser(description="训练ROP检测模型")
    parser.add_argument(
        "--save_dir", type=str, default="models", help="模型和日志保存目录"
    )
    parser.add_argument(
        "--debug",
        type=lambda x: x.lower() == "true",
        default=True,
        help="启用DEBUG模式 (true/false)",
    )
    args = parser.parse_args()

    # DEBUG标志
    DEBUG = args.debug

    # 配置
    config = {
        "train_data": "processed_dataset_2/combined/train_data.json",
        "val_data": "processed_dataset_2/combined/val_data.json",
        "test_data": "processed_dataset_2/combined/test_data.json",
        "batch_size": 2,  # 至少等于GPU数量
        "lr": 1e-4,
        "epochs": 1 if DEBUG else 10,
        "save_dir": args.save_dir,
    }

    # 初始化训练器
    trainer = Trainer(config)

    # DEBUG模式下，只使用前10个数据样本
    if DEBUG:
        print("DEBUG模式：只使用前10个数据样本，训练1个epoch")
        # 保存原始数据加载器
        original_train_loader = trainer.train_loader
        original_val_loader = trainer.val_loader
        original_test_loader = trainer.test_loader

        # 创建只包含前10个样本的数据加载器
        from data_loader import ROPDataset
        from torch.utils.data import DataLoader

        # 加载完整数据集
        train_dataset = ROPDataset(config["train_data"])
        val_dataset = ROPDataset(config["val_data"])
        test_dataset = ROPDataset(config["test_data"])

        # 确保每个子集至少包含一个正样本和一个负样本
        def create_balanced_subset(dataset, max_size=10):
            # 收集正样本和负样本
            positive_indices = []
            negative_indices = []
            for i in range(len(dataset)):
                item = dataset.data[i]
                if item["label"] == 1:
                    positive_indices.append(i)
                else:
                    negative_indices.append(i)

            # 确保至少有一个正样本和一个负样本
            subset_indices = []
            if positive_indices:
                subset_indices.append(positive_indices[0])
            if negative_indices:
                subset_indices.append(negative_indices[0])

            # 添加剩余的样本
            remaining_indices = [
                i for i in range(len(dataset)) if i not in subset_indices
            ]
            subset_indices.extend(remaining_indices[: max_size - len(subset_indices)])

            return subset_indices

        # 创建平衡的子集
        train_indices = create_balanced_subset(train_dataset)
        val_indices = create_balanced_subset(val_dataset)
        test_indices = create_balanced_subset(test_dataset)

        # 创建子集
        import torch.utils.data as data

        train_subset = data.Subset(train_dataset, train_indices)
        val_subset = data.Subset(val_dataset, val_indices)
        test_subset = data.Subset(test_dataset, test_indices)

        # 打印子集的标签分布
        def print_subset_distribution(name, subset, dataset):
            positive = 0
            negative = 0
            for idx in subset.indices:
                item = dataset.data[idx]
                if item["label"] == 1:
                    positive += 1
                else:
                    negative += 1
            print(
                f"{name}子集大小: {len(subset)}, 正样本: {positive}, 负样本: {negative}"
            )

        print_subset_distribution("训练", train_subset, train_dataset)
        print_subset_distribution("验证", val_subset, val_dataset)
        print_subset_distribution("测试", test_subset, test_dataset)

        # 创建新的数据加载器
        trainer.train_loader = DataLoader(
            train_subset,
            batch_size=config["batch_size"],
            shuffle=True,
            collate_fn=original_train_loader.collate_fn,
        )
        trainer.val_loader = DataLoader(
            val_subset,
            batch_size=config["batch_size"],
            shuffle=False,
            collate_fn=original_val_loader.collate_fn,
        )
        trainer.test_loader = DataLoader(
            test_subset,
            batch_size=config["batch_size"],
            shuffle=False,
            collate_fn=original_test_loader.collate_fn,
        )

    # 训练模型
    trainer.train()

    # 测试模型
    trainer.test()

    # 检查模型是否完整保存
    if DEBUG:
        import os

        model_path = os.path.join(config["save_dir"], "best_model.pth")
        if os.path.exists(model_path):
            print(f"模型已成功保存到: {model_path}")
            # 检查模型文件大小
            file_size = os.path.getsize(model_path)
            print(f"模型文件大小: {file_size / 1024 / 1024:.2f} MB")
            # 检查日志目录
            log_dir = os.path.join(config["save_dir"], "logs")
            if os.path.exists(log_dir):
                print(f"日志已保存到: {log_dir}")
        else:
            print("模型保存失败！")
