import os
import argparse
import yaml
from rich import print

# 先不设置GPU，稍后根据命令行参数设置
# os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.metrics import roc_auc_score, accuracy_score, precision_recall_curve
import numpy as np
from pathlib import Path
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
from logging import getLogger

from data_loader import get_data_loader
from model import (
    ROPModel,
    ROPModelV2,
    ROPModelV3,
    ROPModelV3_5,
    ROPModelV4,
    ROPModelV4_5,
)

log = getLogger(__name__)


class Trainer:
    def __init__(
        self,
        config,
        config_path,
        model_version="v1",
        image_encoder="resnet34",
        use_denoise=False,
    ):
        """初始化训练器"""
        self.config = config
        self.model_version = model_version
        self.image_encoder = image_encoder
        self.use_denoise = use_denoise

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 加载数据
        self.train_loader = get_data_loader(
            config["train_data"],
            config_path,
            batch_size=config["batch_size"],
            shuffle=True,
            use_denoise=use_denoise,
        )
        self.val_loader = get_data_loader(
            config["val_data"],
            config_path,
            batch_size=config["batch_size"],
            shuffle=False,
            use_denoise=use_denoise,
        )
        # self.test_loader = get_data_loader(
        #     config["test_data"],
        #     config_path,
        #     batch_size=config["batch_size"],
        #     shuffle=False,
        #     use_denoise=use_denoise,
        # )
        # 初始化模型
        # 表格特征维度为34
        if model_version == "v1":
            log.info("使用原始模型 ROPModel")
            self.model = ROPModel(tabular_feature_dim=34)
        elif model_version == "v2":
            log.info(f"使用升级模型 ROPModelV2，图像编码器: {image_encoder}")
            # 传递 DEBUG 参数
            debug = config.get("debug", False)
            # 当 batch size 为 1 时，不使用 batch normalization
            use_batch_norm = config.get("batch_size", 1) > 1
            self.model = ROPModelV2(
                tabular_feature_dim=34,
                image_encoder_name=image_encoder,
                debug=debug,
                use_batch_norm=use_batch_norm,
            )
        elif model_version == "v3":
            log.info(f"使用v3模型 ROPModelV3，图像编码器: {image_encoder}")
            # 传递 DEBUG 参数
            debug = config.get("debug", False)
            # 当 batch size 为 1 时，不使用 batch normalization
            use_batch_norm = config.get("batch_size", 1) > 1
            self.model = ROPModelV3(
                tabular_feature_dim=34,
                image_encoder_name=image_encoder,
                debug=debug,
                use_batch_norm=use_batch_norm,
                top_k=10,  # 默认top_k=10
            )
        elif model_version == "v3.5":
            log.info(f"使用v3.5模型 ROPModelV3_5，图像编码器: {image_encoder}")
            # 传递 DEBUG 参数
            debug = config.get("debug", False)
            # 当 batch size 为 1 时，不使用 batch normalization
            use_batch_norm = config.get("batch_size", 1) > 1
            self.model = ROPModelV3_5(
                tabular_feature_dim=34,
                image_encoder_name=image_encoder,
                debug=debug,
                use_batch_norm=use_batch_norm,
                top_k=10,  # 默认top_k=10
            )
        elif model_version == "v4":
            log.info(f"使用v4模型 ROPModelV4，图像编码器: {image_encoder}")
            # 传递 DEBUG 参数
            debug = config.get("debug", False)
            # 当 batch size 为 1 时，不使用 batch normalization
            use_batch_norm = config.get("batch_size", 1) > 1
            self.model = ROPModelV4(
                tabular_feature_dim=34,
                image_encoder_name=image_encoder,
                debug=debug,
                use_batch_norm=use_batch_norm,
                num_queries=10,  # 默认num_queries=10
            )
        elif model_version == "v4.5":
            log.info(f"使用v4.5模型 ROPModelV4_5，图像编码器: {image_encoder}")
            # 传递 DEBUG 参数
            debug = config.get("debug", False)
            # 当 batch size 为 1 时，不使用 batch normalization
            use_batch_norm = config.get("batch_size", 1) > 1
            self.model = ROPModelV4_5(
                tabular_feature_dim=34,
                image_encoder_name=image_encoder,
                debug=debug,
                use_batch_norm=use_batch_norm,
                num_queries=10,  # 默认num_queries=10
            )

        # 多GPU训练
        log.info(f"使用 {torch.cuda.device_count()} 个GPU进行训练")
        if torch.cuda.device_count() > 1:
            log.info("使用 DataParallel 进行多GPU训练")
            self.model = nn.DataParallel(self.model)
        self.model.to(self.device)

        # 定义损失函数和优化器
        self.criterion = nn.BCELoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=config["lr"])
        # 添加余弦退火学习率调度器
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=config["epochs"])

        # 保存最佳模型的路径
        self.best_model_path = Path(config["save_dir"]) / "best_model.pth"
        # 确保保存目录存在
        self.best_model_path.parent.mkdir(parents=True, exist_ok=True)
        log.info(f"模型保存路径: {self.best_model_path}")

        # 最佳验证指标
        self.best_val_auc = float("nan")

        # 初始化tensorboard writer
        self.writer = SummaryWriter(log_dir=os.path.join(config["save_dir"], "logs"))

    def train_epoch(self, epoch):
        """训练一个 epoch"""
        self.model.train()
        running_loss = 0.0

        # 添加进度条
        with tqdm(
            total=len(self.train_loader), desc=f"Training, Epoch {epoch}", unit="batch"
        ) as pbar:
            for i, (images, tabular_features, labels, image_counts) in enumerate(
                self.train_loader
            ):
                if images is None:
                    pbar.update(1)
                    continue

                # 移动到设备
                images = images.to(self.device)
                tabular_features = tabular_features.to(self.device)
                labels = labels.to(self.device)
                image_counts = image_counts.to(self.device)

                # 清零梯度
                self.optimizer.zero_grad()

                # 前向传播
                if self.model_version in ["v3", "v3.5"]:
                    outputs = self.model(images, tabular_features, image_counts)
                else:
                    outputs = self.model(images, tabular_features)

                # 打印调试信息
                log.info(
                    f"Outputs shape: {outputs.shape}, Labels shape: {labels.shape}"
                )

                # 计算损失，确保输入和目标的尺寸匹配
                if outputs.ndim != labels.ndim:
                    if outputs.ndim > labels.ndim:
                        # 只挤压到与标签相同的维度
                        while outputs.ndim > labels.ndim:
                            outputs = outputs.squeeze(-1)
                    else:
                        while outputs.ndim < labels.ndim:
                            outputs = outputs.unsqueeze(0)
                # 再次打印调试信息
                log.info(
                    f"After adjustment - Outputs shape: {outputs.shape}, Labels shape: {labels.shape}"
                )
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
                for images, tabular_features, labels, image_counts in data_loader:
                    if images is None:
                        pbar.update(1)
                        continue

                    # 移动到设备
                    images = images.to(self.device)
                    tabular_features = tabular_features.to(self.device)
                    labels = labels.to(self.device)
                    image_counts = image_counts.to(self.device)

                    # 前向传播
                    if self.model_version in ["v3", "v3.5"]:
                        outputs = self.model(images, tabular_features, image_counts)
                    else:
                        outputs = self.model(images, tabular_features)

                    # 打印调试信息
                    log.info(
                        f"Validation - Outputs shape: {outputs.shape}, Labels shape: {labels.shape}"
                    )

                    # 计算损失，确保输入和目标的尺寸匹配
                    if outputs.ndim != labels.ndim:
                        if outputs.ndim > labels.ndim:
                            # 只挤压到与标签相同的维度
                            while outputs.ndim > labels.ndim:
                                outputs = outputs.squeeze(-1)
                        else:
                            while outputs.ndim < labels.ndim:
                                outputs = outputs.unsqueeze(0)
                    # 再次打印调试信息
                    log.info(
                        f"Validation - After adjustment - Outputs shape: {outputs.shape}, Labels shape: {labels.shape}"
                    )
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
            log.warning("警告：标签中只包含一个类别，无法计算AUC")

        return running_loss / len(data_loader), auc, all_labels, all_preds

    def train(self):
        """训练模型"""
        for epoch in range(self.config["epochs"]):
            # 训练
            train_loss = self.train_epoch(epoch)

            # 验证
            val_loss, val_auc, _, _ = self.evaluate(self.val_loader, desc="Validating")

            # 更新学习率
            self.scheduler.step()

            log.info(f"Epoch {epoch + 1}/{self.config['epochs']}")
            log.info(f"Train Loss: {train_loss:.4f}")
            log.info(f"Val Loss: {val_loss:.4f}, Val AUC: {val_auc:.4f}")
            log.info(f"当前学习率: {self.optimizer.param_groups[0]['lr']:.6f}")
            log.info("-" * 50)

            # 记录tensorboard日志
            self.writer.add_scalar("Train/Epoch Loss", train_loss, epoch)
            self.writer.add_scalar("Val/Loss", val_loss, epoch)
            self.writer.add_scalar("Val/AUC", val_auc, epoch)
            self.writer.add_scalar(
                "Learning Rate", self.optimizer.param_groups[0]["lr"], epoch
            )

            # 保存最佳模型
            # 即使val_auc为nan，也保存模型，以便测试
            if val_auc > self.best_val_auc or np.isnan(self.best_val_auc):
                self.best_val_auc = val_auc
                # 保存模型，处理 DataParallel 包装的情况
                if isinstance(self.model, nn.DataParallel):
                    torch.save(self.model.module.state_dict(), self.best_model_path)
                else:
                    torch.save(self.model.state_dict(), self.best_model_path)
                log.info(f"保存最佳模型，Val AUC: {val_auc:.4f}")

    def test(self):
        """测试模型"""
        # 加载最佳模型，处理 DataParallel 包装的情况
        if isinstance(self.model, nn.DataParallel):
            self.model.module.load_state_dict(torch.load(self.best_model_path))
        else:
            self.model.load_state_dict(torch.load(self.best_model_path))

        # 测试
        test_loss, test_auc, all_labels, all_preds = self.evaluate(
            self.test_loader, desc="Testing"
        )

        # 计算最佳阈值
        best_threshold = 0.5
        best_acc = 0.0
        if len(set(all_labels)) >= 2:
            precision, recall, thresholds = precision_recall_curve(
                all_labels, all_preds
            )
            f1_scores = 2 * (precision * recall) / (precision + recall)
            best_threshold = thresholds[np.argmax(f1_scores)]

            # 计算最佳阈值下的准确率
            best_preds = [1 if p >= best_threshold else 0 for p in all_preds]
            best_acc = accuracy_score(all_labels, best_preds)
        else:
            # 标签中只包含一个类别
            log.warning("警告：标签中只包含一个类别，使用默认阈值0.5")
            best_preds = [1 if p >= 0.5 else 0 for p in all_preds]
            best_acc = accuracy_score(all_labels, best_preds)

        log.info(f"Test Loss: {test_loss:.4f}")
        log.info(f"Test AUC: {test_auc:.4f}")
        log.info(f"Best Threshold: {best_threshold:.4f}")
        log.info(f"Best Accuracy: {best_acc:.4f}")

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
    parser.add_argument("--save_dir", type=str, help="模型和日志保存目录")
    parser.add_argument(
        "--debug",
        type=lambda x: x.lower() == "true",
        default=True,
        help="启用DEBUG模式 (true/false)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="v1",
        choices=["v1", "v2", "v3", "v3.5", "v4", "v4.5"],
        help="选择模型版本: v1 (原始模型), v2 (升级模型), v3 (带图像重要性评估), v3.5 (带交叉注意力机制), v4 (使用查询向量的注意力机制), v4.5 (表格特征参与注意力计算)",
    )
    parser.add_argument(
        "--image_encoder",
        type=str,
        default="resnet34",
        choices=[
            "resnet18",
            "resnet34",
            "resnet50",
            "efficientnet_b0",
            "efficientnet_b1",
            "swin_t",
            "swin_s",
            "vit_b_16",
        ],
        help="选择图像编码器 (仅适用于v2模型)",
    )
    parser.add_argument(
        "--gpu",
        type=str,
        default="0",
        help="选择使用的GPU，例如: 0,1,2",
    )
    parser.add_argument(
        "--use_denoise",
        type=lambda x: x.lower() == "true",
        default=False,
        help="启用图像降噪预处理 (true/false)",
    )

    parser.add_argument(
        "--config", type=str, default="config.yaml", help="使用的配置文件路径"
    )
    args = parser.parse_args()

    # 设置GPU
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    print(f"使用GPU: {args.gpu}")

    print(f"使用配置文件: {args.config}")

    # 加载配置文件
    with open(args.config, "r", encoding="utf-8") as f:
        config_yaml = yaml.safe_load(f)

    # DEBUG标志
    DEBUG = args.debug

    # 配置
    # 根据 GPU 数量调整批量大小
    gpu_count = len(args.gpu.split(","))
    # 单 GPU 时 batch size 设为 1，多 GPU 时根据 GPU 数量调整
    if gpu_count == 1:
        batch_size = 1
    else:
        batch_size = config_yaml["train"]["batch_size"] * gpu_count
    print(f"根据 GPU 数量调整批量大小: {batch_size}")

    log.info(
        f"参与训练的数据集的路径为: {config_yaml['processed_data_path']['combined']}"
    )

    config = {
        "train_data": os.path.join(
            config_yaml["processed_data_path"]["combined"], "train_data.json"
        ),
        "val_data": os.path.join(
            config_yaml["processed_data_path"]["combined"], "val_data.json"
        ),
        "test_data": os.path.join(
            config_yaml["processed_data_path"]["combined"], "test_data.json"
        ),
        "batch_size": batch_size,
        "lr": config_yaml["train"]["lr"],
        "epochs": 1 if DEBUG else config_yaml["train"]["epochs"],
        "save_dir": (
            args.save_dir if args.save_dir else config_yaml["train"]["save_dir"]
        ),
        "debug": DEBUG,
    }

    # 初始化训练器
    trainer = Trainer(
        config,
        args.config,
        model_version=args.model,
        image_encoder=args.image_encoder,
        use_denoise=args.use_denoise,
    )

    # DEBUG模式下，只使用前5个数据样本
    if DEBUG:
        print("DEBUG模式：只使用前5个数据样本，训练1个epoch")
        # 保存原始数据加载器
        original_train_loader = trainer.train_loader
        original_val_loader = trainer.val_loader
        original_test_loader = trainer.test_loader

        # 创建只包含前5个样本的数据加载器
        from data_loader import ROPDataset
        from torch.utils.data import DataLoader

        # 加载完整数据集
        train_dataset = ROPDataset(config["train_data"], args.config)
        val_dataset = ROPDataset(config["val_data"], args.config)
        # test_dataset = ROPDataset(config["test_data"], args.config)

        # 确保每个子集至少包含一个正样本和一个负样本
        def create_balanced_subset(dataset, max_size=5):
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
        # test_indices = create_balanced_subset(test_dataset)

        # 创建子集
        import torch.utils.data as data

        train_subset = data.Subset(train_dataset, train_indices)
        val_subset = data.Subset(val_dataset, val_indices)
        # test_subset = data.Subset(test_dataset, test_indices)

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
        # print_subset_distribution("测试", test_subset, test_dataset)

        # 创建新的数据加载器
        trainer.train_loader = DataLoader(
            train_subset,
            batch_size=1,  # 减小批量大小
            shuffle=True,
            collate_fn=original_train_loader.collate_fn,
        )
        trainer.val_loader = DataLoader(
            val_subset,
            batch_size=1,  # 减小批量大小
            shuffle=False,
            collate_fn=original_val_loader.collate_fn,
        )
        # trainer.test_loader = DataLoader(
        #     test_subset,
        #     batch_size=1,  # 减小批量大小
        #     shuffle=False,
        #     collate_fn=original_test_loader.collate_fn,
        # )

    # 训练模型
    trainer.train()

    # 测试模型（暂时不测试，似乎有 bug）
    # trainer.test()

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
