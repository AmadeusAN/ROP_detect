import os
import argparse
import random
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
    ROPModelV5,
    ROPModelV5_5,
)

log = getLogger(__name__)

V5_MODELS = {"v5", "v5.5"}


class Trainer:
    def __init__(
        self,
        config,
        config_path,
        model_version="v1",
        image_encoder="resnet34",
        use_denoise=False,
        retfound_ckpt=None,
        retfound_pretrained=True,
    ):
        """初始化训练器"""
        self.config = config
        self.model_version = model_version
        self.image_encoder = image_encoder
        self.use_denoise = use_denoise
        self.retfound_ckpt = retfound_ckpt
        self.retfound_pretrained = retfound_pretrained

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 加载数据：v5/v5.5 使用带 mask 的 padding collate
        if model_version in V5_MODELS:
            from data_loader_padding import get_data_loader as get_padding_loader

            loader_fn = get_padding_loader
        else:
            loader_fn = get_data_loader

        self.train_loader = loader_fn(
            config["train_data"],
            config_path,
            batch_size=config["batch_size"],
            shuffle=True,
            use_denoise=use_denoise,
            **(
                {"max_images": None}
                if model_version in V5_MODELS
                else {}
            ),
        )
        self.val_loader = loader_fn(
            config["val_data"],
            config_path,
            batch_size=config["batch_size"],
            shuffle=False,
            use_denoise=use_denoise,
            **(
                {"max_images": None}
                if model_version in V5_MODELS
                else {}
            ),
        )

        debug = config.get("debug", False)
        use_batch_norm = config.get("batch_size", 1) > 1
        self.mil_loss_weight = float(config.get("mil_loss_weight", 0.5))
        self.tau_start = float(config.get("tau_start", 2.0))
        self.tau_end = float(config.get("tau_end", 0.3))
        self.model = self._build_model(debug=debug, use_batch_norm=use_batch_norm)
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
        self.save_epoch = int(config.get("save_epoch", 0) or 0)
        log.info(f"模型保存路径: {self.best_model_path}")
        if self.save_epoch > 0:
            log.info(f"每隔 {self.save_epoch} 个 epoch 保存一次 checkpoint")

        # 最佳验证指标
        self.best_val_auc = float("nan")
        self.start_epoch = 0

        # 初始化tensorboard writer
        self.writer = SummaryWriter(log_dir=os.path.join(config["save_dir"], "logs"))

    def _model_state_dict(self):
        """获取模型权重，去除可能存在的 DataParallel 包装。"""
        return (
            self.model.module.state_dict()
            if isinstance(self.model, nn.DataParallel)
            else self.model.state_dict()
        )

    def _save_state_dict(self, path: Path):
        """保存模型权重，处理 DataParallel 包装。"""
        torch.save(self._model_state_dict(), path)

    def _save_checkpoint(self, path: Path, completed_epoch: int):
        """保存可用于断点续训的完整训练状态。"""
        checkpoint = {
            "format_version": 1,
            "epoch": completed_epoch,
            "model_state_dict": self._model_state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "best_val_auc": self.best_val_auc,
            "model_version": self.model_version,
            "image_encoder": self.image_encoder,
            "python_rng_state": random.getstate(),
            "numpy_rng_state": np.random.get_state(),
            "torch_rng_state": torch.get_rng_state(),
        }
        if torch.cuda.is_available():
            checkpoint["cuda_rng_state"] = torch.cuda.get_rng_state_all()
        torch.save(checkpoint, path)

    def resume(self, checkpoint_path: str):
        """从完整 checkpoint 恢复训练；兼容旧的纯权重文件。"""
        path = Path(checkpoint_path)
        if not path.is_file():
            raise FileNotFoundError(f"找不到 checkpoint: {path}")

        # 先加载到 CPU，避免完整 checkpoint 在 GPU 上额外占用大量显存。
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        core_model = (
            self.model.module if isinstance(self.model, nn.DataParallel) else self.model
        )

        if not (
            isinstance(checkpoint, dict) and "model_state_dict" in checkpoint
        ):
            core_model.load_state_dict(checkpoint)
            log.warning(
                "加载的是旧版纯权重文件，缺少 optimizer、scheduler 和 epoch 状态；"
                "将从 epoch 0 重新计数"
            )
            return

        saved_model_version = checkpoint.get("model_version")
        if saved_model_version and saved_model_version != self.model_version:
            raise ValueError(
                f"checkpoint 模型版本为 {saved_model_version}，"
                f"当前指定的是 {self.model_version}"
            )
        saved_image_encoder = checkpoint.get("image_encoder")
        if saved_image_encoder and saved_image_encoder != self.image_encoder:
            raise ValueError(
                f"checkpoint 图像编码器为 {saved_image_encoder}，"
                f"当前指定的是 {self.image_encoder}"
            )

        core_model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.start_epoch = int(checkpoint["epoch"])
        self.best_val_auc = checkpoint.get("best_val_auc", float("nan"))

        if "python_rng_state" in checkpoint:
            random.setstate(checkpoint["python_rng_state"])
        if "numpy_rng_state" in checkpoint:
            np.random.set_state(checkpoint["numpy_rng_state"])
        if "torch_rng_state" in checkpoint:
            torch.set_rng_state(checkpoint["torch_rng_state"])
        if torch.cuda.is_available() and "cuda_rng_state" in checkpoint:
            torch.cuda.set_rng_state_all(
                [state.cpu() for state in checkpoint["cuda_rng_state"]]
            )

        log.info(
            f"已从 {path} 恢复，将从 epoch {self.start_epoch + 1}/"
            f"{self.config['epochs']} 继续训练"
        )

    def _build_model(self, debug=False, use_batch_norm=True):
        """按版本构建模型。"""
        common = dict(
            tabular_feature_dim=34,
            image_encoder_name=self.image_encoder,
        )
        if self.model_version == "v5":
            log.info(f"使用 v5 模型 ROPModelV5（ST top-k + MIL），图像编码器: {self.image_encoder}")
            return ROPModelV5(
                **common,
                num_queries=8,
                top_k=self.config.get("top_k", 32),
                tau=self.tau_start,
                mil_weight=self.mil_loss_weight,
                retfound_ckpt=self.retfound_ckpt,
                retfound_pretrained=self.retfound_pretrained,
            )
        if self.model_version == "v5.5":
            log.info(
                f"使用 v5.5 模型 ROPModelV5_5（ST top-k + MIL），图像编码器: {self.image_encoder}"
            )
            return ROPModelV5_5(
                **common,
                num_queries=8,
                top_k=self.config.get("top_k", 32),
                tau=self.tau_start,
                mil_weight=self.mil_loss_weight,
                retfound_ckpt=self.retfound_ckpt,
                retfound_pretrained=self.retfound_pretrained,
            )
        if self.model_version == "v4.5":
            log.info(f"使用v4.5模型 ROPModelV4_5，图像编码器: {self.image_encoder}")
            return ROPModelV4_5(
                **common,
                debug=debug,
                use_batch_norm=use_batch_norm,
                num_queries=10,
            )
        if self.model_version == "v4":
            return ROPModelV4(
                **common, debug=debug, use_batch_norm=use_batch_norm, num_queries=10
            )
        if self.model_version == "v3.5":
            return ROPModelV3_5(**common, debug=debug, use_batch_norm=use_batch_norm)
        if self.model_version == "v3":
            return ROPModelV3(**common, debug=debug, use_batch_norm=use_batch_norm)
        if self.model_version == "v2":
            return ROPModelV2(**common, debug=debug, use_batch_norm=use_batch_norm)
        log.info("使用原始模型 ROPModel")
        return ROPModel(tabular_feature_dim=34)

    def _unpack_batch(self, batch):
        """兼容旧 collate (4-tuple) 与 padding collate (5-tuple)。"""
        if len(batch) == 5:
            images, tabular_features, labels, image_counts, image_mask = batch
        else:
            images, tabular_features, labels, image_counts = batch
            image_mask = None
        return images, tabular_features, labels, image_counts, image_mask

    def _forward(self, images, tabular_features, image_counts, image_mask=None):
        if self.model_version in V5_MODELS:
            return self.model(
                images, tabular_features, image_counts, image_mask=image_mask
            )
        if self.model_version in ["v3", "v3.5"]:
            return self.model(images, tabular_features, image_counts)
        return self.model(images, tabular_features)

    def _split_v5_outputs(self, outputs):
        """v5/v5.5 return (main_prob, mil_prob); older models return main only."""
        if self.model_version in V5_MODELS and isinstance(outputs, tuple):
            return outputs[0], outputs[1]
        return outputs, None

    def _match_label_shape(self, outputs, labels):
        if outputs.ndim != labels.ndim:
            if outputs.ndim > labels.ndim:
                while outputs.ndim > labels.ndim:
                    outputs = outputs.squeeze(-1)
            else:
                while outputs.ndim < labels.ndim:
                    outputs = outputs.unsqueeze(0)
        return outputs

    def _anneal_tau(self, epoch: int):
        if self.model_version not in V5_MODELS:
            return
        epochs = max(int(self.config.get("epochs", 1)), 1)
        t = min(max(epoch / (epochs - 1), 0.0), 1.0) if epochs > 1 else 1.0
        tau = self.tau_start + (self.tau_end - self.tau_start) * t
        core = self.model.module if isinstance(self.model, nn.DataParallel) else self.model
        if hasattr(core, "set_tau"):
            core.set_tau(tau)
            log.info(f"ST top-k temperature tau={tau:.4f}")

    def train_epoch(self, epoch):
        """训练一个 epoch"""
        self.model.train()
        self._anneal_tau(epoch)
        running_loss = 0.0

        # 添加进度条
        with tqdm(
            total=len(self.train_loader), desc=f"Training, Epoch {epoch}", unit="batch"
        ) as pbar:
            for i, batch in enumerate(self.train_loader):
                images, tabular_features, labels, image_counts, image_mask = (
                    self._unpack_batch(batch)
                )
                if images is None:
                    pbar.update(1)
                    continue

                # 移动到设备
                images = images.to(self.device)
                tabular_features = tabular_features.to(self.device)
                labels = labels.to(self.device)
                image_counts = image_counts.to(self.device)
                if image_mask is not None:
                    image_mask = image_mask.to(self.device)

                # 清零梯度
                self.optimizer.zero_grad()

                # 前向传播
                outputs = self._forward(
                    images, tabular_features, image_counts, image_mask
                )
                main_out, mil_out = self._split_v5_outputs(outputs)

                log.info(
                    f"Outputs shape: {main_out.shape}, Labels shape: {labels.shape}"
                )

                main_out = self._match_label_shape(main_out, labels)
                log.info(
                    f"After adjustment - Outputs shape: {main_out.shape}, Labels shape: {labels.shape}"
                )
                loss = self.criterion(main_out, labels.float())
                if mil_out is not None:
                    mil_out = self._match_label_shape(mil_out, labels)
                    loss = loss + self.mil_loss_weight * self.criterion(
                        mil_out, labels.float()
                    )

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
                for batch in data_loader:
                    images, tabular_features, labels, image_counts, image_mask = (
                        self._unpack_batch(batch)
                    )
                    if images is None:
                        pbar.update(1)
                        continue

                    # 移动到设备
                    images = images.to(self.device)
                    tabular_features = tabular_features.to(self.device)
                    labels = labels.to(self.device)
                    image_counts = image_counts.to(self.device)
                    if image_mask is not None:
                        image_mask = image_mask.to(self.device)

                    # 前向传播
                    outputs = self._forward(
                        images, tabular_features, image_counts, image_mask
                    )
                    main_out, mil_out = self._split_v5_outputs(outputs)

                    log.info(
                        f"Validation - Outputs shape: {main_out.shape}, Labels shape: {labels.shape}"
                    )

                    main_out = self._match_label_shape(main_out, labels)
                    log.info(
                        f"Validation - After adjustment - Outputs shape: {main_out.shape}, Labels shape: {labels.shape}"
                    )
                    loss = self.criterion(main_out, labels.float())
                    if mil_out is not None:
                        mil_out = self._match_label_shape(mil_out, labels)
                        loss = loss + self.mil_loss_weight * self.criterion(
                            mil_out, labels.float()
                        )
                    running_loss += loss.item()

                    # 收集标签和预测（只用主分支）
                    all_labels.extend(labels.cpu().numpy())
                    # 处理标量情况
                    output = main_out.squeeze().cpu().numpy()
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
        if self.start_epoch >= self.config["epochs"]:
            log.warning(
                f"checkpoint 已完成 {self.start_epoch} 个 epoch，"
                f"不小于配置的总 epoch 数 {self.config['epochs']}，无需继续训练"
            )
            return

        for epoch in range(self.start_epoch, self.config["epochs"]):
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
                self._save_state_dict(self.best_model_path)
                log.info(f"保存最佳模型，Val AUC: {val_auc:.4f}")

            # 每隔 save_epoch 个 epoch 额外保存一份 checkpoint
            epoch_1based = epoch + 1
            if self.save_epoch > 0 and epoch_1based % self.save_epoch == 0:
                ckpt_path = (
                    Path(self.config["save_dir"]) / f"checkpoint_epoch_{epoch_1based}.pth"
                )
                self._save_checkpoint(ckpt_path, epoch_1based)
                log.info(f"保存 checkpoint: {ckpt_path}")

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
        "--resume",
        type=str,
        default=None,
        help="从完整 checkpoint 继续训练，例如 checkpoint_epoch_4.pth",
    )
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
        choices=["v1", "v2", "v3", "v3.5", "v4", "v4.5", "v5", "v5.5"],
        help="模型版本。v5=表格条件化query看图; v5.5=图像聚合后与表拼接",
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
            "retfound",
        ],
        help="图像编码器；v5/v5.5 推荐 retfound",
    )
    parser.add_argument(
        "--retfound_ckpt",
        type=str,
        default="models/RETFound_mae_natureCFP.pth",
        help="RETFound 权重路径",
    )
    parser.add_argument(
        "--retfound_pretrained",
        type=lambda x: x.lower() == "true",
        default=True,
        help="是否加载 RETFound 预训练权重 (true/false)",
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
    # v5/v5.5 支持单卡变长 batch；旧模型单卡仍默认 1
    if args.model in V5_MODELS:
        batch_size = config_yaml["train"]["batch_size"] * max(gpu_count, 1)
    elif gpu_count == 1:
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
        "save_epoch": config_yaml["train"].get("save_epoch", 0),
        "save_dir": (
            args.save_dir if args.save_dir else config_yaml["train"]["save_dir"]
        ),
        "debug": DEBUG,
        "top_k": config_yaml.get("model", {}).get("top_k", 32),
        "mil_loss_weight": config_yaml.get("model", {}).get("mil_loss_weight", 0.5),
        "tau_start": config_yaml.get("model", {}).get("tau_start", 2.0),
        "tau_end": config_yaml.get("model", {}).get("tau_end", 0.3),
    }

    # v5 默认编码器
    image_encoder = args.image_encoder
    if args.model in V5_MODELS and image_encoder == "resnet34":
        image_encoder = "retfound"
        print("v5/v5.5 默认切换 image_encoder=retfound")

    # 初始化训练器
    trainer = Trainer(
        config,
        args.config,
        model_version=args.model,
        image_encoder=image_encoder,
        use_denoise=args.use_denoise,
        retfound_ckpt=args.retfound_ckpt,
        retfound_pretrained=args.retfound_pretrained,
    )
    if args.resume:
        trainer.resume(args.resume)

    # DEBUG模式下，只使用前5个数据样本
    if DEBUG:
        print("DEBUG模式：只使用前5个数据样本，训练1个epoch")
        # 保存原始数据加载器
        original_train_loader = trainer.train_loader
        original_val_loader = trainer.val_loader
        # original_test_loader = trainer.test_loader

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
