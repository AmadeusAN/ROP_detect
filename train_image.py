import os
import argparse
import random
import yaml
from rich import print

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
from model_image import ROPModelV4_5_Image, ROPModelV5_Image

log = getLogger(__name__)

V5_MODELS = {"v5"}


class Trainer:
    def __init__(
        self,
        config,
        config_path,
        model_version="v4.5",
        image_encoder="resnet34",
        use_denoise=False,
        retfound_ckpt=None,
        retfound_pretrained=True,
    ):
        """初始化纯图像训练器"""
        self.config = config
        self.model_version = model_version
        self.image_encoder = image_encoder
        self.use_denoise = use_denoise
        self.retfound_ckpt = retfound_ckpt
        self.retfound_pretrained = retfound_pretrained

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if model_version in V5_MODELS:
            from data_loader_padding import get_data_loader as get_padding_loader

            loader_fn = get_padding_loader
            loader_kwargs = {"max_images": None}
        else:
            loader_fn = get_data_loader
            loader_kwargs = {}

        self.train_loader = loader_fn(
            config["train_data"],
            config_path,
            batch_size=config["batch_size"],
            shuffle=True,
            use_denoise=use_denoise,
            **loader_kwargs,
        )
        self.val_loader = loader_fn(
            config["val_data"],
            config_path,
            batch_size=config["batch_size"],
            shuffle=False,
            use_denoise=use_denoise,
            **loader_kwargs,
        )

        self.mil_loss_weight = float(config.get("mil_loss_weight", 0.5))
        self.tau_start = float(config.get("tau_start", 2.0))
        self.tau_end = float(config.get("tau_end", 0.3))
        self.model = self._build_model()

        log.info(f"使用 {torch.cuda.device_count()} 个GPU进行训练")
        if torch.cuda.device_count() > 1:
            log.info("使用 DataParallel 进行多GPU训练")
            self.model = nn.DataParallel(self.model)
        self.model.to(self.device)

        self.criterion = nn.BCELoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=config["lr"])
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=config["epochs"])

        self.best_model_path = Path(config["save_dir"]) / "best_model.pth"
        self.best_model_path.parent.mkdir(parents=True, exist_ok=True)
        self.save_epoch = int(config.get("save_epoch", 0) or 0)
        log.info(f"模型保存路径: {self.best_model_path}")
        if self.save_epoch > 0:
            log.info(f"每隔 {self.save_epoch} 个 epoch 保存一次 checkpoint")

        self.best_val_auc = float("nan")
        self.start_epoch = 0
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

    def _build_model(self):
        if self.model_version == "v5":
            log.info(
                f"使用纯图像 v5 模型 ROPModelV5_Image，图像编码器: {self.image_encoder}"
            )
            return ROPModelV5_Image(
                image_encoder_name=self.image_encoder,
                num_queries=8,
                top_k=self.config.get("top_k", 32),
                tau=self.tau_start,
                mil_weight=self.mil_loss_weight,
                retfound_ckpt=self.retfound_ckpt,
                retfound_pretrained=self.retfound_pretrained,
            )

        log.info(
            f"使用v4.5模型 ROPModelV4_5_Image，图像编码器: {self.image_encoder}"
        )
        debug = self.config.get("debug", False)
        use_batch_norm = self.config.get("batch_size", 1) > 1
        return ROPModelV4_5_Image(
            image_encoder_name=self.image_encoder,
            debug=debug,
            use_batch_norm=use_batch_norm,
            num_queries=10,
        )

    def _unpack_batch(self, batch):
        if len(batch) == 5:
            images, tabular_features, labels, image_counts, image_mask = batch
        else:
            images, tabular_features, labels, image_counts = batch
            image_mask = None
        return images, tabular_features, labels, image_counts, image_mask

    def _forward(self, images, image_counts, image_mask=None):
        if self.model_version in V5_MODELS:
            return self.model(images, image_counts, image_mask=image_mask)
        return self.model(images, image_counts)

    def _split_outputs(self, outputs):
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
        core = (
            self.model.module
            if isinstance(self.model, nn.DataParallel)
            else self.model
        )
        if hasattr(core, "set_tau"):
            core.set_tau(tau)
            log.info(f"ST top-k temperature tau={tau:.4f}")

    def train_epoch(self, epoch):
        self.model.train()
        self._anneal_tau(epoch)
        running_loss = 0.0

        with tqdm(
            total=len(self.train_loader), desc=f"Training, Epoch {epoch}", unit="batch"
        ) as pbar:
            for i, batch in enumerate(self.train_loader):
                images, _, labels, image_counts, image_mask = self._unpack_batch(batch)
                if images is None:
                    pbar.update(1)
                    continue

                images = images.to(self.device)
                labels = labels.to(self.device)
                image_counts = image_counts.to(self.device)
                if image_mask is not None:
                    image_mask = image_mask.to(self.device)

                self.optimizer.zero_grad()
                outputs = self._forward(images, image_counts, image_mask)
                main_out, mil_out = self._split_outputs(outputs)

                main_out = self._match_label_shape(main_out, labels)
                loss = self.criterion(main_out, labels.float())
                if mil_out is not None:
                    mil_out = self._match_label_shape(mil_out, labels)
                    loss = loss + self.mil_loss_weight * self.criterion(
                        mil_out, labels.float()
                    )

                loss.backward()
                self.optimizer.step()

                running_loss += loss.item()
                pbar.update(1)
                pbar.set_postfix({"loss": "{:.4f}".format(loss.item())})
                step = epoch * len(self.train_loader) + i
                self.writer.add_scalar("Train/Loss", loss.item(), step)

        return running_loss / len(self.train_loader)

    def evaluate(self, data_loader, desc="Evaluating"):
        self.model.eval()
        running_loss = 0.0
        all_labels = []
        all_preds = []

        with torch.no_grad():
            with tqdm(total=len(data_loader), desc=desc, unit="batch") as pbar:
                for batch in data_loader:
                    images, _, labels, image_counts, image_mask = self._unpack_batch(
                        batch
                    )
                    if images is None:
                        pbar.update(1)
                        continue

                    images = images.to(self.device)
                    labels = labels.to(self.device)
                    image_counts = image_counts.to(self.device)
                    if image_mask is not None:
                        image_mask = image_mask.to(self.device)

                    outputs = self._forward(images, image_counts, image_mask)
                    main_out, mil_out = self._split_outputs(outputs)
                    main_out = self._match_label_shape(main_out, labels)
                    loss = self.criterion(main_out, labels.float())
                    if mil_out is not None:
                        mil_out = self._match_label_shape(mil_out, labels)
                        loss = loss + self.mil_loss_weight * self.criterion(
                            mil_out, labels.float()
                        )
                    running_loss += loss.item()

                    all_labels.extend(labels.cpu().numpy())
                    output = main_out.squeeze().cpu().numpy()
                    if output.ndim == 0:
                        all_preds.append(output)
                    else:
                        all_preds.extend(output)

                    pbar.update(1)
                    pbar.set_postfix({"loss": "{:.4f}".format(loss.item())})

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
            train_loss = self.train_epoch(epoch)
            val_loss, val_auc, _, _ = self.evaluate(self.val_loader, desc="Validating")
            self.scheduler.step()

            log.info(f"Epoch {epoch + 1}/{self.config['epochs']}")
            log.info(f"Train Loss: {train_loss:.4f}")
            log.info(f"Val Loss: {val_loss:.4f}, Val AUC: {val_auc:.4f}")
            log.info(f"当前学习率: {self.optimizer.param_groups[0]['lr']:.6f}")
            log.info("-" * 50)

            self.writer.add_scalar("Train/Epoch Loss", train_loss, epoch)
            self.writer.add_scalar("Val/Loss", val_loss, epoch)
            self.writer.add_scalar("Val/AUC", val_auc, epoch)
            self.writer.add_scalar(
                "Learning Rate", self.optimizer.param_groups[0]["lr"], epoch
            )

            if val_auc > self.best_val_auc or np.isnan(self.best_val_auc):
                self.best_val_auc = val_auc
                self._save_state_dict(self.best_model_path)
                log.info(f"保存最佳模型，Val AUC: {val_auc:.4f}")

            # 每隔 save_epoch 个 epoch 额外保存一份 checkpoint
            epoch_1based = epoch + 1
            if self.save_epoch > 0 and epoch_1based % self.save_epoch == 0:
                ckpt_path = (
                    Path(self.config["save_dir"])
                    / f"checkpoint_epoch_{epoch_1based}.pth"
                )
                self._save_checkpoint(ckpt_path, epoch_1based)
                log.info(f"保存 checkpoint: {ckpt_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="训练纯图像 ROP 模型")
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
        default="v4.5",
        choices=["v4.5", "v5"],
        help="纯图像模型版本: v4.5 或 v5（消融表格）",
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
        help="图像编码器；v5 推荐 retfound",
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
        help="是否加载 RETFound 预训练权重",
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

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    print(f"使用GPU: {args.gpu}")
    print(f"使用配置文件: {args.config}")

    with open(args.config, "r", encoding="utf-8") as f:
        config_yaml = yaml.safe_load(f)

    DEBUG = args.debug
    gpu_count = len(args.gpu.split(","))
    if args.model in V5_MODELS:
        batch_size = config_yaml["train"]["batch_size"] * max(gpu_count, 1)
    elif gpu_count == 1:
        batch_size = 1
    else:
        batch_size = config_yaml["train"]["batch_size"] * gpu_count
    print(f"根据 GPU 数量调整批量大小: {batch_size}")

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

    image_encoder = args.image_encoder
    if args.model in V5_MODELS and image_encoder == "resnet34":
        image_encoder = "retfound"
        print("v5 纯图像默认切换 image_encoder=retfound")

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

    if DEBUG:
        print("DEBUG模式：只使用前5个数据样本，训练1个epoch")
        original_train_loader = trainer.train_loader
        original_val_loader = trainer.val_loader
        from data_loader import ROPDataset
        from torch.utils.data import DataLoader
        import torch.utils.data as data

        train_dataset = ROPDataset(config["train_data"], args.config)
        val_dataset = ROPDataset(config["val_data"], args.config)

        def create_balanced_subset(dataset, max_size=5):
            positive_indices = []
            negative_indices = []
            for i in range(len(dataset)):
                item = dataset.data[i]
                if item["label"] == 1:
                    positive_indices.append(i)
                else:
                    negative_indices.append(i)
            subset_indices = []
            if positive_indices:
                subset_indices.append(positive_indices[0])
            if negative_indices:
                subset_indices.append(negative_indices[0])
            remaining_indices = [
                i for i in range(len(dataset)) if i not in subset_indices
            ]
            subset_indices.extend(remaining_indices[: max_size - len(subset_indices)])
            return subset_indices

        train_subset = data.Subset(train_dataset, create_balanced_subset(train_dataset))
        val_subset = data.Subset(val_dataset, create_balanced_subset(val_dataset))
        trainer.train_loader = DataLoader(
            train_subset,
            batch_size=1,
            shuffle=True,
            collate_fn=original_train_loader.collate_fn,
        )
        trainer.val_loader = DataLoader(
            val_subset,
            batch_size=1,
            shuffle=False,
            collate_fn=original_val_loader.collate_fn,
        )

    trainer.train()

    if DEBUG:
        model_path = os.path.join(config["save_dir"], "best_model.pth")
        if os.path.exists(model_path):
            print(f"模型已成功保存到: {model_path}")
            file_size = os.path.getsize(model_path)
            print(f"模型文件大小: {file_size / 1024 / 1024:.2f} MB")
        else:
            print("模型保存失败！")
