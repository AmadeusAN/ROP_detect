"""
纯图像模型测试。

v4.5:
  uv run python test_model_image.py --config config_version_1.yaml \
    --model_path weight_dir/Image/models_image_v4_5_version_1_e30/best_model.pth \
    --model v4.5 --image_encoder resnet34 --gpu 0 --use_denoise false

v5 (消融表格):
  uv run python test_model_image.py --config config_version_1.yaml \
    --model_path weight_dir/Image/models_image_v5_version_1_e20/best_model.pth \
    --model v5 --image_encoder retfound --gpu 0 --use_denoise false --batch_size 1 \
    --auc_curve_name "有无ROP（外部测试-纯图像v5）"
    
"""

import os
import argparse
import yaml
import torch
import torch.nn as nn
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    precision_recall_curve,
    roc_curve,
)
import numpy as np
from tqdm import tqdm
from data_loader import get_data_loader
from model_image import ROPModelV4_5_Image, ROPModelV5_Image

try:
    from visual.roc_utils import plot_and_save_roc_curve
except Exception:
    plot_and_save_roc_curve = None

V5_MODELS = {"v5"}


def calculate_metrics(y_true, y_pred, y_score):
    auc = roc_auc_score(y_true, y_score)
    precision_vals, recall_vals, thresholds = precision_recall_curve(y_true, y_score)
    f1_scores = 2 * (precision_vals * recall_vals) / (precision_vals + recall_vals)
    best_threshold = thresholds[np.argmax(f1_scores)]
    best_preds = [1 if p >= best_threshold else 0 for p in y_score]

    best_accuracy = accuracy_score(y_true, best_preds)
    best_precision = precision_score(y_true, best_preds)
    best_sensitivity = recall_score(y_true, best_preds)
    tn = sum((1 - y_true) * (1 - np.array(best_preds)))
    fp = sum((1 - y_true) * np.array(best_preds))
    best_specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    best_f1 = f1_score(y_true, best_preds)
    fpr, tpr, _ = roc_curve(y_true, y_score)

    return {
        "Accuracy": best_accuracy,
        "Precision": best_precision,
        "Sensitivity": best_sensitivity,
        "Specificity": best_specificity,
        "F1-score": best_f1,
        "AUC": auc,
        "Best Threshold": best_threshold,
        "FPR": fpr,
        "TPR": tpr,
    }


def test_model(
    model_path,
    test_data_path,
    batch_size=2,
    model_version="v4.5",
    image_encoder="resnet34",
    use_denoise=False,
    config="config.yaml",
    auc_curve_name=None,
    retfound_ckpt="models/RETFound_mae_natureCFP.pth",
    retfound_pretrained=True,
    top_k=32,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    if model_version in V5_MODELS:
        from data_loader_padding import get_data_loader as get_padding_loader

        loader_fn = get_padding_loader
        loader_kwargs = {"max_images": None}
    else:
        loader_fn = get_data_loader
        loader_kwargs = {}

    test_loader = loader_fn(
        test_data_path,
        config=config,
        batch_size=batch_size,
        shuffle=False,
        use_denoise=use_denoise,
        **loader_kwargs,
    )
    print(f"测试数据加载完成，共 {len(test_loader)} 个批次")

    if model_version == "v5":
        print(f"使用纯图像 v5 模型 ROPModelV5_Image，图像编码器: {image_encoder}")
        model = ROPModelV5_Image(
            image_encoder_name=image_encoder,
            num_queries=8,
            top_k=top_k,
            retfound_ckpt=retfound_ckpt,
            retfound_pretrained=retfound_pretrained,
        )
        model_name = "ROPModelV5_Image"
    else:
        print(f"使用纯图像模型 ROPModelV4_5_Image，图像编码器: {image_encoder}")
        model = ROPModelV4_5_Image(
            image_encoder_name=image_encoder,
            debug=True,
            use_batch_norm=False,
            num_queries=10,
        )
        model_name = "ROPModelV4_5_Image"

    print(f"使用 {torch.cuda.device_count()} 个GPU进行测试")
    if torch.cuda.device_count() > 1:
        print("使用 DataParallel 进行多GPU测试")
        model = nn.DataParallel(model)
    model.to(device)

    print(f"加载模型权重: {model_path}")
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    all_labels = []
    all_preds = []
    all_scores = []

    with torch.no_grad():
        with tqdm(total=len(test_loader), desc="Testing", unit="batch") as pbar:
            for batch in test_loader:
                if len(batch) == 5:
                    images, _, labels, image_counts, image_mask = batch
                else:
                    images, _, labels, image_counts = batch
                    image_mask = None
                if images is None:
                    pbar.update(1)
                    continue

                images = images.to(device)
                labels = labels.to(device)
                image_counts = image_counts.to(device)
                if image_mask is not None:
                    image_mask = image_mask.to(device)

                if model_version in V5_MODELS:
                    outputs = model(images, image_counts, image_mask=image_mask)
                    if isinstance(outputs, tuple):
                        outputs = outputs[0]
                else:
                    outputs = model(images, image_counts)

                all_labels.extend(labels.cpu().numpy())
                output = outputs.squeeze().cpu().numpy()
                if output.ndim == 0:
                    all_scores.append(output)
                    all_preds.append(1 if output >= 0.5 else 0)
                else:
                    all_scores.extend(output)
                    all_preds.extend([1 if p >= 0.5 else 0 for p in output])

                pbar.update(1)

    metrics = calculate_metrics(
        np.array(all_labels), np.array(all_preds), np.array(all_scores)
    )

    if auc_curve_name and plot_and_save_roc_curve is not None:
        image_path, data_path = plot_and_save_roc_curve(
            metrics["FPR"],
            metrics["TPR"],
            metrics["AUC"],
            auc_curve_name,
            model_name,
        )
        print(f"ROC 曲线已保存为: {image_path}")
        print(f"ROC 曲线数据已保存为: {data_path}")

    print("\n测试结果:")
    print("-" * 50)
    print(f"Test AUC: {metrics['AUC']:.4f}")
    print(f"Best Threshold: {metrics['Best Threshold']:.4f}")
    print("-" * 50)
    print("详细指标 (使用最佳阈值):")
    print(f"Accuracy: {metrics['Accuracy']:.4f}")
    print(f"Precision: {metrics['Precision']:.4f}")
    print(f"Sensitivity: {metrics['Sensitivity']:.4f}")
    print(f"Specificity: {metrics['Specificity']:.4f}")
    print(f"F1-score: {metrics['F1-score']:.4f}")
    print("-" * 50)

    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="测试纯图像 ROP 模型")
    parser.add_argument("--model_path", type=str, help="模型权重文件路径")
    parser.add_argument("--test_data", type=str, help="测试数据路径")
    parser.add_argument("--val_data", type=str, help="验证数据路径")
    parser.add_argument("--batch_size", type=int, help="批量大小")
    parser.add_argument(
        "--model",
        type=str,
        default="v4.5",
        choices=["v4.5", "v5"],
        help="纯图像模型版本",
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
        help="图像编码器",
    )
    parser.add_argument(
        "--retfound_ckpt",
        type=str,
        default="models/RETFound_mae_natureCFP.pth",
    )
    parser.add_argument(
        "--retfound_pretrained",
        type=lambda x: x.lower() == "true",
        default=True,
    )
    parser.add_argument("--gpu", type=str, default="0")
    parser.add_argument(
        "--use_denoise",
        type=lambda x: x.lower() == "true",
        default=False,
    )
    parser.add_argument("--config", type=str, default="config")
    parser.add_argument("--auc_curve_name", type=str, default=None)
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    print(f"使用GPU: {args.gpu}")
    print(f"使用配置文件: {args.config}")

    with open(args.config, "r", encoding="utf-8") as f:
        config_yaml = yaml.safe_load(f)

    model_path = (
        args.model_path if args.model_path else config_yaml["test"]["model_path"]
    )
    test_data = args.test_data if args.test_data else config_yaml["test"]["test_data"]
    val_data = (
        args.val_data
        if args.val_data
        else os.path.join(
            config_yaml["processed_data_path"]["combined"], "val_data.json"
        )
    )
    batch_size = (
        args.batch_size if args.batch_size else config_yaml["test"]["batch_size"]
    )
    top_k = config_yaml.get("model", {}).get("top_k", 32)

    image_encoder = args.image_encoder
    if args.model in V5_MODELS and image_encoder == "resnet34":
        image_encoder = "retfound"

    common_kwargs = dict(
        batch_size=batch_size,
        model_version=args.model,
        image_encoder=image_encoder,
        use_denoise=args.use_denoise,
        config=args.config,
        auc_curve_name=args.auc_curve_name,
        retfound_ckpt=args.retfound_ckpt,
        retfound_pretrained=args.retfound_pretrained,
        top_k=top_k,
    )

    if args.auc_curve_name and "内部" in args.auc_curve_name:
        print("\n=== 验证集测试结果 ===")
        test_model(model_path, val_data, **common_kwargs)
    else:
        print("\n=== 测试集测试结果 ===")
        test_model(model_path, test_data, **common_kwargs)
