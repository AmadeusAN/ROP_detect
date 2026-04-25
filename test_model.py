"""
uv run python test_model.py --config config_version_2.yaml --model_path weight_dir/models_v4_5_version_2_e40/best_model.pth --model v4.5 --image_encoder resnet34 --gpu 2 --use_denoise false --auc_curve_name 是否治疗（外部验证）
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
from pathlib import Path
from tqdm import tqdm
import plotly.graph_objects as go
import plotly.io as pio

# 设置 Plotly 渲染器为静态图片，确保分辨率清晰
pio.kaleido.scope.default_format = "png"
pio.kaleido.scope.default_width = 1200
pio.kaleido.scope.default_height = 800

# 先不设置GPU，稍后根据命令行参数设置
# os.environ["CUDA_VISIBLE_DEVICES"] = "0"

from data_loader import get_data_loader
from model import (
    ROPModel,
    ROPModelV2,
    ROPModelV3,
    ROPModelV3_5,
    ROPModelV4,
    ROPModelV4_5,
)


def plot_roc_curve(fpr, tpr, auc, log_name, model_name):
    """使用 Plotly 绘制 ROC 曲线并保存为文件"""
    # 创建 ROC 曲线
    fig = go.Figure()

    # 添加 ROC 曲线
    fig.add_trace(
        go.Scatter(
            x=fpr,
            y=tpr,
            mode="lines",
            name=f"{model_name} (AUC = {auc:.4f})",
            line=dict(color="blue", width=2),
        )
    )

    # 添加对角线
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="随机猜测",
            line=dict(color="gray", width=1, dash="dash"),
        )
    )

    # 设置布局
    fig.update_layout(
        title=f"{log_name}",
        xaxis_title="假阳性率 (FPR)",
        yaxis_title="真阳性率 (TPR)",
        xaxis=dict(range=[0, 1]),
        yaxis=dict(range=[0, 1]),
        legend=dict(x=0.01, y=0.99),
        margin=dict(l=50, r=50, t=80, b=50),
        template="plotly_white",
    )

    # 保存为文件
    fig.write_image(f"{model_name}_{log_name}.png", scale=3)
    print(f"ROC 曲线已保存为: {model_name}_{log_name}.png")


def calculate_metrics(y_true, y_pred, y_score):
    """计算各种评估指标"""
    # 计算AUC（不依赖阈值）
    auc = roc_auc_score(y_true, y_score)

    # 计算最佳阈值（基于F1分数）
    precision_vals, recall_vals, thresholds = precision_recall_curve(y_true, y_score)
    f1_scores = 2 * (precision_vals * recall_vals) / (precision_vals + recall_vals)
    best_threshold = thresholds[np.argmax(f1_scores)]

    # 使用最佳阈值生成预测值
    best_preds = [1 if p >= best_threshold else 0 for p in y_score]

    # 计算最佳阈值下的指标
    best_accuracy = accuracy_score(y_true, best_preds)
    best_precision = precision_score(y_true, best_preds)
    best_sensitivity = recall_score(y_true, best_preds)

    # 计算最佳阈值下的特异性（Specificity）
    tn = sum((1 - y_true) * (1 - np.array(best_preds)))
    fp = sum((1 - y_true) * np.array(best_preds))
    best_specificity = tn / (tn + fp) if (tn + fp) > 0 else 0

    # 计算最佳阈值下的F1分数
    best_f1 = f1_score(y_true, best_preds)

    # 计算ROC曲线的FPR和TPR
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
    model_version="v1",
    image_encoder="resnet34",
    use_denoise=False,
    config="config.yaml",
    auc_curve_name=None,
):
    """测试模型性能"""
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # 加载测试数据
    test_loader = get_data_loader(
        test_data_path,
        config=config,
        batch_size=batch_size,
        shuffle=False,
        use_denoise=use_denoise,
    )
    print(f"测试数据加载完成，共 {len(test_loader)} 个批次")

    # 初始化模型
    if model_version == "v1":
        print("使用原始模型 ROPModel")
        model = ROPModel(tabular_feature_dim=34)
    elif model_version == "v2":
        print(f"使用升级模型 ROPModelV2，图像编码器: {image_encoder}")
        # 测试时不使用 batch normalization，与训练时保持一致
        model = ROPModelV2(
            tabular_feature_dim=34,
            image_encoder_name=image_encoder,
            debug=True,
            use_batch_norm=False,
        )
    elif model_version == "v3":
        print(f"使用v3模型 ROPModelV3，图像编码器: {image_encoder}")
        # 测试时不使用 batch normalization，与训练时保持一致
        model = ROPModelV3(
            tabular_feature_dim=34,
            image_encoder_name=image_encoder,
            debug=True,
            use_batch_norm=False,
            top_k=10,  # 默认top_k=10
        )
    elif model_version == "v3.5":
        print(f"使用v3.5模型 ROPModelV3_5，图像编码器: {image_encoder}")
        # 测试时不使用 batch normalization，与训练时保持一致
        model = ROPModelV3_5(
            tabular_feature_dim=34,
            image_encoder_name=image_encoder,
            debug=True,
            use_batch_norm=False,
            top_k=10,  # 默认top_k=10
        )
    elif model_version == "v4":
        print(f"使用v4模型 ROPModelV4，图像编码器: {image_encoder}")
        # 测试时不使用 batch normalization，与训练时保持一致
        model = ROPModelV4(
            tabular_feature_dim=34,
            image_encoder_name=image_encoder,
            debug=True,
            use_batch_norm=False,
            num_queries=10,  # 默认num_queries=10
        )
    elif model_version == "v4.5":
        print(f"使用v4.5模型 ROPModelV4_5，图像编码器: {image_encoder}")
        # 测试时不使用 batch normalization，与训练时保持一致
        model = ROPModelV4_5(
            tabular_feature_dim=34,
            image_encoder_name=image_encoder,
            debug=True,
            use_batch_norm=False,
            num_queries=10,  # 默认num_queries=10
        )

    # 多GPU测试
    print(f"使用 {torch.cuda.device_count()} 个GPU进行测试")
    if torch.cuda.device_count() > 1:
        print("使用 DataParallel 进行多GPU测试")
        model = nn.DataParallel(model)
    model.to(device)

    # 加载模型权重，处理 DataParallel 包装的情况
    print(f"加载模型权重: {model_path}")
    if isinstance(model, nn.DataParallel):
        model.module.load_state_dict(torch.load(model_path, map_location=device))
    else:
        model.load_state_dict(torch.load(model_path, map_location=device))

    model.eval()

    # 收集预测结果
    all_labels = []
    all_preds = []
    all_scores = []

    with torch.no_grad():
        with tqdm(total=len(test_loader), desc="Testing", unit="batch") as pbar:
            for images, tabular_features, labels, image_counts in test_loader:
                if images is None:
                    pbar.update(1)
                    continue

                # 移动到设备
                images = images.to(device)
                tabular_features = tabular_features.to(device)
                labels = labels.to(device)
                image_counts = image_counts.to(device)

                # 前向传播
                if model_version in ["v3", "v3.5"]:
                    outputs = model(images, tabular_features, image_counts)
                else:
                    outputs = model(images, tabular_features)

                # 收集标签和预测
                all_labels.extend(labels.cpu().numpy())

                # 处理标量情况
                output = outputs.squeeze().cpu().numpy()
                if output.ndim == 0:
                    all_scores.append(output)
                    all_preds.append(1 if output >= 0.5 else 0)
                else:
                    all_scores.extend(output)
                    all_preds.extend([1 if p >= 0.5 else 0 for p in output])

                pbar.update(1)

    # 计算指标
    metrics = calculate_metrics(
        np.array(all_labels), np.array(all_preds), np.array(all_scores)
    )

    # 绘制 AUC 曲线
    if auc_curve_name:
        plot_roc_curve(
            metrics["FPR"],
            metrics["TPR"],
            metrics["AUC"],
            auc_curve_name,
            model_version,
        )

    # 打印结果
    print("\n测试结果:")
    print("-" * 50)
    print(f"Test Loss: N/A")  # 测试脚本不计算损失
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
    # 解析命令行参数
    parser = argparse.ArgumentParser(description="测试ROP检测模型")
    parser.add_argument(
        "--model_path",
        type=str,
        help="模型权重文件路径",
    )
    parser.add_argument(
        "--test_data",
        type=str,
        help="测试数据路径",
    )
    parser.add_argument(
        "--val_data",
        type=str,
        help="验证数据路径",
    )
    parser.add_argument("--batch_size", type=int, help="批量大小")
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
        "--config",
        type=str,
        default="config",
        help="配置文件路径",
    )

    parser.add_argument(
        "--auc_curve_name",
        type=str,
        default=None,
        help="AUC 曲线图的名称（不包含文件扩展名）",
    )

    args = parser.parse_args()

    # 设置GPU
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    print(f"使用GPU: {args.gpu}")

    print(f"使用配置文件: {args.config}")
    # 加载配置文件
    with open(args.config, "r", encoding="utf-8") as f:
        config_yaml = yaml.safe_load(f)

    # 使用命令行参数或配置文件中的值
    model_path = (
        args.model_path if args.model_path else config_yaml["test"]["model_path"]
    )
    test_data = (
        args.test_data
        if args.test_data
        else os.path.join(
            config_yaml["processed_data_path"]["combined"], "test_data.json"
        )
    )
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

    # 测试验证集
    # print("\n=== 验证集测试结果 ===")
    # test_model(
    #     model_path,
    #     val_data,
    #     batch_size,
    #     model_version=args.model,
    #     image_encoder=args.image_encoder,
    #     use_denoise=args.use_denoise,
    #     config=args.config,
    #     auc_curve_name=args.auc_curve_name,
    # )

    # 测试测试集
    print("\n=== 测试集测试结果 ===")
    test_model(
        model_path,
        test_data,
        batch_size,
        model_version=args.model,
        image_encoder=args.image_encoder,
        use_denoise=args.use_denoise,
        config=args.config,
        auc_curve_name=args.auc_curve_name,
    )
