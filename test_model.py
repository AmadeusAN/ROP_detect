import os
import argparse
import torch
import torch.nn as nn
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    precision_recall_curve,
)
import numpy as np
from pathlib import Path
from tqdm import tqdm

# 设置多GPU支持，使用与训练相同的GPU
os.environ["CUDA_VISIBLE_DEVICES"] = "1,2"

from data_loader import get_data_loader
from model import ROPModel


def calculate_metrics(y_true, y_pred, y_score):
    """计算各种评估指标"""
    # 计算准确率
    accuracy = accuracy_score(y_true, y_pred)

    # 计算精确率
    precision = precision_score(y_true, y_pred)

    # 计算召回率（Sensitivity）
    sensitivity = recall_score(y_true, y_pred)

    # 计算特异性（Specificity）
    tn = sum((1 - y_true) * (1 - y_pred))
    fp = sum((1 - y_true) * y_pred)
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0

    # 计算F1分数
    f1 = f1_score(y_true, y_pred)

    # 计算AUC
    auc = roc_auc_score(y_true, y_score)

    # 计算最佳阈值（基于F1分数）
    precision_vals, recall_vals, thresholds = precision_recall_curve(y_true, y_score)
    f1_scores = 2 * (precision_vals * recall_vals) / (precision_vals + recall_vals)
    best_threshold = thresholds[np.argmax(f1_scores)]

    # 计算最佳阈值下的准确率
    best_preds = [1 if p >= best_threshold else 0 for p in y_score]
    best_accuracy = accuracy_score(y_true, best_preds)

    return {
        "Accuracy": accuracy,
        "Precision": precision,
        "Sensitivity": sensitivity,
        "Specificity": specificity,
        "F1-score": f1,
        "AUC": auc,
        "Best Threshold": best_threshold,
        "Best Accuracy": best_accuracy,
    }


def test_model(model_path, test_data_path, batch_size=2):
    """测试模型性能"""
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # 加载测试数据
    test_loader = get_data_loader(test_data_path, batch_size=batch_size, shuffle=False)
    print(f"测试数据加载完成，共 {len(test_loader)} 个批次")

    # 初始化模型
    model = ROPModel(tabular_feature_dim=34)

    # 多GPU数据并行
    if torch.cuda.device_count() > 1:
        print(f"使用 {torch.cuda.device_count()} 个GPU进行测试")
        model = nn.DataParallel(model)

    model.to(device)

    # 加载模型权重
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
            for images, tabular_features, labels in test_loader:
                if images is None:
                    pbar.update(1)
                    continue

                # 移动到设备
                images = images.to(device)
                tabular_features = tabular_features.to(device)
                labels = labels.to(device)

                # 前向传播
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

    # 打印结果
    print("\n测试结果:")
    print("-" * 50)
    print(f"Test Loss: N/A")  # 测试脚本不计算损失
    print(f"Test AUC: {metrics['AUC']:.4f}")
    print(f"Best Threshold: {metrics['Best Threshold']:.4f}")
    print(f"Best Accuracy: {metrics['Best Accuracy']:.4f}")
    print("-" * 50)
    print("详细指标:")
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
        default="model_refined_2/best_model.pth",
        help="模型权重文件路径",
    )
    parser.add_argument(
        "--test_data",
        type=str,
        default="processed_dataset_2/combined/test_data.json",
        help="测试数据路径",
    )
    parser.add_argument("--batch_size", type=int, default=2, help="批量大小")
    args = parser.parse_args()

    # 测试模型
    test_model(args.model_path, args.test_data, args.batch_size)
