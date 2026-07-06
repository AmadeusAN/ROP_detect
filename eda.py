import json
import os
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

# 创建输出目录
output_dir = Path("eda_visualizations")
output_dir.mkdir(exist_ok=True)

# 加载数据集
data_files = {
    "train": "processed_dataset/combined/train_data.json",
    "val": "processed_dataset/combined/val_data.json",
    "test": "processed_dataset/combined/test_data.json",
}

# 原始数据源
transformed_data_files = {
    "GDPH": "processed_dataset/GDPH/dataset.json",
    "ZJH": "processed_dataset/ZJH/dataset.json",
}


# 分析标签分布
def analyze_label_distribution():
    all_labels = []
    dataset_labels = {}

    for dataset_name, data_file in data_files.items():
        with open(data_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        labels = [item["label"] for item in data]
        dataset_labels[dataset_name] = labels
        all_labels.extend(labels)

        # 计算标签分布
        positive_count = sum(labels)
        negative_count = len(labels) - positive_count
        total_count = len(labels)

        print(f"{dataset_name}数据集:")
        print(f"  总样本数: {total_count}")
        print(
            f"  正样本数: {positive_count} ({positive_count / total_count * 100:.2f}%)"
        )
        print(
            f"  负样本数: {negative_count} ({negative_count / total_count * 100:.2f}%)"
        )
        print()

    # 计算总体标签分布
    total_count = len(all_labels)
    positive_count = sum(all_labels)
    negative_count = total_count - positive_count

    print("总体数据集:")
    print(f"  总样本数: {total_count}")
    print(f"  正样本数: {positive_count} ({positive_count / total_count * 100:.2f}%)")
    print(f"  负样本数: {negative_count} ({negative_count / total_count * 100:.2f}%)")
    print()

    # 检查是否存在类别不平衡
    if positive_count / total_count < 0.1 or positive_count / total_count > 0.9:
        print("警告: 数据集存在严重的类别不平衡问题！")
    elif positive_count / total_count < 0.2 or positive_count / total_count > 0.8:
        print("注意: 数据集存在一定程度的类别不平衡")
    else:
        print("数据集类别分布相对平衡")

    return dataset_labels


# 生成标签分布可视化
def plot_label_distribution(dataset_labels):
    # 数据集级别标签分布
    for dataset_name, labels in dataset_labels.items():
        positive_count = sum(labels)
        negative_count = len(labels) - positive_count

        data = pd.DataFrame(
            {
                "标签": ["正样本", "负样本"],
                "数量": [positive_count, negative_count],
                "比例": [positive_count / len(labels), negative_count / len(labels)],
            }
        )

        # 饼图
        fig = px.pie(
            data,
            values="数量",
            names="标签",
            title=f"{dataset_name}数据集标签分布",
            color_discrete_sequence=["#ff7f0e", "#1f77b4"],
        )
        fig.update_traces(textinfo="percent+label")
        fig.write_html(output_dir / f"{dataset_name}_label_distribution_pie.html")
        fig.write_image(output_dir / f"{dataset_name}_label_distribution_pie.png")

        # 条形图
        fig = px.bar(
            data,
            x="标签",
            y="数量",
            title=f"{dataset_name}数据集标签分布",
            color="标签",
            color_discrete_sequence=["#ff7f0e", "#1f77b4"],
        )
        fig.update_layout(yaxis_title="样本数量")
        fig.write_html(output_dir / f"{dataset_name}_label_distribution_bar.html")
        fig.write_image(output_dir / f"{dataset_name}_label_distribution_bar.png")

    # 总体标签分布
    all_labels = []
    for labels in dataset_labels.values():
        all_labels.extend(labels)

    positive_count = sum(all_labels)
    negative_count = len(all_labels) - positive_count

    data = pd.DataFrame(
        {
            "标签": ["正样本", "负样本"],
            "数量": [positive_count, negative_count],
            "比例": [
                positive_count / len(all_labels),
                negative_count / len(all_labels),
            ],
        }
    )

    # 饼图
    fig = px.pie(
        data,
        values="数量",
        names="标签",
        title="总体数据集标签分布",
        color_discrete_sequence=["#ff7f0e", "#1f77b4"],
    )
    fig.update_traces(textinfo="percent+label")
    fig.write_html(output_dir / "overall_label_distribution_pie.html")
    fig.write_image(output_dir / "overall_label_distribution_pie.png")

    # 条形图
    fig = px.bar(
        data,
        x="标签",
        y="数量",
        title="总体数据集标签分布",
        color="标签",
        color_discrete_sequence=["#ff7f0e", "#1f77b4"],
    )
    fig.update_layout(yaxis_title="样本数量")
    fig.write_html(output_dir / "overall_label_distribution_bar.html")
    fig.write_image(output_dir / "overall_label_distribution_bar.png")


# 分析表格特征
def analyze_tabular_features():
    # 加载训练集数据
    with open(data_files["train"], "r", encoding="utf-8") as f:
        data = json.load(f)

    # 提取表格特征
    features = []
    for item in data:
        feature_dict = item["tabular_features"]
        feature_dict["label"] = item["label"]
        features.append(feature_dict)

    df = pd.DataFrame(features)

    # 保存特征统计信息
    stats = df.describe()
    stats.to_csv(output_dir / "tabular_features_stats.csv")

    # 绘制特征相关性热图
    corr = df.corr()
    fig = px.imshow(
        corr, title="表格特征相关性热图", color_continuous_scale="RdBu_r", aspect="auto"
    )
    fig.write_html(output_dir / "feature_correlation_heatmap.html")
    fig.write_image(output_dir / "feature_correlation_heatmap.png")

    print(
        "表格特征分析完成，统计信息已保存到 eda_visualizations/tabular_features_stats.csv"
    )


# 分析原始数据集（下采样之前）的标签分布
def analyze_original_datasets():
    print("分析原始数据集（下采样之前）的标签分布:")
    print("-" * 50)

    all_original_labels = []
    original_dataset_labels = {}

    for dataset_name, data_file in transformed_data_files.items():
        with open(data_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        # 提取标签
        labels = []
        for item in data:
            # 处理不同的标签键
            if "ROP" in item:
                label = int(float(item["ROP"]))
            elif "有无ROP" in item:
                label = int(float(item["有无ROP"]))
            else:
                continue
            labels.append(label)

        original_dataset_labels[dataset_name] = labels
        all_original_labels.extend(labels)

        # 计算标签分布
        positive_count = sum(labels)
        negative_count = len(labels) - positive_count
        total_count = len(labels)

        print(f"{dataset_name}数据集:")
        print(f"  总样本数: {total_count}")
        print(
            f"  正样本数: {positive_count} ({positive_count / total_count * 100:.2f}%)"
        )
        print(
            f"  负样本数: {negative_count} ({negative_count / total_count * 100:.2f}%)"
        )
        print()

    # 计算总体标签分布
    total_count = len(all_original_labels)
    positive_count = sum(all_original_labels)
    negative_count = total_count - positive_count

    print("原始合并数据集（下采样之前）:")
    print(f"  总样本数: {total_count}")
    print(f"  正样本数: {positive_count} ({positive_count / total_count * 100:.2f}%)")
    print(f"  负样本数: {negative_count} ({negative_count / total_count * 100:.2f}%)")
    print()

    # 检查是否存在类别不平衡
    if positive_count / total_count < 0.1 or positive_count / total_count > 0.9:
        print("警告: 原始数据集存在严重的类别不平衡问题！")
    elif positive_count / total_count < 0.2 or positive_count / total_count > 0.8:
        print("注意: 原始数据集存在一定程度的类别不平衡")
    else:
        print("原始数据集类别分布相对平衡")

    return original_dataset_labels


# 生成原始数据集标签分布可视化
def plot_original_label_distribution(original_dataset_labels):
    # 数据集级别标签分布
    for dataset_name, labels in original_dataset_labels.items():
        positive_count = sum(labels)
        negative_count = len(labels) - positive_count

        data = pd.DataFrame(
            {
                "标签": ["正样本", "负样本"],
                "数量": [positive_count, negative_count],
                "比例": [positive_count / len(labels), negative_count / len(labels)],
            }
        )

        # 饼图
        fig = px.pie(
            data,
            values="数量",
            names="标签",
            title=f"原始{dataset_name}数据集标签分布（下采样前）",
            color_discrete_sequence=["#ff7f0e", "#1f77b4"],
        )
        fig.update_traces(textinfo="percent+label")
        fig.write_html(
            output_dir / f"original_{dataset_name}_label_distribution_pie.html"
        )
        fig.write_image(
            output_dir / f"original_{dataset_name}_label_distribution_pie.png"
        )

        # 条形图
        fig = px.bar(
            data,
            x="标签",
            y="数量",
            title=f"原始{dataset_name}数据集标签分布（下采样前）",
            color="标签",
            color_discrete_sequence=["#ff7f0e", "#1f77b4"],
        )
        fig.update_layout(yaxis_title="样本数量")
        fig.write_html(
            output_dir / f"original_{dataset_name}_label_distribution_bar.html"
        )
        fig.write_image(
            output_dir / f"original_{dataset_name}_label_distribution_bar.png"
        )

    # 总体标签分布
    all_labels = []
    for labels in original_dataset_labels.values():
        all_labels.extend(labels)

    positive_count = sum(all_labels)
    negative_count = len(all_labels) - positive_count

    data = pd.DataFrame(
        {
            "标签": ["正样本", "负样本"],
            "数量": [positive_count, negative_count],
            "比例": [
                positive_count / len(all_labels),
                negative_count / len(all_labels),
            ],
        }
    )

    # 饼图
    fig = px.pie(
        data,
        values="数量",
        names="标签",
        title="原始合并数据集标签分布（下采样前）",
        color_discrete_sequence=["#ff7f0e", "#1f77b4"],
    )
    fig.update_traces(textinfo="percent+label")
    fig.write_html(output_dir / "original_overall_label_distribution_pie.html")
    fig.write_image(output_dir / "original_overall_label_distribution_pie.png")

    # 条形图
    fig = px.bar(
        data,
        x="标签",
        y="数量",
        title="原始合并数据集标签分布（下采样前）",
        color="标签",
        color_discrete_sequence=["#ff7f0e", "#1f77b4"],
    )
    fig.update_layout(yaxis_title="样本数量")
    fig.write_html(output_dir / "original_overall_label_distribution_bar.html")
    fig.write_image(output_dir / "original_overall_label_distribution_bar.png")


if __name__ == "__main__":
    print("开始EDA分析...")
    print("=" * 50)

    # 分析原始数据集（下采样之前）
    print("1. 原始数据集（下采样之前）标签分布分析:")
    print("-" * 30)
    original_dataset_labels = analyze_original_datasets()

    print("\n2. 生成原始数据集标签分布可视化...")
    print("-" * 30)
    plot_original_label_distribution(original_dataset_labels)

    # 分析处理后数据集（下采样之后）
    print("\n3. 处理后数据集（下采样之后）标签分布分析:")
    print("-" * 30)
    dataset_labels = analyze_label_distribution()

    print("\n4. 生成处理后数据集标签分布可视化...")
    print("-" * 30)
    plot_label_distribution(dataset_labels)

    print("\n5. 分析表格特征...")
    print("-" * 30)
    analyze_tabular_features()

    print("\n" + "=" * 50)
    print("EDA分析完成！")
    print(f"可视化结果已保存到: {output_dir.absolute()}")
