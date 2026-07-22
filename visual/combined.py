"""
按指标合并 ROC 曲线，每个指标生成一张图。

默认从 output/visual/data 读取所有 ROC JSON，按三个指标分组输出：
  - combined_有无ROP.png
  - combined_有无治疗.png
  - combined_是否复发.png

示例:
  uv run python visual/combined.py
  uv run python visual/combined.py --data_dir output/visual/data
  uv run python visual/combined.py --metric 有无ROP
"""

import argparse
import sys
from pathlib import Path

import plotly.io as pio

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from roc_utils import (
    DATA_DIR,
    VISUAL_DIR,
    build_roc_figure,
    load_roc_curve_data,
    sanitize_filename,
)

pio.kaleido.scope.default_format = "png"  # ty:ignore[invalid-assignment]
pio.kaleido.scope.default_width = 1200  # ty:ignore[invalid-assignment]
pio.kaleido.scope.default_height = 800  # ty:ignore[invalid-assignment]

METRIC_GROUPS: dict[str, list[str]] = {
    "有无ROP": ["有无ROP"],
    "有无治疗": ["有无治疗", "是否治疗"],
    "是否复发": ["是否复发"],
}

DATASET_ORDER = [
    "内部测试",
    "外部测试",
    "省妇幼外部测试",
]


def resolve_data_files(data_paths: list[str] | None, data_dir: Path | None) -> list[Path]:
    files: list[Path] = []

    if data_paths:
        for item in data_paths:
            path = Path(item)
            if path.is_dir():
                files.extend(sorted(path.glob("*.json")))
            else:
                files.append(path)

    if data_dir is not None:
        files.extend(sorted(data_dir.glob("*.json")))

    unique_files = []
    seen = set()
    for path in files:
        resolved = path.resolve()
        if resolved not in seen and path.is_file():
            seen.add(resolved)
            unique_files.append(path)

    if not unique_files:
        raise FileNotFoundError("未找到任何 ROC 数据 JSON 文件")

    return unique_files


def match_metric(curve_name: str) -> str | None:
    for metric, keywords in METRIC_GROUPS.items():
        if any(keyword in curve_name for keyword in keywords):
            return metric
    return None


def dataset_sort_key(curve_name: str) -> tuple[int, int, str]:
    for idx, dataset in enumerate(DATASET_ORDER):
        if dataset in curve_name:
            return (0, idx, curve_name)
    return (1, len(DATASET_ORDER), curve_name)


def group_data_files_by_metric(data_files: list[Path]) -> dict[str, list[Path]]:
    grouped: dict[str, list[Path]] = {metric: [] for metric in METRIC_GROUPS}

    for path in data_files:
        data = load_roc_curve_data(path)
        metric = match_metric(data["curve_name"])
        if metric is None:
            continue
        grouped[metric].append(path)

    for metric in grouped:
        grouped[metric].sort(
            key=lambda path: dataset_sort_key(load_roc_curve_data(path)["curve_name"])
        )

    return grouped


def plot_combined_roc_curves(
    data_files: list[Path],
    title: str,
    output_path: Path,
    labels: list[str] | None = None,
) -> Path:
    curves = []
    for idx, path in enumerate(data_files):
        data = load_roc_curve_data(path)
        label = None
        if labels and idx < len(labels):
            label = labels[idx]
        elif data.get("curve_name"):
            label = f"{data['curve_name']} (AUC = {data['auc']:.4f})"

        curves.append(
            {
                "fpr": data["fpr"],
                "tpr": data["tpr"],
                "auc": data["auc"],
                "model_name": data["model_name"],
                "label": label,
            }
        )

    fig = build_roc_figure(curves=curves, title=title)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_image(str(output_path), scale=3)
    return output_path


def generate_metric_charts(
    data_files: list[Path],
    output_dir: Path,
    metrics: list[str] | None = None,
) -> list[Path]:
    grouped = group_data_files_by_metric(data_files)
    selected_metrics = metrics or list(METRIC_GROUPS)
    saved_paths: list[Path] = []

    for metric in selected_metrics:
        metric_files = grouped.get(metric, [])
        if not metric_files:
            print(f"跳过 {metric}：未找到对应 ROC 数据")
            continue

        output_path = output_dir / f"combined_{sanitize_filename(metric)}.png"
        saved_path = plot_combined_roc_curves(
            data_files=metric_files,
            title=metric,
            output_path=output_path,
        )
        saved_paths.append(saved_path)

        print(f"\n{metric}（{len(metric_files)} 条曲线）:")
        for path in metric_files:
            data = load_roc_curve_data(path)
            print(f"  - {data['curve_name']} (AUC = {data['auc']:.4f})")
        print(f"  已保存: {saved_path}")

    if not saved_paths:
        raise FileNotFoundError("未生成任何合并图，请检查数据文件是否包含三个指标的名称")

    return saved_paths


def main() -> None:
    parser = argparse.ArgumentParser(description="按指标合并 ROC 曲线，每个指标生成一张图")
    parser.add_argument(
        "--data",
        nargs="+",
        default=None,
        help="一个或多个 ROC JSON 数据文件或目录；默认使用 output/visual/data",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default=None,
        help="包含 ROC JSON 的目录；可与 --data 同时使用",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="输出目录，默认 output/visual",
    )
    parser.add_argument(
        "--metric",
        nargs="+",
        choices=list(METRIC_GROUPS),
        default=None,
        help="仅生成指定指标的图，默认生成全部三个指标",
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir) if args.data_dir else None
    if args.data is None and data_dir is None:
        data_dir = DATA_DIR

    output_dir = Path(args.output_dir) if args.output_dir else VISUAL_DIR
    data_files = resolve_data_files(args.data, data_dir)

    generate_metric_charts(
        data_files=data_files,
        output_dir=output_dir,
        metrics=args.metric,
    )


if __name__ == "__main__":
    main()
