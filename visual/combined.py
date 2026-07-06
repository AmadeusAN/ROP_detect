"""
合并多条 ROC 曲线到同一张图。

示例:
  uv run python visual/combined.py --title "有无ROP" --data output/visual/data/v4.5_有无ROP.json output/visual/data/v4.5_是否治疗.json

  uv run python visual/combined.py --title "ROC 对比" --data_dir output/visual/data --output output/visual/combined_roc.png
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


def main() -> None:
    parser = argparse.ArgumentParser(description="合并多条 ROC 曲线到同一张图")
    parser.add_argument(
        "--data",
        nargs="+",
        default=None,
        help="一个或多个 ROC JSON 数据文件或目录",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default=None,
        help="包含 ROC JSON 的目录；可与 --data 同时使用",
    )
    parser.add_argument(
        "--title",
        type=str,
        required=True,
        help="合并图的标题",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="输出 PNG 路径，默认 output/visual/combined_<title>.png",
    )
    parser.add_argument(
        "--label",
        nargs="+",
        default=None,
        help="可选，按 --data 顺序指定图例名称",
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir) if args.data_dir else None
    if args.data is None and data_dir is None:
        data_dir = DATA_DIR

    data_files = resolve_data_files(args.data, data_dir)

    if args.output:
        output_path = Path(args.output)
    else:
        output_path = VISUAL_DIR / f"combined_{sanitize_filename(args.title)}.png"

    saved_path = plot_combined_roc_curves(
        data_files=data_files,
        title=args.title,
        output_path=output_path,
        labels=args.label,
    )

    print(f"已合并 {len(data_files)} 条 ROC 曲线:")
    for path in data_files:
        print(f"  - {path}")
    print(f"合并图已保存为: {saved_path}")


if __name__ == "__main__":
    main()
