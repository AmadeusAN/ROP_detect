import json
import re
from pathlib import Path

import plotly.graph_objects as go
import plotly.io as pio

VISUAL_DIR = Path("output/visual")
DATA_DIR = VISUAL_DIR / "data"

pio.kaleido.scope.default_format = "png"  # ty:ignore[invalid-assignment]
pio.kaleido.scope.default_width = 1200  # ty:ignore[invalid-assignment]
pio.kaleido.scope.default_height = 800  # ty:ignore[invalid-assignment]

ROC_LAYOUT = dict(
    xaxis_title="假阳性率 (FPR)",
    yaxis_title="真阳性率 (TPR)",
    xaxis=dict(range=[0, 1]),
    yaxis=dict(range=[0, 1]),
    legend=dict(x=0.99, y=0.01, xanchor="right", yanchor="bottom"),
    margin=dict(l=50, r=50, t=80, b=50),
    template="plotly_white",
)

ROC_COLORS = [
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
    "#bcbd22",
    "#17becf",
]


def sanitize_filename(name: str) -> str:
    return re.sub(r'[\\/:*?"<>|]', "_", name)


def roc_basename(model_name: str, curve_name: str) -> str:
    return f"{model_name}_{curve_name}"


def roc_image_path(model_name: str, curve_name: str) -> Path:
    return VISUAL_DIR / f"{sanitize_filename(roc_basename(model_name, curve_name))}.png"


def roc_data_path(model_name: str, curve_name: str) -> Path:
    return DATA_DIR / f"{sanitize_filename(roc_basename(model_name, curve_name))}.json"


def save_roc_curve_data(
    fpr,
    tpr,
    auc: float,
    curve_name: str,
    model_name: str,
    extra_metadata: dict | None = None,
) -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "curve_name": curve_name,
        "model_name": model_name,
        "auc": float(auc),
        "fpr": [float(x) for x in fpr],
        "tpr": [float(y) for y in tpr],
    }
    if extra_metadata:
        payload["metadata"] = extra_metadata

    data_path = roc_data_path(model_name, curve_name)
    with open(data_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return data_path


def load_roc_curve_data(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    required = {"curve_name", "model_name", "auc", "fpr", "tpr"}
    missing = required - set(data)
    if missing:
        raise ValueError(f"ROC 数据文件缺少字段: {missing} ({path})")
    return data


def add_random_guess_line(fig: go.Figure) -> None:
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="随机猜测",
            line=dict(color="gray", width=1, dash="dash"),
        )
    )


def build_roc_figure(
    curves: list[dict],
    title: str,
    include_random_guess: bool = True,
) -> go.Figure:
    fig = go.Figure()

    for idx, curve in enumerate(curves):
        color = ROC_COLORS[idx % len(ROC_COLORS)]
        label = curve.get(
            "label",
            f"{curve['model_name']} (AUC = {curve['auc']:.4f})",
        )
        fig.add_trace(
            go.Scatter(
                x=curve["fpr"],
                y=curve["tpr"],
                mode="lines",
                name=label,
                line=dict(color=color, width=2),
            )
        )

    if include_random_guess:
        add_random_guess_line(fig)

    fig.update_layout(title=title, **ROC_LAYOUT)
    return fig


def plot_and_save_roc_curve(
    fpr,
    tpr,
    auc: float,
    curve_name: str,
    model_name: str,
    extra_metadata: dict | None = None,
) -> tuple[Path, Path]:
    """绘制单条 ROC 曲线，保存 PNG 与 JSON 数据。"""
    VISUAL_DIR.mkdir(parents=True, exist_ok=True)

    fig = build_roc_figure(
        curves=[
            {
                "fpr": fpr,
                "tpr": tpr,
                "auc": auc,
                "model_name": model_name,
            }
        ],
        title=curve_name,
    )

    image_path = roc_image_path(model_name, curve_name)
    fig.write_image(str(image_path), scale=3)

    data_path = save_roc_curve_data(
        fpr=fpr,
        tpr=tpr,
        auc=auc,
        curve_name=curve_name,
        model_name=model_name,
        extra_metadata=extra_metadata,
    )

    return image_path, data_path
