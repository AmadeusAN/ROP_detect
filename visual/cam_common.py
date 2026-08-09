"""Shared helpers for v5 heatmap visualization (A/B/D)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import yaml
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model import (  # noqa: E402
    ROPModelV5,
    ROPModelV5_5,
    _resolve_image_mask,
    straight_through_topk,
)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "output" / "visual" / "heatmap_v5"


def unwrap_model(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, nn.DataParallel) else model


def load_yaml_config(config_path: str | Path) -> dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_data_path(
    config: dict[str, Any],
    split: str,
    test_data: str | None = None,
    val_data: str | None = None,
) -> str:
    if split == "test":
        if test_data:
            return test_data
        return config.get("test", {}).get(
            "test_data", "processed_dataset/combined/test_data.json"
        )
    if val_data:
        return val_data
    combined = config.get("processed_data_path", {}).get(
        "combined", "processed_dataset/combined"
    )
    return str(Path(combined) / "val_data.json")


def build_v5_model(
    model_version: str = "v5",
    image_encoder: str = "retfound",
    top_k: int = 32,
    tabular_feature_dim: int = 34,
    retfound_ckpt: str = "models/RETFound_mae_natureCFP.pth",
    retfound_pretrained: bool = False,
    device: torch.device | None = None,
) -> nn.Module:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    common = dict(
        tabular_feature_dim=tabular_feature_dim,
        image_encoder_name=image_encoder,
        num_queries=8,
        top_k=top_k,
        retfound_ckpt=retfound_ckpt,
        retfound_pretrained=retfound_pretrained,
    )
    if model_version == "v5":
        model = ROPModelV5(**common)
    elif model_version == "v5.5":
        model = ROPModelV5_5(**common)
    else:
        raise ValueError(f"heatmap_v5 only supports v5/v5.5, got {model_version}")

    model.to(device)
    model.eval()
    return model


def load_v5_weights(model: nn.Module, model_path: str | Path, device: torch.device) -> None:
    state = torch.load(model_path, map_location=device, weights_only=False)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state)


def get_data_loader_v5(
    data_path: str,
    config_path: str,
    batch_size: int = 1,
    use_denoise: bool = False,
):
    from data_loader_padding import get_data_loader as get_padding_loader

    return get_padding_loader(
        data_path,
        config=config_path,
        batch_size=batch_size,
        shuffle=False,
        use_denoise=use_denoise,
    )


def unpack_batch(batch):
    """Return images, tabular, labels, image_counts, image_mask."""
    if len(batch) == 5:
        images, tabular_features, labels, image_counts, image_mask = batch
    else:
        images, tabular_features, labels, image_counts = batch
        image_mask = None
    return images, tabular_features, labels, image_counts, image_mask


def find_scorer_target_layer(model: nn.Module) -> nn.Module:
    """Locate ResNet18 layer4[-1].conv2 inside scorer.backbone."""
    m = unwrap_model(model)
    backbone = m.scorer.backbone
    if isinstance(backbone, nn.Sequential) and len(backbone) > 7:
        layer4 = backbone[7]
        if isinstance(layer4, nn.Sequential) and len(layer4) > 0:
            last_block = layer4[-1]
            if hasattr(last_block, "conv2"):
                return last_block.conv2

    last_conv = None
    for module in backbone.modules():
        if isinstance(module, nn.Conv2d):
            last_conv = module
    if last_conv is None:
        raise RuntimeError("Could not find Conv2d target layer in scorer.backbone")
    return last_conv


def find_retfound_target_block(model: nn.Module) -> nn.Module:
    m = unwrap_model(model)
    encoder = m.image_encoder
    if not hasattr(encoder, "backbone"):
        raise RuntimeError("image_encoder has no .backbone (expected RETFoundEncoder)")
    blocks = encoder.backbone.blocks
    return blocks[-1]


def select_topk_bundle(
    model: nn.Module,
    images: torch.Tensor,
    image_counts=None,
    image_mask=None,
):
    """
    Run scorer + ST top-k without RETFound.

    Returns:
      selected, selected_mask, soft_w, indices, scores, mil_prob, image_mask
    """
    m = unwrap_model(model)
    image_mask = _resolve_image_mask(images, image_counts, image_mask)
    scores, scorer_feats = m.scorer(images, image_mask)
    selected, selected_mask, soft_w, indices = straight_through_topk(
        images, scores, image_mask, top_k=m.top_k, tau=m.tau
    )
    attn = torch.softmax(scores, dim=1)
    bag_feat = (attn.unsqueeze(-1) * scorer_feats).sum(dim=1)
    mil_prob = m.mil_head(bag_feat)
    return selected, selected_mask, soft_w, indices, scores, mil_prob, image_mask


def tensor_to_uint8_image(img_chw: torch.Tensor) -> np.ndarray:
    """(3,H,W) normalized tensor -> (H,W,3) uint8."""
    img = img_chw.detach().float().cpu().numpy().transpose(1, 2, 0)
    img = img * IMAGENET_STD + IMAGENET_MEAN
    img = np.clip(img, 0.0, 1.0)
    return (img * 255.0).astype(np.uint8)


def overlay_heatmap_on_image(
    image: np.ndarray, heatmap: np.ndarray, alpha: float = 0.4
) -> np.ndarray:
    """JET overlay. image (H,W,3) uint8, heatmap (H,W) in [0,1]."""
    if heatmap.shape != image.shape[:2]:
        heatmap = (
            np.array(
                Image.fromarray((heatmap * 255).astype(np.uint8)).resize(
                    (image.shape[1], image.shape[0]), Image.BILINEAR
                )
            )
            / 255.0
        )

    h, w = heatmap.shape
    color = np.zeros((h, w, 3), dtype=np.float32)
    val = heatmap.astype(np.float32)
    # Vectorized approximate JET
    r = np.clip(1.5 - np.abs(4 * val - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * val - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * val - 1), 0, 1)
    color[..., 0] = r * 255
    color[..., 1] = g * 255
    color[..., 2] = b * 255

    overlay = image.astype(np.float32) * (1 - alpha) + color * alpha
    return np.clip(overlay, 0, 255).astype(np.uint8)


def normalize_cam(cam: np.ndarray) -> np.ndarray:
    cam = cam.astype(np.float32)
    cam = cam - cam.min()
    mx = cam.max()
    if mx > 0:
        cam = cam / mx
    return cam


def save_image(arr: np.ndarray, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)


def make_panel(
    original: np.ndarray,
    scorer_overlay: np.ndarray | None,
    retfound_overlay: np.ndarray | None,
) -> np.ndarray:
    """Horizontal panel: original | scorer | retfound (missing -> black)."""
    h, w = original.shape[:2]
    parts = [original]
    for item in (scorer_overlay, retfound_overlay):
        if item is None:
            parts.append(np.zeros_like(original))
        else:
            parts.append(item)
    return np.concatenate(parts, axis=1)


def sample_dir_name(sample_idx: int, label: float, prob: float) -> str:
    return f"sample{sample_idx}_label{int(label)}_prob{prob:.3f}"


def truncate_topk_indices(
    indices: torch.Tensor,
    scores: torch.Tensor,
    max_images: int | None,
) -> torch.Tensor:
    """
    Keep at most max_images top-k slots, ordered by scorer score (already topk order).
    indices: (B, K)
    """
    if max_images is None or max_images <= 0:
        return indices
    k = indices.shape[1]
    keep = min(max_images, k)
    return indices[:, :keep]


def select_sample_indices(
    dataset,
    num_samples: int,
    seed: int = 42,
    ensure_both_labels: bool = True,
) -> list[int]:
    """
    Randomly pick dataset indices for visualization.

    When ensure_both_labels and num_samples >= 2, guarantee at least one
    label-0 and one label-1 sample (if both classes exist). Remaining slots
    are filled by random draw from the rest.
    """
    import random

    labels = [int(item["label"]) for item in dataset.data]
    idx0 = [i for i, y in enumerate(labels) if y == 0]
    idx1 = [i for i, y in enumerate(labels) if y == 1]

    rng = random.Random(seed)
    n = max(int(num_samples), 0)
    if n == 0:
        return []

    chosen: list[int] = []
    if ensure_both_labels and n >= 2 and idx0 and idx1:
        chosen.append(rng.choice(idx0))
        chosen.append(rng.choice(idx1))
    elif n >= 1:
        pool = idx0 + idx1
        if not pool:
            raise RuntimeError("Dataset has no samples with label 0 or 1")
        # Prefer positive if user mainly cares about label 1 and only need 1 sample
        preferred = idx1 if idx1 else idx0
        chosen.append(rng.choice(preferred))

    remaining_need = n - len(chosen)
    if remaining_need > 0:
        leftover = [i for i in range(len(labels)) if i not in set(chosen)]
        if len(leftover) < remaining_need:
            raise RuntimeError(
                f"Need {n} samples but only {len(labels)} available "
                f"(already chose {len(chosen)})"
            )
        chosen.extend(rng.sample(leftover, remaining_need))

    rng.shuffle(chosen)
    print(
        f"sample indices (seed={seed}): {chosen} "
        f"(labels={[labels[i] for i in chosen]})"
    )
    return chosen


def load_batch_by_index(dataset, index: int, collate_fn):
    """Load a single dataset index and collate into a batch (B=1)."""
    return collate_fn([dataset[index]])
