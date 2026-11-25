"""
RETFound MAE ViT-Large backbone (adapted from https://github.com/rmaphoh/RETFound).

Loads local weights from models/RETFound_mae_natureCFP.pth by default.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path

import torch
import torch.nn as nn
import timm.models.vision_transformer


DEFAULT_CKPT = Path(__file__).resolve().parent / "RETFound_mae_natureCFP.pth"


class VisionTransformer(timm.models.vision_transformer.VisionTransformer):
    """ViT with optional global average pooling (RETFound style)."""

    def __init__(self, global_pool: bool = False, **kwargs):
        super().__init__(**kwargs)
        self.global_pool = global_pool
        if self.global_pool:
            norm_layer = kwargs["norm_layer"]
            embed_dim = kwargs["embed_dim"]
            self.fc_norm = norm_layer(embed_dim)
            # Keep self.norm for checkpoint compatibility; unused when global_pool=True.

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x)
        cls_token = self.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((cls_token, x), dim=1)
        x = self.pos_drop(x + self.pos_embed)
        x = self.blocks(x)
        if self.global_pool:
            x = x[:, 1:, :].mean(dim=1)
            return self.fc_norm(x)
        x = self.norm(x)
        return x[:, 0]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_features(x)


def build_retfound_mae(
    img_size: int = 224, global_pool: bool = True
) -> VisionTransformer:
    return VisionTransformer(
        img_size=img_size,
        patch_size=16,
        embed_dim=1024,
        depth=24,
        num_heads=16,
        mlp_ratio=4,
        qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        num_classes=0,
        global_pool=global_pool,
    )


def interpolate_pos_embed(model: VisionTransformer, checkpoint_model: dict) -> None:
    if "pos_embed" not in checkpoint_model:
        return
    pos_embed_checkpoint = checkpoint_model["pos_embed"]
    embedding_size = pos_embed_checkpoint.shape[-1]
    num_patches = model.patch_embed.num_patches
    num_extra_tokens = model.pos_embed.shape[-2] - num_patches
    orig_size = int((pos_embed_checkpoint.shape[-2] - num_extra_tokens) ** 0.5)
    new_size = int(num_patches**0.5)
    if orig_size == new_size:
        return
    print(f"Position interpolate from {orig_size}x{orig_size} to {new_size}x{new_size}")
    extra_tokens = pos_embed_checkpoint[:, :num_extra_tokens]
    pos_tokens = pos_embed_checkpoint[:, num_extra_tokens:]
    pos_tokens = pos_tokens.reshape(-1, orig_size, orig_size, embedding_size).permute(
        0, 3, 1, 2
    )
    pos_tokens = torch.nn.functional.interpolate(
        pos_tokens, size=(new_size, new_size), mode="bicubic", align_corners=False
    )
    pos_tokens = pos_tokens.permute(0, 2, 3, 1).flatten(1, 2)
    checkpoint_model["pos_embed"] = torch.cat((extra_tokens, pos_tokens), dim=1)


def load_retfound_checkpoint(
    model: VisionTransformer, checkpoint_path: str | Path
) -> VisionTransformer:
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"RETFound checkpoint not found: {checkpoint_path}\n"
            f"Run: uv run python models/download_retfound.py"
        )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if isinstance(checkpoint, dict) and "model" in checkpoint:
        checkpoint_model = checkpoint["model"]
    elif isinstance(checkpoint, dict) and "teacher" in checkpoint:
        checkpoint_model = checkpoint["teacher"]
    else:
        checkpoint_model = checkpoint

    checkpoint_model = {
        k.replace("backbone.", ""): v for k, v in checkpoint_model.items()
    }
    checkpoint_model = {
        k.replace("mlp.w12.", "mlp.fc1."): v for k, v in checkpoint_model.items()
    }
    checkpoint_model = {
        k.replace("mlp.w3.", "mlp.fc2."): v for k, v in checkpoint_model.items()
    }

    state_dict = model.state_dict()
    for k in ["head.weight", "head.bias"]:
        if k in checkpoint_model and (
            k not in state_dict or checkpoint_model[k].shape != state_dict[k].shape
        ):
            del checkpoint_model[k]

    interpolate_pos_embed(model, checkpoint_model)
    missing, unexpected = model.load_state_dict(checkpoint_model, strict=False)
    print(
        f"Loaded RETFound from {checkpoint_path} "
        f"(missing={len(missing)}, unexpected={len(unexpected)})"
    )
    return model


class RETFoundEncoder(nn.Module):
    """Image encoder wrapper: (N, 3, H, W) -> (N, 1024)."""

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        img_size: int = 224,
        pretrained: bool = True,
    ):
        super().__init__()
        self.feature_dim = 1024
        self.backbone = build_retfound_mae(img_size=img_size, global_pool=True)
        if pretrained:
            ckpt = checkpoint_path or DEFAULT_CKPT
            load_retfound_checkpoint(self.backbone, checkpoint_path=ckpt)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.backbone(images)
