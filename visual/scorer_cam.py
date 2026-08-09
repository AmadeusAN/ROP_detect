"""A: Scorer Grad-CAM for v5 ResNet18 image scorer (target: mil_prob)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cam_common import (
    find_scorer_target_layer,
    normalize_cam,
    overlay_heatmap_on_image,
    save_image,
    tensor_to_uint8_image,
    unwrap_model,
)


class ScorerGradCAM:
    """Grad-CAM on scorer.backbone last conv, supervised by mil_prob."""

    def __init__(self, model: nn.Module, target_layer: nn.Module | None = None):
        self.model = unwrap_model(model)
        self.target_layer = target_layer or find_scorer_target_layer(self.model)
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self._hooks: list = []

    def _forward_hook(self, module, inputs, output):
        self.activations = output

    def _backward_hook(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def _setup_hooks(self):
        self._hooks = [
            self.target_layer.register_forward_hook(self._forward_hook),
            self.target_layer.register_full_backward_hook(self._backward_hook),
        ]

    def _remove_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks = []

    @torch.enable_grad()
    def generate(
        self,
        images: torch.Tensor,
        image_mask: torch.Tensor,
        indices: torch.Tensor,
        selected_mask: torch.Tensor | None = None,
    ) -> np.ndarray:
        """
        Args:
          images: (B, N, 3, H, W)
          image_mask: (B, N) bool
          indices: (B, K) top-k indices into N
          selected_mask: (B, K) optional validity of selected slots

        Returns:
          heatmaps: (B, K, H, W) float32 in [0, 1]
        """
        self.model.eval()
        b, n, c, h, w = images.shape
        k = indices.shape[1]
        device = images.device

        self._setup_hooks()
        self.model.zero_grad(set_to_none=True)

        scores, scorer_feats = self.model.scorer(images, image_mask)
        attn = torch.softmax(scores, dim=1)
        bag_feat = (attn.unsqueeze(-1) * scorer_feats).sum(dim=1)
        mil_prob = self.model.mil_head(bag_feat)
        mil_prob.sum().backward()

        if self.activations is None or self.gradients is None:
            self._remove_hooks()
            raise RuntimeError("Scorer Grad-CAM hooks did not capture activations/gradients")

        # Scorer only forwards valid frames: map flat valid order -> (B, N)
        flat_mask = image_mask.reshape(b * n)
        valid_pos = flat_mask.nonzero(as_tuple=False).squeeze(1)  # (num_valid,)

        acts = self.activations  # (num_valid, C, Hs, Ws)
        grads = self.gradients

        weights = grads.mean(dim=(2, 3))  # (num_valid, C)
        cam_valid = F.relu((weights[:, :, None, None] * acts).sum(dim=1))  # (num_valid, Hs, Ws)
        cam_valid = F.interpolate(
            cam_valid.unsqueeze(1),
            size=(h, w),
            mode="bilinear",
            align_corners=False,
        ).squeeze(1)

        cam_full = images.new_zeros(b * n, h, w)
        cam_full[valid_pos] = cam_valid
        cam_full = cam_full.view(b, n, h, w)

        # Gather top-k
        idx_exp = indices.unsqueeze(-1).unsqueeze(-1).expand(b, k, h, w)
        cam_topk = torch.gather(cam_full, 1, idx_exp)  # (B, K, H, W)

        if selected_mask is not None:
            cam_topk = cam_topk * selected_mask.view(b, k, 1, 1).float()

        self._remove_hooks()
        self.model.zero_grad(set_to_none=True)

        cam_np = cam_topk.detach().cpu().numpy()
        for bi in range(b):
            for ki in range(k):
                cam_np[bi, ki] = normalize_cam(cam_np[bi, ki])
        return cam_np


def save_scorer_cams(
    images: torch.Tensor,
    indices: torch.Tensor,
    heatmaps: np.ndarray,
    sample_dir: Path,
    selected_mask: torch.Tensor | None = None,
    max_images: int | None = None,
    save_original: bool = True,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """
    Save scorer CAM overlays for batch sample 0 (B=1 expected).

    Returns {slot_j: (original_uint8, overlay_uint8)}.
    """
    sample_dir = Path(sample_dir)
    sample_dir.mkdir(parents=True, exist_ok=True)

    assert images.shape[0] == 1, "save_scorer_cams expects batch_size=1"
    k = indices.shape[1]
    keep = k if max_images is None or max_images <= 0 else min(max_images, k)

    results: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for j in range(keep):
        if selected_mask is not None and not bool(selected_mask[0, j].item()):
            continue
        src_idx = int(indices[0, j].item())
        orig = tensor_to_uint8_image(images[0, src_idx])
        overlay = overlay_heatmap_on_image(orig, heatmaps[0, j])
        if save_original:
            save_image(orig, sample_dir / f"original_topk{j}.png")
        save_image(overlay, sample_dir / f"scorer_cam_topk{j}.png")
        results[j] = (orig, overlay)
    return results
