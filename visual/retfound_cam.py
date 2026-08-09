"""B: RETFound patch-token Grad-CAM++ for v5 visual encoder (target: main_prob)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cam_common import (
    find_retfound_target_block,
    normalize_cam,
    overlay_heatmap_on_image,
    save_image,
    tensor_to_uint8_image,
    unwrap_model,
)
from model import (
    ROPModelV5_5,
    _encode_images_masked,
    _resolve_image_mask,
    straight_through_topk,
)


class RETFoundGradCAMpp:
    """
    Grad-CAM++ on last ViT block patch tokens.

    Hook output shape: (N_valid, 1+P, D) -> drop CLS -> (N, D, gh, gw).
    """

    def __init__(self, model: nn.Module, target_block: nn.Module | None = None):
        self.model = unwrap_model(model)
        self.target_block = target_block or find_retfound_target_block(self.model)
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self._hooks: list = []

    def _forward_hook(self, module, inputs, output):
        self.activations = output

    def _backward_hook(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def _setup_hooks(self):
        self._hooks = [
            self.target_block.register_forward_hook(self._forward_hook),
            self.target_block.register_full_backward_hook(self._backward_hook),
        ]

    def _remove_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks = []

    def _tokens_to_maps(self, tokens: torch.Tensor) -> torch.Tensor:
        """(N, 1+P, D) -> (N, D, gh, gw) patch maps."""
        patches = tokens[:, 1:, :]  # drop CLS
        n, p, d = patches.shape
        gh = int(p**0.5)
        gw = p // gh
        if gh * gw != p:
            raise RuntimeError(f"Cannot reshape {p} patches into a square grid")
        return patches.permute(0, 2, 1).reshape(n, d, gh, gw)

    def _gradcampp(self, acts: torch.Tensor, grads: torch.Tensor) -> torch.Tensor:
        """
        acts, grads: (N, C, H, W)
        returns CAM: (N, H, W)
        """
        grads_pos = F.relu(grads)
        grad2 = grads_pos * grads_pos
        grad3 = grad2 * grads_pos
        denom = 2.0 * grad2 + (acts * grad3).sum(dim=(2, 3), keepdim=True)
        denom = torch.where(denom != 0, denom, torch.ones_like(denom))
        alpha = grad2 / denom
        weights = (alpha * grads_pos).sum(dim=(2, 3))  # (N, C)
        cam = F.relu((weights[:, :, None, None] * acts).sum(dim=1))
        return cam

    def _forward_main_prob(
        self,
        images: torch.Tensor,
        tabular_features: torch.Tensor,
        image_counts=None,
        image_mask=None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Differentiable forward returning main_prob + selection tensors.
        Mirrors ROPModelV5 / V5_5 with hooks active on RETFound.
        """
        m = self.model
        image_mask = _resolve_image_mask(images, image_counts, image_mask)
        selected, selected_mask, soft_w, mil_prob, scores = m._score_and_select(
            images, image_mask
        )

        image_feats = _encode_images_masked(m.image_encoder, selected, selected_mask)
        image_feats = m._apply_st_to_features(image_feats, soft_w)

        if isinstance(m, ROPModelV5_5):
            queries = m.query_embed.weight.unsqueeze(0).expand(images.shape[0], -1, -1)
            key_padding_mask = ~selected_mask
            decoded = m.decoder(queries, image_feats, key_padding_mask=key_padding_mask)
            img_vec = decoded.mean(dim=1)
            tab_vec = m.tabular_mlp(tabular_features)
            fused = torch.cat([img_vec, tab_vec], dim=-1)
            main_prob = m.output(fused)
        else:
            table_feats = m.tabular_mlp(tabular_features)
            queries = m.query_embed.weight.unsqueeze(0).expand(images.shape[0], -1, -1)
            queries = queries + table_feats.unsqueeze(1)
            key_padding_mask = ~selected_mask
            decoded = m.decoder(queries, image_feats, key_padding_mask=key_padding_mask)
            pooled = decoded.mean(dim=1)
            main_prob = m.output(pooled)

        return main_prob, selected, selected_mask, scores

    @torch.enable_grad()
    def generate(
        self,
        images: torch.Tensor,
        tabular_features: torch.Tensor,
        image_counts=None,
        image_mask=None,
        indices: torch.Tensor | None = None,
        selected_mask: torch.Tensor | None = None,
    ) -> tuple[np.ndarray, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
          heatmaps: (B, K, H, W)
          indices: (B, K)
          selected_mask: (B, K)
          main_prob: (B, 1)
        """
        self.model.eval()
        b, _, _, h, w = images.shape

        self._setup_hooks()
        self.model.zero_grad(set_to_none=True)

        main_prob, selected, sel_mask, scores = self._forward_main_prob(
            images, tabular_features, image_counts, image_mask
        )

        # Recover indices consistently with ST top-k
        image_mask_r = _resolve_image_mask(images, image_counts, image_mask)
        _, _, _, idx = straight_through_topk(
            images, scores, image_mask_r, top_k=self.model.top_k, tau=self.model.tau
        )
        if indices is not None:
            idx = indices
        if selected_mask is not None:
            sel_mask = selected_mask

        main_prob.sum().backward()

        if self.activations is None or self.gradients is None:
            self._remove_hooks()
            raise RuntimeError("RETFound Grad-CAM++ hooks did not capture tensors")

        # Activations only for valid selected frames (order of flat[selected_mask])
        acts_tok = self.activations
        grads_tok = self.gradients
        acts = self._tokens_to_maps(acts_tok)
        grads = self._tokens_to_maps(grads_tok)
        cam_valid = self._gradcampp(acts, grads)  # (num_valid, gh, gw)

        cam_valid = F.interpolate(
            cam_valid.unsqueeze(1),
            size=(h, w),
            mode="bilinear",
            align_corners=False,
        ).squeeze(1)

        k = idx.shape[1]
        flat_sel_mask = sel_mask.reshape(b * k)
        valid_pos = flat_sel_mask.nonzero(as_tuple=False).squeeze(1)

        cam_full = images.new_zeros(b * k, h, w)
        if valid_pos.numel() != cam_valid.shape[0]:
            # Fallback: assume encoder ran on all K (no masking skip)
            if cam_valid.shape[0] == b * k:
                cam_full = cam_valid
            else:
                self._remove_hooks()
                raise RuntimeError(
                    f"CAM valid count mismatch: hook={cam_valid.shape[0]} "
                    f"mask_valid={valid_pos.numel()} K={b * k}"
                )
        else:
            cam_full[valid_pos] = cam_valid

        cam_topk = cam_full.view(b, k, h, w)
        cam_topk = cam_topk * sel_mask.view(b, k, 1, 1).float()

        self._remove_hooks()
        self.model.zero_grad(set_to_none=True)

        cam_np = cam_topk.detach().cpu().numpy()
        for bi in range(b):
            for ki in range(k):
                cam_np[bi, ki] = normalize_cam(cam_np[bi, ki])
        return cam_np, idx, sel_mask, main_prob.detach()


def save_retfound_cams(
    images: torch.Tensor,
    indices: torch.Tensor,
    heatmaps: np.ndarray,
    sample_dir: Path,
    selected_mask: torch.Tensor | None = None,
    max_images: int | None = None,
    save_original: bool = False,
) -> dict[int, np.ndarray]:
    """Save RETFound CAM overlays for batch sample 0. Returns {slot_j: overlay}."""
    sample_dir = Path(sample_dir)
    sample_dir.mkdir(parents=True, exist_ok=True)

    assert images.shape[0] == 1
    k = indices.shape[1]
    keep = k if max_images is None or max_images <= 0 else min(max_images, k)

    overlays: dict[int, np.ndarray] = {}
    for j in range(keep):
        if selected_mask is not None and not bool(selected_mask[0, j].item()):
            continue
        src_idx = int(indices[0, j].item())
        orig = tensor_to_uint8_image(images[0, src_idx])
        overlay = overlay_heatmap_on_image(orig, heatmaps[0, j])
        if save_original:
            save_image(orig, sample_dir / f"original_topk{j}.png")
        save_image(overlay, sample_dir / f"retfound_cam_topk{j}.png")
        overlays[j] = overlay
    return overlays
