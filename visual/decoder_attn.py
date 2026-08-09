"""D: Decoder cross-attention visualization for v5 / v5.5."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from cam_common import unwrap_model
from model import ROPModelV5_5, _encode_images_masked, _resolve_image_mask, straight_through_topk


@torch.no_grad()
def compute_decoder_attention(
    model: nn.Module,
    images: torch.Tensor,
    tabular_features: torch.Tensor,
    image_counts=None,
    image_mask=None,
) -> tuple[np.ndarray, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Returns:
      attn_matrix: (num_queries, K) numpy
      indices: (B, K)
      selected_mask: (B, K)
      scores: (B, N)
      main_prob: (B, 1)
    """
    m = unwrap_model(model)
    m.eval()

    image_mask = _resolve_image_mask(images, image_counts, image_mask)
    scores, _ = m.scorer(images, image_mask)
    selected, selected_mask, soft_w, indices = straight_through_topk(
        images, scores, image_mask, top_k=m.top_k, tau=m.tau
    )

    image_feats = _encode_images_masked(m.image_encoder, selected, selected_mask)
    image_feats = m._apply_st_to_features(image_feats, soft_w)

    if isinstance(m, ROPModelV5_5):
        queries = m.query_embed.weight.unsqueeze(0).expand(images.shape[0], -1, -1)
    else:
        table_feats = m.tabular_mlp(tabular_features)
        queries = m.query_embed.weight.unsqueeze(0).expand(images.shape[0], -1, -1)
        queries = queries + table_feats.unsqueeze(1)

    key_padding_mask = ~selected_mask
    q = m.decoder.norm_q(queries)
    k = m.decoder.norm_kv(image_feats)
    _, attn_weights = m.decoder.attn(
        q,
        k,
        k,
        key_padding_mask=key_padding_mask,
        need_weights=True,
        average_attn_weights=True,
    )
    # attn_weights: (B, num_queries, K)
    attn_matrix = attn_weights[0].detach().cpu().numpy()

    # Also compute main_prob for meta
    attn_out, _ = m.decoder.attn(
        q, k, k, key_padding_mask=key_padding_mask, need_weights=False
    )
    decoded = queries + attn_out
    decoded = decoded + m.decoder.ffn(m.decoder.norm_ffn(decoded))

    if isinstance(m, ROPModelV5_5):
        img_vec = decoded.mean(dim=1)
        tab_vec = m.tabular_mlp(tabular_features)
        main_prob = m.output(torch.cat([img_vec, tab_vec], dim=-1))
    else:
        main_prob = m.output(decoded.mean(dim=1))

    return attn_matrix, indices, selected_mask, scores, main_prob


def save_decoder_attention(
    attn_matrix: np.ndarray,
    sample_dir: Path,
    selected_mask: torch.Tensor | None = None,
    max_images: int | None = None,
) -> dict[str, Path]:
    """
    Save bar chart, matrix heatmap, and weights txt for sample 0.

    attn_matrix: (num_queries, K)
    """
    sample_dir = Path(sample_dir)
    sample_dir.mkdir(parents=True, exist_ok=True)

    num_queries, k = attn_matrix.shape
    keep = k if max_images is None or max_images <= 0 else min(max_images, k)
    mat = attn_matrix[:, :keep]

    if selected_mask is not None:
        valid = selected_mask[0, :keep].detach().cpu().numpy().astype(bool)
        mat = mat.copy()
        mat[:, ~valid] = 0.0

    image_attn = mat.mean(axis=0)  # (keep,)

    # Bar chart
    fig, ax = plt.subplots(figsize=(max(8, keep * 0.35), 5))
    x = np.arange(keep)
    ax.bar(x, image_attn, color="steelblue", alpha=0.85)
    ax.set_xlabel("Top-k slot index")
    ax.set_ylabel("Mean attention weight")
    ax.set_title("Decoder Cross-Attention (mean over queries)")
    ax.set_xlim(-0.5, keep - 0.5)
    ax.grid(True, alpha=0.3)
    if keep <= 64:
        top_n = min(5, keep)
        top_idx = np.argsort(image_attn)[-top_n:]
        for ti in top_idx:
            ax.annotate(
                f"{ti}",
                xy=(ti, image_attn[ti]),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                fontsize=9,
                color="crimson",
                fontweight="bold",
            )
    plt.tight_layout()
    bar_path = sample_dir / "decoder_attn_bar.png"
    fig.savefig(bar_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Matrix
    fig, ax = plt.subplots(figsize=(max(8, keep * 0.4), max(4, num_queries * 0.4)))
    im = ax.imshow(mat, cmap="YlOrRd", aspect="auto")
    ax.set_xlabel("Top-k slot")
    ax.set_ylabel("Query")
    ax.set_title("Decoder Attention Matrix")
    ax.set_yticks(np.arange(num_queries))
    ax.set_yticklabels([f"Q{i}" for i in range(num_queries)])
    if keep <= 32:
        ax.set_xticks(np.arange(keep))
        ax.set_xticklabels([f"{i}" for i in range(keep)], fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    matrix_path = sample_dir / "decoder_attn_matrix.png"
    fig.savefig(matrix_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Weights txt
    weights_path = sample_dir / "decoder_attn_weights.txt"
    with open(weights_path, "w", encoding="utf-8") as f:
        f.write("Decoder Cross-Attention Weights\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"num_queries={num_queries}, K_shown={keep}\n\n")
        f.write("Mean attention per top-k slot:\n")
        for j, w in enumerate(image_attn):
            f.write(f"  topk{j}: {w:.6f}\n")
        f.write("\nFull matrix (query x topk):\n")
        for qi in range(num_queries):
            row = " ".join(f"{v:.4f}" for v in mat[qi])
            f.write(f"  Q{qi}: {row}\n")

    return {"bar": bar_path, "matrix": matrix_path, "weights": weights_path}
