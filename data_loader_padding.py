"""
Padding-aware dataloader for variable-length fundus image lists.

For v5/v5.5 with ST top-k scorers, keep all frames (max_images=None) so the
lightweight scorer can rank every image; RETFound only sees top-k inside the model.

Returns:
  images: (B, max_n, 3, H, W) zero-padded
  tabular_features: (B, F)
  labels: (B,)
  image_counts: (B,) int
  image_mask: (B, max_n) bool, True = valid image
"""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader

from data_loader import ROPDataset


def _subsample_images(img: torch.Tensor, max_images: int | None) -> torch.Tensor:
    """Optionally cap frames (legacy). Prefer None when using model-side ST top-k."""
    if max_images is None or img.shape[0] <= max_images:
        return img
    idx = torch.randperm(img.shape[0])[:max_images]
    return img[idx]


def collate_fn_padding(batch, max_images: int | None = None):
    """Pad image lists to the max length in the batch and build a validity mask."""
    images_list, tabular_features_list, labels_list, image_counts_list = zip(*batch)

    valid_samples = []
    for img, tab, lbl, count in zip(
        images_list, tabular_features_list, labels_list, image_counts_list
    ):
        if not isinstance(img, torch.Tensor) or img.numel() == 0:
            continue
        img = _subsample_images(img, max_images)
        valid_samples.append((img, tab, lbl, torch.tensor(img.shape[0])))

    if not valid_samples:
        return None, None, None, None, None

    images_list, tabular_features_list, labels_list, image_counts_list = zip(
        *valid_samples
    )

    max_n = max(img.shape[0] for img in images_list)
    c, h, w = images_list[0].shape[1:]

    padded_images = []
    masks = []
    for img in images_list:
        n = img.shape[0]
        if n < max_n:
            pad = torch.zeros((max_n - n, c, h, w), dtype=img.dtype)
            img = torch.cat([img, pad], dim=0)
        padded_images.append(img)
        mask = torch.zeros(max_n, dtype=torch.bool)
        mask[:n] = True
        masks.append(mask)

    return (
        torch.stack(padded_images),
        torch.stack(tabular_features_list),
        torch.stack(labels_list),
        torch.stack(image_counts_list),
        torch.stack(masks),
    )


def get_data_loader(
    data_file,
    config,
    batch_size=32,
    shuffle=True,
    use_denoise=False,
    only_table: bool = False,
    num_workers: int = 0,
    max_images: int | None = None,
):
    """
    Build a DataLoader that returns image_mask for padded batches.

    max_images=None keeps all frames (recommended for v5 ST top-k).
    Set max_images to an int only if you need a hard CPU/RAM cap.
    """
    dataset = ROPDataset(
        data_file, config, use_denoise=use_denoise, only_table=only_table
    )
    if only_table:
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
        )

    def _collate(batch):
        return collate_fn_padding(batch, max_images=max_images)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=_collate,
        num_workers=num_workers,
    )
