"""
v5 heatmap visualization: Scorer Grad-CAM (A) + RETFound Grad-CAM++ (B) + Decoder Attn (D).

Examples:
  # All methods for 3 val samples
  uv run python visual/heatmap_v5.py \\
    --config config_version_1.yaml \\
    --model_path weight_dir/models_v5_version_1_e20/best_model.pth \\
    --model v5 --image_encoder retfound \\
    --gpu 0 --use_denoise false --batch_size 1 \\
    --split val --num_samples 3 --method all

  # Only RETFound CAM
  uv run python visual/heatmap_v5.py ... --method retfound --max_images 8
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from cam_common import (  # noqa: E402
    DEFAULT_OUTPUT_DIR,
    build_v5_model,
    get_data_loader_v5,
    load_batch_by_index,
    load_v5_weights,
    load_yaml_config,
    make_panel,
    resolve_data_path,
    sample_dir_name,
    save_image,
    select_sample_indices,
    select_topk_bundle,
    tensor_to_uint8_image,
    unpack_batch,
)
from decoder_attn import compute_decoder_attention, save_decoder_attention  # noqa: E402
from retfound_cam import RETFoundGradCAMpp, save_retfound_cams  # noqa: E402
from scorer_cam import ScorerGradCAM, save_scorer_cams  # noqa: E402


def write_meta(
    path: Path,
    *,
    sample_idx: int,
    label: float,
    main_prob: float,
    mil_prob: float,
    indices: torch.Tensor,
    scores: torch.Tensor,
    selected_mask: torch.Tensor,
    dataset_idx: int | None = None,
) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"sample_idx: {sample_idx}\n")
        if dataset_idx is not None:
            f.write(f"dataset_idx: {dataset_idx}\n")
        f.write(f"label: {int(label)}\n")
        f.write(f"main_prob: {main_prob:.6f}\n")
        f.write(f"mil_prob: {mil_prob:.6f}\n")
        f.write(f"top_k: {indices.shape[1]}\n\n")
        f.write("topk_slot\tsrc_index\tvalid\tscorer_score\n")
        for j in range(indices.shape[1]):
            src = int(indices[0, j].item())
            valid = int(bool(selected_mask[0, j].item()))
            sc = float(scores[0, src].item())
            f.write(f"{j}\t{src}\t{valid}\t{sc:.6f}\n")


def run_visualization(args) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}, method={args.method}")

    config = load_yaml_config(args.config)
    model_cfg = config.get("model", {})
    top_k = int(model_cfg.get("top_k", 32))
    tabular_dim = int(model_cfg.get("tabular_feature_dim", 34))

    data_path = resolve_data_path(config, args.split, args.test_data, args.val_data)
    print(f"data: {data_path}")

    loader = get_data_loader_v5(
        data_path,
        config_path=args.config,
        batch_size=args.batch_size,
        use_denoise=args.use_denoise,
    )
    dataset = loader.dataset
    collate_fn = loader.collate_fn

    sample_indices = select_sample_indices(
        dataset,
        num_samples=args.num_samples,
        seed=args.seed,
        ensure_both_labels=True,
    )

    if args.model in ("v5", "v5.5") and args.image_encoder == "resnet34":
        print("v5 default encoder override: resnet34 -> retfound")
        args.image_encoder = "retfound"

    model = build_v5_model(
        model_version=args.model,
        image_encoder=args.image_encoder,
        top_k=top_k,
        tabular_feature_dim=tabular_dim,
        retfound_ckpt=args.retfound_ckpt,
        retfound_pretrained=args.retfound_pretrained,
        device=device,
    )
    print(f"load weights: {args.model_path} (top_k={top_k})")
    load_v5_weights(model, args.model_path, device)

    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    methods = (
        {"scorer", "retfound", "attn"}
        if args.method == "all"
        else {args.method}
    )

    scorer_cam = ScorerGradCAM(model) if "scorer" in methods else None
    retfound_cam = RETFoundGradCAMpp(model) if "retfound" in methods else None

    done = 0
    for dataset_idx in sample_indices:
        batch = load_batch_by_index(dataset, dataset_idx, collate_fn)
        images, tabular, labels, image_counts, image_mask = unpack_batch(batch)
        if images is None:
            print(f"skip dataset_idx={dataset_idx}: empty images")
            continue

        if images.shape[0] != 1:
            raise ValueError("heatmap_v5 requires batch_size=1")

        images = images.to(device)
        tabular = tabular.to(device)
        labels = labels.to(device)
        image_counts = image_counts.to(device)
        if image_mask is not None:
            image_mask = image_mask.to(device)

        selected, selected_mask, _soft_w, indices, scores, mil_prob, image_mask = (
            select_topk_bundle(model, images, image_counts, image_mask)
        )

        # Prediction for naming / meta
        with torch.no_grad():
            out = model(images, tabular, image_counts, image_mask=image_mask)
            main_prob = out[0] if isinstance(out, tuple) else out
        prob_val = float(main_prob.reshape(-1)[0].item())
        mil_val = float(mil_prob.reshape(-1)[0].item())
        label_val = float(labels.reshape(-1)[0].item())

        sample_dir = output_root / sample_dir_name(done, label_val, prob_val)
        sample_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"[{done}] dataset_idx={dataset_idx} label={int(label_val)} "
            f"prob={prob_val:.3f} K={indices.shape[1]} -> {sample_dir}"
        )

        write_meta(
            sample_dir / "meta.txt",
            sample_idx=done,
            label=label_val,
            main_prob=prob_val,
            mil_prob=mil_val,
            indices=indices,
            scores=scores,
            selected_mask=selected_mask,
            dataset_idx=dataset_idx,
        )

        scorer_overlays: dict[int, object] = {}
        retfound_overlays: dict[int, object] = {}
        originals: dict[int, object] = {}

        max_images = args.max_images
        keep = indices.shape[1]
        if max_images is not None and max_images > 0:
            keep = min(keep, max_images)

        # Precompute originals for kept slots
        for j in range(keep):
            if not bool(selected_mask[0, j].item()):
                continue
            src = int(indices[0, j].item())
            originals[j] = tensor_to_uint8_image(images[0, src])
            save_image(originals[j], sample_dir / f"original_topk{j}.png")

        if "scorer" in methods and scorer_cam is not None:
            print("  running Scorer Grad-CAM (A)...")
            heat_a = scorer_cam.generate(
                images, image_mask, indices, selected_mask=selected_mask
            )
            pairs = save_scorer_cams(
                images,
                indices,
                heat_a,
                sample_dir,
                selected_mask=selected_mask,
                max_images=max_images,
                save_original=False,
            )
            scorer_overlays = {j: ov for j, (_, ov) in pairs.items()}

        if "retfound" in methods and retfound_cam is not None:
            print("  running RETFound Grad-CAM++ (B)...")
            heat_b, idx_b, sel_b, _ = retfound_cam.generate(
                images,
                tabular,
                image_counts,
                image_mask,
                indices=indices,
                selected_mask=selected_mask,
            )
            retfound_overlays = save_retfound_cams(
                images,
                idx_b,
                heat_b,
                sample_dir,
                selected_mask=sel_b,
                max_images=max_images,
                save_original=False,
            )

        if "attn" in methods:
            print("  running Decoder Cross-Attention (D)...")
            attn_mat, _, _, _, _ = compute_decoder_attention(
                model, images, tabular, image_counts, image_mask
            )
            save_decoder_attention(
                attn_mat,
                sample_dir,
                selected_mask=selected_mask,
                max_images=max_images,
            )

        if args.method == "all":
            for j in originals:
                panel = make_panel(
                    originals[j],
                    scorer_overlays.get(j),
                    retfound_overlays.get(j),
                )
                save_image(panel, sample_dir / f"panel_topk{j}.png")

        done += 1

    print(f"Done. Visualized {done} sample(s) under {output_root}")


def parse_args():
    parser = argparse.ArgumentParser(description="v5 heatmap visualization (A+B+D)")
    parser.add_argument("--config", type=str, default="config_version_1.yaml")
    parser.add_argument(
        "--model_path",
        type=str,
        default="weight_dir/models_v5_version_1_e20/best_model.pth",
    )
    parser.add_argument(
        "--model", type=str, default="v5", choices=["v5", "v5.5"]
    )
    parser.add_argument("--image_encoder", type=str, default="retfound")
    parser.add_argument("--gpu", type=str, default="0")
    parser.add_argument(
        "--use_denoise",
        type=lambda x: str(x).lower() == "true",
        default=False,
    )
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--split", type=str, default="val", choices=["val", "test"])
    parser.add_argument("--test_data", type=str, default=None)
    parser.add_argument("--val_data", type=str, default=None)
    parser.add_argument("--num_samples", type=int, default=3)
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for stratified sample selection",
    )
    parser.add_argument(
        "--max_images",
        type=int,
        default=8,
        help="Max top-k frames to save per sample (<=0 means all)",
    )
    parser.add_argument(
        "--method",
        type=str,
        default="all",
        choices=["scorer", "retfound", "attn", "all"],
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(DEFAULT_OUTPUT_DIR),
    )
    parser.add_argument(
        "--retfound_ckpt",
        type=str,
        default="models/RETFound_mae_natureCFP.pth",
    )
    parser.add_argument(
        "--retfound_pretrained",
        type=lambda x: str(x).lower() == "true",
        default=False,
        help="Load MAE pretrained before checkpoint (default false; weights in ckpt)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.batch_size != 1:
        print("Warning: forcing batch_size=1 for Grad-CAM")
        args.batch_size = 1
    run_visualization(args)
