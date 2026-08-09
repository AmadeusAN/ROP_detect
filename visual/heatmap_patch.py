"""
Doctor patch set visualization for raw_dataset/ROP_visual.

Parses list.xlsx (珠江 / 省妇幼 / 省医 sections), maps tabular columns to the
same 34 unified features as training, runs v5 Grad-CAM A+B+D, writes to
output/visual/heatmap_patch/.

Example:
  uv run python visual/heatmap_patch.py \\
    --config config_version_1.yaml \\
    --model_path weight_dir/models_v5_version_1_e20/best_model.pth \\
    --model v5 --image_encoder retfound \\
    --gpu 1 --method all
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import openpyxl
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from cam_common import (  # noqa: E402
    build_v5_model,
    load_v5_weights,
    load_yaml_config,
    make_panel,
    save_image,
    select_topk_bundle,
    tensor_to_uint8_image,
)
from data_loader_padding import collate_fn_padding  # noqa: E402
from decoder_attn import compute_decoder_attention, save_decoder_attention  # noqa: E402
from retfound_cam import RETFoundGradCAMpp, save_retfound_cams  # noqa: E402
from scorer_cam import ScorerGradCAM, save_scorer_cams  # noqa: E402

DEFAULT_DATA_DIR = PROJECT_ROOT / "raw_dataset" / "ROP_visual"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "output" / "visual" / "heatmap_patch"
DEFAULT_TRAIN_JSON = PROJECT_ROOT / "processed_dataset" / "combined" / "train_data.json"

# Must match insertion order in data_processing.DataProcessor.extract_tabular_features
FEATURE_KEYS = [
    "性别",
    "出生体重",
    "出生胎龄",
    "阿氏评分1min",
    "阿氏评分5min",
    "小于胎龄",
    "宫内窘迫",
    "出生窒息",
    "新生儿呼吸窘迫综合症",
    "支气管肺发育不良",
    "非创伤性新生儿脑室内出血",
    "败血症",
    "缺血缺氧性脑病",
    "新生儿肺炎",
    "坏死性小肠结肠炎",
    "动脉导管未闭",
    "病理性黄疸",
    "母亲年龄",
    "剖宫产术新生儿",
    "多胎妊娠",
    "试管婴儿IVF-ET",
    "妊娠期高血压",
    "妊娠期糖尿病",
    "宫内感染",
    "糖皮质激素治疗",
    "白细胞计数",
    "红细胞计数",
    "血红蛋白量",
    "血细胞压积",
    "血小板计数",
    "中性粒细胞计数",
    "淋巴细胞计数",
    "单核细胞计数",
    "总胆红素",
]

CONTINUOUS_INDICES = [1, 2, 3, 4, 17, 25, 26, 27, 28, 29, 30, 31, 32, 33]

SECTION_MARKERS = {"珠江": "zjh", "省妇幼": "sfy", "省医": "gdph"}


def safe_float(value, default: float = 0.0) -> float:
    if value is None:
        return default
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    s = str(value).strip()
    if not s or s.lower() in {"nan", "none", "null", "否"}:
        return default
    cleaned = "".join(c for c in s if c.isdigit() or c in ".-")
    if not cleaned or cleaned in {".", "-", "-."}:
        return default
    try:
        return float(cleaned)
    except ValueError:
        return default


def row_to_dict(headers: list, values: tuple) -> dict:
    out = {}
    for h, v in zip(headers, values):
        if h is None:
            continue
        key = str(h).strip()
        if not key:
            continue
        # Keep first occurrence when duplicate headers (SFY has 胎龄（去尾） twice)
        if key not in out:
            out[key] = v
    return out


def extract_features_gdph_like(item: dict) -> dict[str, float]:
    """珠江 / 省医: GDPH-style columns (already stripped)."""
    g = item.get
    return {
        "性别": safe_float(g("性别（0=男，1=女）")),
        "出生体重": safe_float(g("出生体重（g）")),
        "出生胎龄": safe_float(g("出生胎龄（周）")),
        "阿氏评分1min": safe_float(g("阿氏评分 1min")),
        "阿氏评分5min": safe_float(g("阿氏评分 5min")),
        "小于胎龄": safe_float(g("小于胎龄")),
        "宫内窘迫": safe_float(g("宫内窘迫")),
        "出生窒息": safe_float(g("出生窒息")),
        "新生儿呼吸窘迫综合症": safe_float(g("新生儿呼吸窘迫综合症")),
        "支气管肺发育不良": safe_float(g("支气管肺发育不良")),
        "非创伤性新生儿脑室内出血": safe_float(g("非创伤性新生儿脑室内出血")),
        "败血症": safe_float(g("败血症")),
        "缺血缺氧性脑病": safe_float(g("缺血缺氧性脑病")),
        "新生儿肺炎": safe_float(g("新生儿肺炎")),
        "坏死性小肠结肠炎": safe_float(g("坏死性小肠结肠炎")),
        "动脉导管未闭": safe_float(g("动脉导管未闭")),
        "病理性黄疸": safe_float(g("病理性黄疸")),
        "母亲年龄": safe_float(g("母亲年龄")),
        "剖宫产术新生儿": safe_float(g("剖宫产术新生儿")),
        "多胎妊娠": safe_float(g("多胎妊娠")),
        "试管婴儿IVF-ET": safe_float(g("试管婴儿IVF-ET")),
        "妊娠期高血压": safe_float(g("妊娠期高血压")),
        "妊娠期糖尿病": safe_float(g("妊娠期糖尿病")),
        "宫内感染": safe_float(g("宫内感染")),
        "糖皮质激素治疗": safe_float(g("糖皮质激素治疗")),
        "白细胞计数": safe_float(g("白细胞计数G/L")),
        "红细胞计数": safe_float(g("红细胞计数T/L")),
        "血红蛋白量": safe_float(g("血红蛋白量G/L")),
        "血细胞压积": safe_float(g("血细胞压积HCT")),
        "血小板计数": safe_float(g("血小板计数G/L")),
        "中性粒细胞计数": safe_float(g("中性粒细胞计数G/L")),
        "淋巴细胞计数": safe_float(g("淋巴细胞计数G/L")),
        "单核细胞计数": safe_float(g("单核细胞计数G/L")),
        "总胆红素": safe_float(g("总胆红素umol/L")),
    }


def extract_features_sfy(item: dict) -> dict[str, float]:
    """省妇幼: SFY-style columns; invert SEX to unified 0=男,1=女."""
    g = item.get
    sex_raw = safe_float(g("SEX（女0男1）"), default=-1.0)
    if sex_raw in (0.0, 1.0):
        sex = 1.0 - sex_raw  # SFY 女0男1 -> 统一 男0女1
    else:
        sex = 0.0 if str(g("性别", "")).strip() == "男" else 1.0

    ga = safe_float(g("胎龄（去尾）"))
    if ga == 0.0:
        ga = safe_float(g("出生胎龄"))

    hct = safe_float(g("红细胞比容", g("血细胞压积", 0)))
    # SFY often stores percent (e.g. 31.6); GDPH train uses fraction
    if hct > 1.0:
        hct = hct / 100.0

    return {
        "性别": sex,
        "出生体重": safe_float(g("出生体重(g)", g("出生体重"))),
        "出生胎龄": ga,
        "阿氏评分1min": safe_float(g("阿氏评分1M")),
        "阿氏评分5min": safe_float(g("阿氏评分5M")),
        "小于胎龄": safe_float(g("小于胎龄")),
        "宫内窘迫": safe_float(g("宫内窘迫")),
        "出生窒息": safe_float(g("窒息")),
        "新生儿呼吸窘迫综合症": safe_float(g("新生儿呼吸窘迫综合征")),
        "支气管肺发育不良": safe_float(g("支气管肺发育不良")),
        "非创伤性新生儿脑室内出血": safe_float(
            g("非创伤性脑室内出血", g("非创伤性新生儿脑室内出血"))
        ),
        "败血症": safe_float(g("败血症")),
        "缺血缺氧性脑病": safe_float(g("缺血缺氧性脑病")),
        "新生儿肺炎": safe_float(g("肺炎")),
        "坏死性小肠结肠炎": safe_float(g("坏死性小肠结肠炎")),
        "动脉导管未闭": safe_float(g("动脉导管未闭")),
        "病理性黄疸": safe_float(g("病理性黄疸")),
        "母亲年龄": safe_float(g("母亲年龄")),
        "剖宫产术新生儿": safe_float(g("剖宫产")),
        "多胎妊娠": safe_float(g("多胎")),
        "试管婴儿IVF-ET": safe_float(g("试管")),
        "妊娠期高血压": safe_float(g("妊娠期高血压")),
        "妊娠期糖尿病": safe_float(g("妊娠期糖尿病")),
        "宫内感染": safe_float(g("感染")),
        "糖皮质激素治疗": safe_float(g("糖皮质激素治疗")),
        "白细胞计数": safe_float(g("白细胞计数")),
        "红细胞计数": safe_float(g("红细胞计数")),
        "血红蛋白量": safe_float(g("血红蛋白")),
        "血细胞压积": hct,
        "血小板计数": safe_float(g("血小板")),
        "中性粒细胞计数": safe_float(g("中性粒细胞计数")),
        "淋巴细胞计数": safe_float(g("淋巴细胞计数")),
        "单核细胞计数": safe_float(g("单核细胞计数")),
        "总胆红素": safe_float(g("总胆红素")),
    }


def map_label_gdph_like(item: dict) -> int | None:
    if "ROP" in item and item["ROP"] is not None:
        return int(safe_float(item["ROP"]))
    if "有无ROP" in item and item["有无ROP"] is not None:
        return int(safe_float(item["有无ROP"]))
    return None


def map_label_sfy(item: dict) -> int | None:
    if "有无rop" in item and item["有无rop"] is not None:
        return int(safe_float(item["有无rop"]))
    if "ROP" in item and item["ROP"] is not None:
        return int(safe_float(item["ROP"]))
    return None


def parse_list_xlsx(xlsx_path: Path) -> list[dict]:
    """Parse multi-section list.xlsx into patient records."""
    wb = openpyxl.load_workbook(xlsx_path, data_only=True)
    ws = wb.active
    rows = [tuple(r) for r in ws.iter_rows(values_only=True)]

    patients: list[dict] = []
    i = 0
    while i < len(rows):
        first = rows[i][0]
        marker = str(first).strip() if first is not None else ""
        if marker not in SECTION_MARKERS:
            i += 1
            continue

        hospital = SECTION_MARKERS[marker]
        if i + 1 >= len(rows):
            break
        headers = list(rows[i + 1])
        i += 2
        while i < len(rows):
            first = rows[i][0]
            nxt = str(first).strip() if first is not None else ""
            if nxt in SECTION_MARKERS:
                break
            if first is None or (isinstance(first, str) and not first.strip()):
                i += 1
                continue

            item = row_to_dict(headers, rows[i])
            if hospital == "sfy":
                features = extract_features_sfy(item)
                label = map_label_sfy(item)
                patient_id = str(item.get("住院号", "")).strip()
                name = str(item.get("NAME", "") or "").strip()
            else:
                features = extract_features_gdph_like(item)
                label = map_label_gdph_like(item)
                if hospital == "gdph":
                    patient_id = str(item.get("住院号", "")).strip()
                    name = str(item.get("姓名", "") or "").strip()
                else:
                    # 珠江: header is ID号
                    patient_id = str(item.get("ID号", "") or first).strip()
                    name = ""

            patient_id = re.sub(r"\.0$", "", patient_id)

            if not patient_id or label is None:
                print(f"skip row hospital={hospital} id={patient_id!r} label={label}")
                i += 1
                continue

            # Ordered features for JSON / tensor
            ordered = {k: float(features.get(k, 0.0)) for k in FEATURE_KEYS}
            patients.append(
                {
                    "hospital": hospital,
                    "patient_id": patient_id,
                    "name": name,
                    "label": int(label),
                    "tabular_features": ordered,
                    "raw": {k: item.get(k) for k in item},
                }
            )
            i += 1

    return patients


def list_image_files(data_dir: Path) -> list[Path]:
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    files = []
    for p in sorted(data_dir.iterdir()):
        if not p.is_file():
            continue
        # Handle double extensions like .png.png / .jpg.jpg
        name = p.name.lower()
        if any(name.endswith(e) or name.endswith(e + e) for e in exts):
            if p.suffix.lower() in exts or p.name.lower().endswith((".png.png", ".jpg.jpg")):
                files.append(p)
    return files


def match_images_to_patients(
    patients: list[dict], image_files: list[Path]
) -> list[dict]:
    """Attach image paths by patient_id substring in filename."""
    # Sort IDs longest-first to avoid short ID partial matches
    ids = sorted({p["patient_id"] for p in patients}, key=len, reverse=True)
    id_to_images: dict[str, list[Path]] = {pid: [] for pid in ids}

    for img in image_files:
        fname = img.name
        matched = None
        for pid in ids:
            if pid and pid in fname:
                matched = pid
                break
        if matched is None:
            print(f"warning: no patient match for image {img.name}")
            continue
        id_to_images[matched].append(img)

    samples = []
    for p in patients:
        paths = id_to_images.get(p["patient_id"], [])
        if not paths:
            print(f"warning: no images for patient {p['patient_id']} ({p['hospital']})")
            continue
        samples.append(
            {
                **p,
                "image_paths": [str(x.resolve()) for x in paths],
            }
        )
    return samples


def compute_train_norm_stats(train_json: Path) -> tuple[torch.Tensor, torch.Tensor]:
    with open(train_json, "r", encoding="utf-8") as f:
        data = json.load(f)
    rows = []
    for item in data:
        feats = item["tabular_features"]
        vec = [float(feats[k]) for k in FEATURE_KEYS]
        rows.append([vec[i] for i in CONTINUOUS_INDICES])
    t = torch.tensor(rows, dtype=torch.float32)
    mean = t.mean(dim=0)
    std = t.std(dim=0).clamp(min=1e-6)
    return mean, std


class PatchImageDataset(Dataset):
    """Load patient bags from explicit image file lists (not directories)."""

    def __init__(
        self,
        samples: list[dict],
        mean: torch.Tensor,
        std: torch.Tensor,
        use_denoise: bool = False,
    ):
        self.samples = samples
        self.mean = mean
        self.std = std
        if use_denoise:
            self.transform = transforms.Compose(
                [
                    transforms.Resize((224, 224)),
                    transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
                    transforms.ToTensor(),
                    transforms.Normalize(
                        mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                    ),
                ]
            )
        else:
            self.transform = transforms.Compose(
                [
                    transforms.Resize((224, 224)),
                    transforms.ToTensor(),
                    transforms.Normalize(
                        mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                    ),
                ]
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        images = []
        for path in item["image_paths"]:
            try:
                img = Image.open(path).convert("RGB")
                images.append(self.transform(img))
            except Exception as e:
                print(f"load fail {path}: {e}")
        if not images:
            return (
                torch.tensor([]),
                torch.tensor([]),
                torch.tensor(item["label"], dtype=torch.float32),
                torch.tensor(0),
            )

        images_t = torch.stack(images)
        tab = torch.tensor(
            [float(item["tabular_features"][k]) for k in FEATURE_KEYS],
            dtype=torch.float32,
        )
        for i, feat_idx in enumerate(CONTINUOUS_INDICES):
            tab[feat_idx] = (tab[feat_idx] - self.mean[i]) / self.std[i]
        label = torch.tensor(item["label"], dtype=torch.float32)
        return images_t, tab, label, torch.tensor(len(images))


def build_patch_samples(data_dir: Path) -> list[dict]:
    xlsx = data_dir / "list.xlsx"
    if not xlsx.is_file():
        raise FileNotFoundError(f"missing {xlsx}")
    patients = parse_list_xlsx(xlsx)
    print(f"parsed {len(patients)} patients from list.xlsx")
    for p in patients:
        print(
            f"  [{p['hospital']}] id={p['patient_id']} "
            f"label={p['label']} name={p['name']!r}"
        )
    images = list_image_files(data_dir)
    print(f"found {len(images)} images")
    samples = match_images_to_patients(patients, images)
    print(f"matched {len(samples)} samples with images")
    for s in samples:
        print(f"  id={s['patient_id']} n_img={len(s['image_paths'])}")
    return samples


def write_meta(
    path: Path,
    *,
    sample_idx: int,
    sample: dict,
    main_prob: float,
    mil_prob: float,
    indices: torch.Tensor,
    scores: torch.Tensor,
    selected_mask: torch.Tensor,
) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"sample_idx: {sample_idx}\n")
        f.write(f"hospital: {sample['hospital']}\n")
        f.write(f"patient_id: {sample['patient_id']}\n")
        f.write(f"name: {sample.get('name', '')}\n")
        f.write(f"label: {sample['label']}\n")
        f.write(f"main_prob: {main_prob:.6f}\n")
        f.write(f"mil_prob: {mil_prob:.6f}\n")
        f.write(f"n_images: {len(sample['image_paths'])}\n")
        f.write("image_paths:\n")
        for p in sample["image_paths"]:
            f.write(f"  - {p}\n")
        f.write(f"\ntop_k: {indices.shape[1]}\n")
        f.write("topk_slot\tsrc_index\tvalid\tscorer_score\n")
        for j in range(indices.shape[1]):
            src = int(indices[0, j].item())
            valid = int(bool(selected_mask[0, j].item()))
            sc = float(scores[0, src].item())
            f.write(f"{j}\t{src}\t{valid}\t{sc:.6f}\n")


def run(args) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}, method={args.method}")

    data_dir = Path(args.data_dir)
    samples = build_patch_samples(data_dir)
    if not samples:
        raise RuntimeError("no matched samples to visualize")

    # Optional dump of prepared JSON for inspection
    if args.save_json:
        out_json = Path(args.save_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        dump = [
            {
                "hospital": s["hospital"],
                "patient_id": s["patient_id"],
                "name": s.get("name", ""),
                "label": s["label"],
                "tabular_features": s["tabular_features"],
                "image_paths": s["image_paths"],
            }
            for s in samples
        ]
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(dump, f, ensure_ascii=False, indent=2)
        print(f"saved prepared json: {out_json}")

    mean, std = compute_train_norm_stats(Path(args.train_json))
    dataset = PatchImageDataset(samples, mean, std, use_denoise=args.use_denoise)

    config = load_yaml_config(args.config)
    model_cfg = config.get("model", {})
    top_k = int(model_cfg.get("top_k", 32))
    tabular_dim = int(model_cfg.get("tabular_feature_dim", 34))
    assert tabular_dim == len(FEATURE_KEYS)

    if args.model in ("v5", "v5.5") and args.image_encoder == "resnet34":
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

    for done, sample in enumerate(samples):
        batch = collate_fn_padding([dataset[done]], max_images=None)
        images, tabular, labels, image_counts, image_mask = batch
        if images is None or images.numel() == 0:
            print(f"skip empty sample {sample['patient_id']}")
            continue

        images = images.to(device)
        tabular = tabular.to(device)
        labels = labels.to(device)
        image_counts = image_counts.to(device)
        image_mask = image_mask.to(device)

        _sel, selected_mask, _sw, indices, scores, mil_prob, image_mask = (
            select_topk_bundle(model, images, image_counts, image_mask)
        )

        with torch.no_grad():
            out = model(images, tabular, image_counts, image_mask=image_mask)
            main_prob = out[0] if isinstance(out, tuple) else out
        prob_val = float(main_prob.reshape(-1)[0].item())
        mil_val = float(mil_prob.reshape(-1)[0].item())
        label_val = float(labels.reshape(-1)[0].item())

        dirname = (
            f"sample{done}_{sample['hospital']}_{sample['patient_id']}"
            f"_label{int(label_val)}_prob{prob_val:.3f}"
        )
        sample_dir = output_root / dirname
        sample_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"[{done}] {sample['hospital']} {sample['patient_id']} "
            f"label={int(label_val)} prob={prob_val:.3f} "
            f"n_img={images.shape[1]} -> {sample_dir}"
        )

        write_meta(
            sample_dir / "meta.txt",
            sample_idx=done,
            sample=sample,
            main_prob=prob_val,
            mil_prob=mil_val,
            indices=indices,
            scores=scores,
            selected_mask=selected_mask,
        )

        max_images = args.max_images
        keep = indices.shape[1]
        if max_images is not None and max_images > 0:
            keep = min(keep, max_images)

        originals: dict[int, object] = {}
        scorer_overlays: dict[int, object] = {}
        retfound_overlays: dict[int, object] = {}

        for j in range(keep):
            if not bool(selected_mask[0, j].item()):
                continue
            src = int(indices[0, j].item())
            originals[j] = tensor_to_uint8_image(images[0, src])
            save_image(originals[j], sample_dir / f"original_topk{j}.png")

        if "scorer" in methods and scorer_cam is not None:
            print("  Scorer Grad-CAM...")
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
            print("  RETFound Grad-CAM++...")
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
            print("  Decoder Cross-Attention...")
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

    print(f"Done. Output: {output_root}")


def parse_args():
    p = argparse.ArgumentParser(description="v5 heatmap for ROP_visual doctor patch")
    p.add_argument("--config", type=str, default="config_version_1.yaml")
    p.add_argument(
        "--model_path",
        type=str,
        default="weight_dir/models_v5_version_1_e20/best_model.pth",
    )
    p.add_argument("--model", type=str, default="v5", choices=["v5", "v5.5"])
    p.add_argument("--image_encoder", type=str, default="retfound")
    p.add_argument("--gpu", type=str, default="1")
    p.add_argument(
        "--use_denoise",
        type=lambda x: str(x).lower() == "true",
        default=False,
    )
    p.add_argument("--data_dir", type=str, default=str(DEFAULT_DATA_DIR))
    p.add_argument("--output_dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    p.add_argument("--train_json", type=str, default=str(DEFAULT_TRAIN_JSON))
    p.add_argument(
        "--save_json",
        type=str,
        default="processed_dataset/rop_visual/dataset.json",
        help="Dump prepared samples JSON (empty string to skip)",
    )
    p.add_argument("--max_images", type=int, default=8)
    p.add_argument(
        "--method",
        type=str,
        default="all",
        choices=["scorer", "retfound", "attn", "all"],
    )
    p.add_argument(
        "--retfound_ckpt",
        type=str,
        default="models/RETFound_mae_natureCFP.pth",
    )
    p.add_argument(
        "--retfound_pretrained",
        type=lambda x: str(x).lower() == "true",
        default=False,
    )
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.save_json == "":
        args.save_json = None
    run(args)
