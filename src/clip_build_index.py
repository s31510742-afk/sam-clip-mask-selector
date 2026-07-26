# Example usage (can be run from any working directory):
# python src\clip_build_index.py images\demo_fruits.jpg --mode raw_tree_refine

# -*- coding: utf-8 -*-
import os
import cv2
import csv
import time
import argparse
import numpy as np
from PIL import Image
from pathlib import Path

import torch
import open_clip


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_ROOT = PROJECT_ROOT / "results"
DEFAULT_CLIP_CHECKPOINT = PROJECT_ROOT / "weights" / "open_clip_pytorch_model.bin"

# =========================
# Arguments
# =========================
def parse_args():
    parser = argparse.ArgumentParser(
        description="Build CLIP image-feature index for SAM masks."
    )

    parser.add_argument(
        "image_path",
        help="Original image path, e.g. images\\demo_fruits.JPG"
    )

    parser.add_argument(
        "--mode",
        default="raw_tree_refine",
        help="Result-folder mode, e.g. raw_tree_refine"
    )

    parser.add_argument(
        "--run-name",
        default=None,
        help="Specify a folder name under results directly, e.g. demo_fruits_raw_tree_refine"
    )

    parser.add_argument(
        "--device",
        default="cpu",
        choices=["cpu", "cuda"],
        help="Device used for CLIP inference"
    )

    parser.add_argument(
        "--clip-checkpoint",
        default=str(DEFAULT_CLIP_CHECKPOINT),
        help="Local OpenCLIP checkpoint path, e.g. weights\\open_clip_pytorch_model.bin"
    )

    parser.add_argument(
        "--mask-scale",
        type=float,
        default=1.05,
        help="Bounding-box expansion ratio for the mask-only crop"
    )

    parser.add_argument(
        "--context-scale",
        type=float,
        default=1.25,
        help="Bounding-box expansion ratio for the highlighted-context crop"
    )

    parser.add_argument(
        "--dim-factor",
        type=float,
        default=0.25,
        help="Dimming factor for non-mask pixels in the highlighted-context crop"
    )

    parser.add_argument(
        "--debug",
        action="store_true",
        help="Save debug crops"
    )

    parser.add_argument(
        "--debug-max",
        type=int,
        default=80,
        help="Maximum number of debug crops to save"
    )

    return parser.parse_args()


# =========================
# Path helpers
# =========================
def get_run_name(image_path, mode, run_name):
    if run_name is not None:
        return run_name

    image_name = os.path.splitext(os.path.basename(image_path))[0]
    return f"{image_name}_{mode}"


def get_mask_dir(result_dir):
    highres_mask_dir = os.path.join(result_dir, "highres_masks")
    lowres_mask_dir = os.path.join(result_dir, "output_masks")

    if os.path.isdir(highres_mask_dir):
        return highres_mask_dir

    return lowres_mask_dir


# =========================
# Mask crop helpers
# =========================
def get_bbox_from_mask(mask_bool):
    ys, xs = np.where(mask_bool)

    if len(xs) == 0:
        return None

    x1 = int(xs.min())
    x2 = int(xs.max())
    y1 = int(ys.min())
    y2 = int(ys.max())

    return x1, y1, x2, y2


def expand_bbox(bbox, w, h, scale):
    x1, y1, x2, y2 = bbox

    bw = x2 - x1 + 1
    bh = y2 - y1 + 1

    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2

    new_w = bw * scale
    new_h = bh * scale

    nx1 = int(max(0, cx - new_w / 2))
    nx2 = int(min(w - 1, cx + new_w / 2))
    ny1 = int(max(0, cy - new_h / 2))
    ny2 = int(min(h - 1, cy + new_h / 2))

    return nx1, ny1, nx2, ny2


def make_mask_only_crop(image_bgr, mask_bool, scale):
    """
    Keep only pixels inside the mask; pixels outside the mask within the crop are set to black.
    Advantage: reduces influence from background objects.
    Limitation: fragmented masks may contain insufficient semantic context.
    """
    h, w = image_bgr.shape[:2]

    bbox = get_bbox_from_mask(mask_bool)
    if bbox is None:
        return None, None

    x1, y1, x2, y2 = expand_bbox(bbox, w, h, scale)

    crop = image_bgr[y1:y2 + 1, x1:x2 + 1].copy()
    crop_mask = mask_bool[y1:y2 + 1, x1:x2 + 1]

    masked_crop = np.zeros_like(crop)
    masked_crop[crop_mask] = crop[crop_mask]

    return masked_crop, (x1, y1, x2, y2)


def make_highlight_crop(image_bgr, mask_bool, scale, dim_factor):
    """
    Preserve bounding-box context while dimming non-mask regions.
    Provides context while emphasizing the target region more clearly than a plain bounding-box crop.
    """
    h, w = image_bgr.shape[:2]

    bbox = get_bbox_from_mask(mask_bool)
    if bbox is None:
        return None, None

    x1, y1, x2, y2 = expand_bbox(bbox, w, h, scale)

    crop = image_bgr[y1:y2 + 1, x1:x2 + 1].copy()
    crop_mask = mask_bool[y1:y2 + 1, x1:x2 + 1]

    highlighted = (crop.astype(np.float32) * dim_factor).astype(np.uint8)
    highlighted[crop_mask] = crop[crop_mask]

    return highlighted, (x1, y1, x2, y2)


# =========================
# CLIP helpers
# =========================
def load_clip_model(device, checkpoint_path):
    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA is unavailable. Falling back to CPU.")
        device = "cpu"

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"CLIP checkpoint not found: {checkpoint_path}\n"
            "Make sure open_clip_pytorch_model.bin is placed in the weights folder."
        )

    print(f"Loading OpenCLIP on {device} ...")
    print(f"Loading local CLIP checkpoint: {checkpoint_path}")

    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32",
        pretrained=None
    )

    tokenizer = open_clip.get_tokenizer("ViT-B-32")

    state_dict = torch.load(checkpoint_path, map_location="cpu")

    if "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]

    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()

    return model, preprocess, tokenizer, device


def encode_image_feature(model, preprocess, device, image_bgr):
    """
    Return a normalized CLIP image feature.
    """
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(image_rgb)

    image_tensor = preprocess(pil_img).unsqueeze(0).to(device)

    with torch.no_grad():
        feature = model.encode_image(image_tensor)
        feature = feature / feature.norm(dim=-1, keepdim=True)

    return feature[0].detach().cpu().numpy().astype(np.float32)


# =========================
# Main
# =========================
def main():
    total_start = time.perf_counter()
    args = parse_args()

    image_path_obj = Path(args.image_path)
    if not image_path_obj.is_absolute():
        image_path_obj = PROJECT_ROOT / image_path_obj
    image_path = str(image_path_obj.resolve())

    run_name = get_run_name(image_path, args.mode, args.run_name)
    result_dir = str(RESULTS_ROOT / run_name)
    mask_dir = get_mask_dir(result_dir)

    image_bgr = cv2.imread(image_path)
    if image_bgr is None:
        raise FileNotFoundError(f"Original image not found: {image_path}")

    h, w = image_bgr.shape[:2]

    if not os.path.isdir(mask_dir):
        raise FileNotFoundError(f"Mask directory not found: {mask_dir}")

    mask_files = sorted([
        f for f in os.listdir(mask_dir)
        if f.lower().endswith(".png") and f.startswith("mask_")
    ])

    if len(mask_files) == 0:
        raise FileNotFoundError(f"{mask_dir} No mask_*.png files were found")

    clip_index_dir = os.path.join(result_dir, "clip_index")
    debug_dir = os.path.join(clip_index_dir, "debug_crops")

    os.makedirs(clip_index_dir, exist_ok=True)

    if args.debug:
        os.makedirs(debug_dir, exist_ok=True)

    print("=" * 50)
    print("Build CLIP Index for SAM Masks")
    print(f"Input image: {image_path}")
    print(f"Result folder: {result_dir}")
    print(f"Mask folder: {mask_dir}")
    print(f"Number of masks: {len(mask_files)}")
    print(f"clip_index folder: {clip_index_dir}")
    print("=" * 50)

    clip_start = time.perf_counter()
    model, preprocess, tokenizer, device = load_clip_model(
        args.device,
        args.clip_checkpoint
    )
    clip_load_time = time.perf_counter() - clip_start
    print(f"CLIP loading time: {clip_load_time:.2f} seconds")

    mask_ids = []
    valid_mask_files = []
    areas = []
    bboxes = []

    mask_only_features = []
    highlight_features = []

    build_start = time.perf_counter()

    for idx, mf in enumerate(mask_files):
        mask_path = os.path.join(mask_dir, mf)
        mask_gray = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        if mask_gray is None:
            continue

        if mask_gray.shape[:2] != (h, w):
            mask_gray = cv2.resize(
                mask_gray,
                (w, h),
                interpolation=cv2.INTER_NEAREST
            )

        mask_bool = mask_gray > 0
        area = int(mask_bool.sum())

        if area == 0:
            continue

        mask_crop, bbox = make_mask_only_crop(
            image_bgr,
            mask_bool,
            scale=args.mask_scale
        )

        highlight_crop, _ = make_highlight_crop(
            image_bgr,
            mask_bool,
            scale=args.context_scale,
            dim_factor=args.dim_factor
        )

        if mask_crop is None or highlight_crop is None or bbox is None:
            continue

        mask_feature = encode_image_feature(
            model,
            preprocess,
            device,
            mask_crop
        )

        highlight_feature = encode_image_feature(
            model,
            preprocess,
            device,
            highlight_crop
        )

        mask_id = int(os.path.splitext(mf)[0].replace("mask_", ""))

        mask_ids.append(mask_id)
        valid_mask_files.append(mf)
        areas.append(area)
        bboxes.append(bbox)

        mask_only_features.append(mask_feature)
        highlight_features.append(highlight_feature)

        if args.debug and len(mask_ids) <= args.debug_max:
            debug_mask_path = os.path.join(
                debug_dir,
                f"mask_{mask_id:03d}_mask_only.jpg"
            )
            debug_highlight_path = os.path.join(
                debug_dir,
                f"mask_{mask_id:03d}_highlight.jpg"
            )
            cv2.imwrite(debug_mask_path, mask_crop)
            cv2.imwrite(debug_highlight_path, highlight_crop)

        done = idx + 1
        elapsed = time.perf_counter() - build_start
        avg = elapsed / done
        eta = avg * (len(mask_files) - done)

        print(
            f"[{done}/{len(mask_files)}] {mf} | "
            f"area={area}, ETA={eta:.1f}s"
        )

    if len(mask_ids) == 0:
        raise RuntimeError("No mask features were created successfully.")

    mask_ids_np = np.array(mask_ids, dtype=np.int32)
    areas_np = np.array(areas, dtype=np.int32)
    bboxes_np = np.array(bboxes, dtype=np.int32)
    mask_files_np = np.array(valid_mask_files)

    mask_only_features_np = np.stack(mask_only_features, axis=0).astype(np.float32)
    highlight_features_np = np.stack(highlight_features, axis=0).astype(np.float32)

    npz_path = os.path.join(clip_index_dir, "mask_clip_features.npz")
    csv_path = os.path.join(clip_index_dir, "mask_clip_index.csv")

    np.savez_compressed(
        npz_path,
        mask_ids=mask_ids_np,
        mask_files=mask_files_np,
        areas=areas_np,
        bboxes=bboxes_np,
        mask_only_features=mask_only_features_np,
        highlight_features=highlight_features_np,
        image_path=np.array([image_path]),
        run_name=np.array([run_name]),
    )

    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            "mask_id",
            "mask_file",
            "area",
            "bbox_x1",
            "bbox_y1",
            "bbox_x2",
            "bbox_y2",
        ])

        for mask_id, mf, area, bbox in zip(mask_ids, valid_mask_files, areas, bboxes):
            x1, y1, x2, y2 = bbox

            writer.writerow([
                mask_id,
                mf,
                area,
                x1,
                y1,
                x2,
                y2,
            ])

    build_time = time.perf_counter() - build_start
    total_time = time.perf_counter() - total_start

    print("=" * 50)
    print(f"Successfully indexed masks with CLIP: {len(mask_ids)}")
    print(f"Saved features: {npz_path}")
    print(f"Saved index CSV: {csv_path}")

    if args.debug:
        print(f"Saved debug crops: {debug_dir}")

    print(f"CLIP loading time: {clip_load_time:.2f} seconds")
    print(f"Feature indexing time: {build_time:.2f} seconds")
    print(f"Total execution time: {total_time:.2f} seconds")
    print("=" * 50)


if __name__ == "__main__":
    main()
