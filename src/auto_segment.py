# Example usage (can be run from any working directory):
# python src\auto_segment.py images\demo_fruits.jpg --mode raw --post-process

# -*- coding: utf-8 -*-
import cv2
import matplotlib.pyplot as plt
import argparse
import os
import time
import numpy as np
from pathlib import Path

from segment_anything import sam_model_registry, SamAutomaticMaskGenerator

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SAM_CHECKPOINT = PROJECT_ROOT / "weights" / "sam_vit_b_01ec64.pth"
RESULTS_ROOT = PROJECT_ROOT / "results"

# =========================
# Argument settings
# =========================
def parse_args():
    parser = argparse.ArgumentParser(
        description="Use SAM to automatically generate low-res and high-res masks."
    )

    parser.add_argument(
        "image_path",
        help="Input image path, e.g. images\\demo_com.jpg"
    )

    parser.add_argument(
        "--mode",
        choices=["simple", "simple_plus", "simple_plus2", "complex", 'raw'],
        default="simple_plus",
        help="simple_plus: balanced speed and detail; complex: more small objects but slower; simple: fastest with lower quality. Default: simple_plus."
    )

    parser.add_argument(
        "--checkpoint",
        default=str(DEFAULT_SAM_CHECKPOINT),
        help="SAM checkpoint path. Default: sam_vit_b_01ec64.pth"
    )

    parser.add_argument(
        "--model-type",
        default="vit_b",
        choices=["vit_b", "vit_l", "vit_h"],
        help="SAM model type. Default: vit_b"
    )

    parser.add_argument(
        "--device",
        default="cpu",
        choices=["cpu", "cuda"],
        help="Inference device. Use cpu when no GPU is available. Default: cpu"
    )

    parser.add_argument(
        "--max-size",
        type=int,
        default=512,
        help="Maximum image side length before SAM inference. Use 0 to disable resizing. Default: 512"
    )
    
    parser.add_argument(
        "--post-process",
        action="store_true",
        help="Enable mask post-processing to reduce highly redundant masks and remove small enclosed fragments"
)
    
    return parser.parse_args()


args = parse_args()

image_path_obj = Path(args.image_path)
if not image_path_obj.is_absolute():
    image_path_obj = PROJECT_ROOT / image_path_obj
image_path = str(image_path_obj.resolve())
image_name = image_path_obj.stem
postfix = "_tree_refine" if args.post_process else ""
run_name = f"{image_name}_{args.mode}{postfix}"
max_size = None if args.max_size == 0 else args.max_size

print(f"Input image: {image_path}")
print(f"SAM mode: {args.mode}")
print(f"Checkpoint: {args.checkpoint}")
print(f"Model type: {args.model_type}")
print(f"Device: {args.device}")
print(f"Max size: {max_size if max_size is not None else 'no resizing'}")
print(f"Result folder name: {run_name}")

result_dir = str(RESULTS_ROOT / run_name)
lowres_mask_dir = os.path.join(result_dir, "output_masks")
highres_mask_dir = os.path.join(result_dir, "highres_masks")
os.makedirs(lowres_mask_dir, exist_ok=True)
os.makedirs(highres_mask_dir, exist_ok=True)

total_start = time.perf_counter()

# =========================
# Load model
# =========================
t0 = time.perf_counter()
sam = sam_model_registry[args.model_type](checkpoint=args.checkpoint)
sam.to(device=args.device)
print(f"Model loading time: {time.perf_counter() - t0:.2f} seconds")

# =========================
# Read original image
# =========================
t0 = time.perf_counter()
original_bgr = cv2.imread(image_path)

if original_bgr is None:
    raise FileNotFoundError(
        f"Image not found: {os.path.abspath(image_path)}\n"
        "Check the filename, extension, and location of the images folder."
    )

orig_h, orig_w = original_bgr.shape[:2]

# =========================
# Resize only for SAM inference
# =========================
if max_size is not None:
    scale = max_size / max(orig_h, orig_w)
else:
    scale = 1.0

if scale < 1:
    low_w = int(orig_w * scale)
    low_h = int(orig_h * scale)
    lowres_bgr = cv2.resize(
        original_bgr,
        (low_w, low_h),
        interpolation=cv2.INTER_AREA
    )
    print(f"Image resized for SAM: {orig_w}x{orig_h} -> {low_w}x{low_h}")
else:
    lowres_bgr = original_bgr.copy()
    low_h, low_w = orig_h, orig_w
    print(f"Image was not resized: {orig_w}x{orig_h}")

# Save the low-resolution input for debugging and comparison with low-resolution masks
resized_image_path = os.path.join(result_dir, "resized_input.jpg")
cv2.imwrite(resized_image_path, lowres_bgr)
print(f"Saved low-resolution SAM input: {resized_image_path}")

# SAM expects RGB input
image_rgb = cv2.cvtColor(lowres_bgr, cv2.COLOR_BGR2RGB)
print(f"Image loading/resizing time: {time.perf_counter() - t0:.2f} seconds")


# =========================
# Mask generator
# =========================
if args.mode == "simple":
    # General-purpose mode: faster, fewer masks, and cleaner output
    mask_generator = SamAutomaticMaskGenerator(
        model=sam,
        points_per_side=16,
        pred_iou_thresh=0.82,  #0.88
        stability_score_thresh=0.88,  #0.92
        min_mask_region_area=100,
    )

elif args.mode == "simple_plus":
    # Small-object mode: finer segmentation, but slower and produces more masks
    mask_generator = SamAutomaticMaskGenerator(
        model=sam,
        points_per_side=16,
        pred_iou_thresh=0.82,
        stability_score_thresh=0.88,
        crop_n_layers=1,
        crop_n_points_downscale_factor=2,
        min_mask_region_area=30,
    )

elif args.mode == "simple_plus2":
    # Small-object mode: finer segmentation, but slower and produces more masks
    mask_generator = SamAutomaticMaskGenerator(
        model=sam,
        points_per_side=16,
        pred_iou_thresh=0.72,
        stability_score_thresh=0.85,
        crop_n_layers=1,
        crop_n_points_downscale_factor=1,
        min_mask_region_area=20,
    )

elif args.mode == "complex":
    # Small-object mode: finer segmentation, but slower and produces more masks
    mask_generator = SamAutomaticMaskGenerator(
        model=sam,
        points_per_side=32,
        pred_iou_thresh=0.65,  #0.80
        stability_score_thresh=0.85,
        #crop_n_layers=1,
        #crop_n_points_downscale_factor=2,
        min_mask_region_area=20,
    )
elif args.mode == "raw":
    # Generate many candidate masks and filter them during post-processing
    mask_generator = SamAutomaticMaskGenerator(
        model=sam,
        points_per_side=32,
        pred_iou_thresh=0.50,
        stability_score_thresh=0.60,
        crop_n_layers=0,
        min_mask_region_area=5,
    )



# =========================
# Mask tree + refinement functions
# =========================
def bbox_area(box):
    x, y, w, h = box
    return w * h


def bbox_iou(box1, box2):
    # SAM bbox format: [x, y, w, h]
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2

    xa = max(x1, x2)
    ya = max(y1, y2)
    xb = min(x1 + w1, x2 + w2)
    yb = min(y1 + h1, y2 + h2)

    inter_w = max(0, xb - xa)
    inter_h = max(0, yb - ya)
    inter = inter_w * inter_h

    union = bbox_area(box1) + bbox_area(box2) - inter
    if union == 0:
        return 0.0
    return inter / union


def mask_containment(child_seg, parent_seg):
    """Return the fraction of the child mask contained by the parent mask."""
    inter = np.logical_and(child_seg, parent_seg).sum()
    child_area = child_seg.sum()
    if child_area == 0:
        return 0.0
    return inter / child_area


def build_mask_tree(masks, contain_thresh=0.90, min_area=20):
    """
    Build parent-child relationships.
    Do not merge or delete masks; only assign a parent to each mask.
    """
    valid_masks = []

    for i, m in enumerate(masks):
        if m["area"] >= min_area:
            m["id"] = i
            m["parent"] = None
            m["children"] = []
            valid_masks.append(m)

    sorted_masks = sorted(valid_masks, key=lambda m: m["area"])

    for child in sorted_masks:
        child_seg = child["segmentation"]
        child_area = child["area"]

        best_parent = None
        best_parent_area = None

        for parent in valid_masks:
            parent_area = parent["area"]

            if parent_area <= child_area:
                continue

            # Skip pixel containment when the bounding boxes do not overlap
            if bbox_iou(child["bbox"], parent["bbox"]) == 0:
                continue

            contain = mask_containment(child_seg, parent["segmentation"])

            if contain >= contain_thresh:
                # Choose the smallest valid parent to avoid attaching directly to a very large background mask
                if best_parent is None or parent_area < best_parent_area:
                    best_parent = parent
                    best_parent_area = parent_area

        if best_parent is not None:
            child["parent"] = best_parent["id"]
            best_parent["children"].append(child["id"])

    return valid_masks


def select_root_masks(masks):
    """
    Select tree roots only.
    Do not re-add children solely because area_ratio exceeds 0.35 or 0.65,
    otherwise the number of masks can grow rapidly.
    """
    return [m for m in masks if m["parent"] is None]


def apply_morph_close(mask_bool, kernel_size=7):
    """
    Fill small holes and gaps inside a mask.
    A larger kernel fills more gaps but may absorb nearby objects.
    Start with 5 or 7.
    """
    if kernel_size <= 1:
        return mask_bool

    if kernel_size % 2 == 0:
        kernel_size += 1

    mask_uint8 = mask_bool.astype(np.uint8) * 255
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    closed = cv2.morphologyEx(mask_uint8, cv2.MORPH_CLOSE, kernel)
    return closed > 0


def refine_one_mask(rep_mask, all_masks, extra_ratio_thresh=0.12, min_extra_area=30, close_kernel=7):
    """
    Apply morphological closing first, then use children from the same tree to recover small missing regions.
    Do not merge every overlapping mask; only use children that add a small amount of new area.
    """
    rep_seg = rep_mask["segmentation"].copy()

    # 1) Fill internal holes and small gaps
    rep_seg = apply_morph_close(rep_seg, kernel_size=close_kernel)

    # 2) Use child masks to recover small missing regions
    id_to_mask = {m["id"]: m for m in all_masks}

    for child_id in rep_mask.get("children", []):
        child = id_to_mask.get(child_id)
        if child is None:
            continue

        child_seg = child["segmentation"]
        child_area = child_seg.sum()
        if child_area == 0:
            continue

        child_extra = np.logical_and(child_seg, np.logical_not(rep_seg))
        extra_area = child_extra.sum()
        extra_ratio = extra_area / child_area

        # Only add a small child-only region to avoid absorbing nearby objects
        if extra_area >= min_extra_area and extra_ratio <= extra_ratio_thresh:
            rep_seg = np.logical_or(rep_seg, child_seg)

    rep_mask["segmentation"] = rep_seg
    rep_mask["area"] = int(rep_seg.sum())
    return rep_mask


def refine_representative_masks(root_masks, all_masks, extra_ratio_thresh=0.12, min_extra_area=30, close_kernel=7):
    refined = []
    for m in root_masks:
        refined.append(
            refine_one_mask(
                m,
                all_masks,
                extra_ratio_thresh=extra_ratio_thresh,
                min_extra_area=min_extra_area,
                close_kernel=close_kernel,
            )
        )
    return refined

def refine_root_masks_with_candidates(
    root_masks,
    all_masks,
    extra_ratio_thresh=0.20,  
    overlap_thresh=0.55,
    area_ratio_min=0.05,
    area_ratio_max=1.20,
    close_kernel=7,
):
    refined = []

    for root in root_masks:
        rep = root["segmentation"].copy()
        rep = apply_morph_close(rep, kernel_size=close_kernel)
        rep_area = rep.sum()

        for cand in all_masks:
            if cand["id"] == root["id"]:
                continue

            cand_seg = cand["segmentation"]
            cand_area = cand_seg.sum()

            if cand_area == 0 or rep_area == 0:
                continue

            area_ratio = cand_area / rep_area

            # Very small candidates are usually fragments; very large ones may be background or another object
            if area_ratio < area_ratio_min or area_ratio > area_ratio_max:
                continue

            inter = np.logical_and(rep, cand_seg).sum()
            overlap_with_candidate = inter / cand_area
            overlap_with_root = inter / rep_area

            # Require sufficient overlap with the root before treating a candidate as the same object
            if overlap_with_candidate < overlap_thresh and overlap_with_root < overlap_thresh:
                continue

            extra = np.logical_and(cand_seg, np.logical_not(rep))
            extra_area = extra.sum()
            extra_ratio = extra_area / cand_area

            # Allow a candidate to add some new area, but not an excessive amount
            if extra_ratio <= extra_ratio_thresh:
                rep = np.logical_or(rep, extra)
                rep_area = rep.sum()

        root["segmentation"] = rep
        root["area"] = int(rep.sum())
        refined.append(root)

    return refined

def save_tree_info(masks, save_path):
    with open(save_path, "w", encoding="utf-8") as f:
        for m in masks:
            f.write(
                f"id={m['id']}, "
                f"parent={m['parent']}, "
                f"children={m['children']}, "
                f"area={m['area']}, "
                f"bbox={m['bbox']}, "
                f"pred_iou={m.get('predicted_iou', None)}, "
                f"stability={m.get('stability_score', None)}\n"
            )

# =========================
# Generate masks on low-res image
# =========================
t0 = time.perf_counter()
masks = mask_generator.generate(image_rgb)
segment_time = time.perf_counter() - t0

print("Raw mask count:", len(masks))
print(f"SAM segmentation time: {segment_time:.2f} seconds")

if args.post_process and len(masks) >= 100:
    before_count = len(masks)

    tree_masks = build_mask_tree(
        masks,
        contain_thresh=0.90,
        min_area=20,
    )

    root_masks = select_root_masks(tree_masks)

    masks = refine_root_masks_with_candidates(
        root_masks,
        tree_masks,
        extra_ratio_thresh=0.20, #0.35
        overlap_thresh=0.55,
        area_ratio_min=0.05,
        area_ratio_max=1.20,
        close_kernel=7,
    )

    tree_info_path = os.path.join(result_dir, "mask_tree.txt")
    save_tree_info(tree_masks, tree_info_path)

    print(f"Built mask tree: {before_count} -> valid {len(tree_masks)}")
    print(f"root masks: {len(root_masks)}")
    print(f"refined output masks: {len(masks)}")
    print(f"Saved mask tree: {tree_info_path}")

elif args.post_process and len(masks) < 100:
    print(f"Mask count is only {len(masks)}，which is below 100; skipping post-processing")

else:
    print("Tree/refinement post-processing is disabled")

print("Final mask count:", len(masks))

# =========================
# Save low-res overlay
# =========================
plt.figure(figsize=(10, 10))
plt.imshow(image_rgb)

for mask in masks:
    plt.imshow(mask["segmentation"], alpha=0.35)

plt.axis("off")
plt.savefig(
    os.path.join(lowres_mask_dir, "overlay_lowres.png"),
    bbox_inches="tight",
    pad_inches=0
)
plt.close()

# =========================
# Save low-res masks + high-res masks
# =========================
t0 = time.perf_counter()

for i, mask in enumerate(masks):
    lowres_binary = mask["segmentation"].astype("uint8") * 255

    lowres_save_path = os.path.join(lowres_mask_dir, f"mask_{i:03d}.png")
    cv2.imwrite(lowres_save_path, lowres_binary)

    # Use INTER_NEAREST when upscaling masks to avoid gray boundary pixels
    highres_binary = cv2.resize(
        lowres_binary,
        (orig_w, orig_h),
        interpolation=cv2.INTER_NEAREST
    )

    highres_save_path = os.path.join(highres_mask_dir, f"mask_{i:03d}.png")
    cv2.imwrite(highres_save_path, highres_binary)

print(f"File writing time: {time.perf_counter() - t0:.2f} seconds")
print(f"Low-resolution masks: {lowres_mask_dir}")
print(f"High-resolution masks: {highres_mask_dir}")
print(f"Saved {len(masks)} masks")

print("=" * 40)
print(f"Total execution time: {time.perf_counter() - total_start:.2f} seconds")
print("=" * 40)

