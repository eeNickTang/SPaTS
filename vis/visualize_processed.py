"""
Visualize converted annotation JSONL: draw bboxes, Bezier curves, text, and patch locations over the original image.

Usage example:
  python vis/visualize_processed.py \
    --ann_file data/SPaTS/spot/CTW1500/train/annotations.jsonl \
    --image_root data/SPaTS/spot/CTW1500/train/images \
    --out_dir /tmp/spats_vis \
    --max_samples 20

What it draws per object:
- bbox: denormalized to the current image size.
- text/label: takes `text` if present, otherwise `label`.
- bezier_pts: if present, draws a polyline.
- patches: highlights all patch cells referenced by `patches` on a grid (using rounded(H/2*patch_size) x rounded(W/2*patch_size) grid, same as converter logic).
"""

import argparse
import json
import math
import torch
import os
from pathlib import Path
from typing import List, Dict
import bezier
import cv2
import numpy as np
import colorsys
import random

def generate_vivid_colors(num_objects, seed=None):
    """Generate vivid colors using HSV with golden ratio spacing"""
    if seed is not None:
        random.seed(seed)
    hue_offset = random.random()
    golden_ratio = 0.618034
    colors = []
    for i in range(num_objects):
        hue = (hue_offset + i * golden_ratio) % 1.0
        saturation = 1.0
        value = 1.0
        rgb = colorsys.hsv_to_rgb(hue, saturation, value)
        color = (int(rgb[2] * 255), int(rgb[1] * 255), int(rgb[0] * 255))  # BGR
        colors.append(color)
    return colors

def sample_bezier_curve(bezier_pts, num_points=20, mid_point=False):
    curve = bezier.Curve.from_nodes(bezier_pts.transpose())
    if mid_point:
        x_vals = np.array([0.5])
    else:
        x_vals = np.linspace(0, 1, num_points)
    points = curve.evaluate_multi(x_vals).transpose()
    return points

def visualize_bezier_curves(image, bezier_pts, color):
    bezier_pts = np.array(bezier_pts).reshape(8, 2)
    curve1 = sample_bezier_curve(bezier_pts[:4], 20)
    curve2 = sample_bezier_curve(bezier_pts[4:], 20)
    upper_curve = curve1.astype(np.int32)
    lower_curve = curve2.astype(np.int32)

    # Draw white outline first
    cv2.polylines(image, [upper_curve], isClosed=False, color=(255, 255, 255), thickness=6)
    cv2.polylines(image, [lower_curve], isClosed=False, color=(255, 255, 255), thickness=6)
    # Draw colored lines on top
    cv2.polylines(image, [upper_curve], isClosed=False, color=color, thickness=4)
    cv2.polylines(image, [lower_curve], isClosed=False, color=color, thickness=4)
    return image

def load_entries(ann_file: Path, limit: int | None) -> List[Dict]:
    entries: List[Dict] = []
    with open(ann_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            entries.append(obj)
            if limit is not None and len(entries) >= limit:
                break
    return entries



def draw_patches(overlay, patches: List[int], w: int, h: int, color, patch_size: int = 16):
    if not patches:
        return overlay
    cols = max(1, round(w / (2*patch_size)))
    rows = max(1, round(h / (2*patch_size)))
    cell_w = w / cols
    cell_h = h / rows
    for p in patches:
        px = p % cols
        py = p // cols
        if py >= rows:
            continue
        x0 = int(px * cell_w)
        y0 = int(py * cell_h)
        x1 = int((px + 1) * cell_w)
        y1 = int((py + 1) * cell_h)
        # Fill with color
        cv2.rectangle(overlay, (x0, y0), (x1, y1), color, thickness=-1)
    return overlay


def draw_sample(img_path: Path, entry: Dict, out_path: Path):
    img = cv2.imread(str(img_path))
    resize_w, resize_h = entry.get("resize")
    resize = entry.get("resize")
    size = entry.get("size")


    if img is None:
        print(f"[ WARN:0@0.014] global loadsave.cpp:275 findDecoder imread_('{img_path}'): can't open/read file: check file path/integrity")
        return False
    h, w = resize_h, resize_w
    # prepare 4 separate images
    img_bbox = img.copy()
    img_text = img.copy()
    img_bezier = img.copy()
    img_patch = cv2.resize(img, (resize_w, resize_h)) if resize_w and resize_h else img.copy()

    # Generate vivid colors for this image
    objects = entry.get("objects", [])
    num_objects = len(objects)
    colors = generate_vivid_colors(num_objects)

    # accumulate patches for the patch overlay (so multiple objects combine)
    patch_overlay = img_patch.copy()
    any_patches = False

    for i, obj in enumerate(objects):
        color = colors[i % len(colors)]
        # bbox view - with white outline and colored thick line
        bbox = obj.get("bbox")
        if bbox and len(bbox) == 4:
            x1, y1, x2, y2 = round(bbox[0]), round(bbox[1]), round(bbox[2]), round(bbox[3])
            # White outline
            cv2.rectangle(img_bbox, (x1, y1), (x2, y2), (255, 255, 255), 6)
            # Colored line
            cv2.rectangle(img_bbox, (x1, y1), (x2, y2), color, 4)

        # text view (draw only text labels with white color)
        label = obj.get("text") or obj.get("label") or ""
        if label and bbox and len(bbox) == 4:
            x1, y1, x2, y2 = round(bbox[0]), round(bbox[1]), round(bbox[2]), round(bbox[3])
            cv2.putText(img_text, str(label), (x1, max(0, y1 - 8)), cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)

        # bezier view - with white outline and colored thick line
        bezier = obj.get("bezier_pts")
        if bezier and len(bezier) == 16:
            img_bezier = visualize_bezier_curves(img_bezier, bezier, color)

        # patch view: fill patch cells on overlay
        patches = obj.get("patches", [])
        if patches:
            any_patches = True
            patch_overlay = draw_patches(patch_overlay, patches, w, h, color, patch_size=args.patch_size)

    # apply patch overlay if any patches exist
    if any_patches:
        img_patch = cv2.addWeighted(patch_overlay, 0.6, img_patch, 0.4, 0)

    out_dir = out_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    stem = Path(out_path).stem
    # save four separate images
    cv2.imwrite(str(out_dir / (stem + "_bbox.jpg")), img_bbox)
    cv2.imwrite(str(out_dir / (stem + "_text.jpg")), img_text)
    cv2.imwrite(str(out_dir / (stem + "_bezier.jpg")), img_bezier)
    cv2.imwrite(str(out_dir / (stem + "_patch.jpg")), img_patch)

    return True


def main(args):
    ann_file = Path(args.ann_file)
    image_root = Path(args.image_root)
    out_dir = Path(args.out_dir)
    entries = load_entries(ann_file, args.max_samples)
    if not entries:
        print("No entries loaded.")
        return
    saved = 0
    for entry in entries:
        img_rel = entry.get("image") or entry.get("file_name")
        if not img_rel:
            continue
        img_path = image_root / img_rel
        out_path = out_dir / (Path(img_rel).stem + "_vis.jpg")
        ok = draw_sample(img_path, entry, out_path)
        if ok:
            saved += 1
            if saved % 10 == 0:
                print(f"saved {saved} images ...")
    print(f"Done. saved={saved}, out_dir={out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--debug", action="store_true", help="enable debug mode")
    parser.add_argument("--ann_file", required=True, help="annotations.jsonl produced by converter")
    parser.add_argument("--image_root", required=True, help="folder containing images referenced by 'image' field")
    parser.add_argument("--out_dir", required=True, help="where to save visualized images")
    parser.add_argument("--max_samples", type=int, default=20, help="max samples to visualize")
    parser.add_argument("--patch_size", type=int, default=16, help="patch size used in the converter (for visualizing patch overlays)")
    args = parser.parse_args()
    
    if args.debug:
        import debugpy
        debugpy.listen(('localhost', 30011))
        print("Waiting for debugger to attach...")
        debugpy.wait_for_client()
        print("Debugger attached.")
    
    main(args)
