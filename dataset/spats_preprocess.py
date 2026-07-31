"""
Data conversion utility for SPTS datasets -> PaDT sft_train.py expected JSONL format.

Usage:
  python tools/data_process.py --data_root /mnt/sdb1/tr/project/other/SPTS/data

For each dataset folder under `data_root`, the script will search for common annotation files (COCO `instances_*.json`, `*.json`, `*.jsonl`) and try to produce two files when possible:
  - <dataset>_converted_train.jsonl
  - <dataset>_converted_test.jsonl

Output entry format (one JSON per line) matches sft_train.py expectations:
{
  "image": "img_001.jpg",                      # relative filename
  "conversations": [{"role": "user", "value": "<image> 请描述图片内容。"}],
  "answer_template": "...",
  "objects": [
      {"bbox": [x1, y1, x2, y2], "label": "text", "patches": [..], "rle": <optional RLE>}
  ]
}

Notes and heuristics:
- Supports COCO-style annotations (images + annotations). Will group annotations by image.
- If segmentation/polygons exist, will convert polygons to RLE using pycocotools when available.
- Computes `patches` by mapping bbox extent to a (patch_w x patch_h) grid, using patch size 28px (matches trainer logic).
- Attempts to find image folders by common names (`images`, `img`, `JPEGImages`) under each dataset folder.

This is a best-effort converter; inspect outputs before training.
"""

import os
import sys
import json
import cv2
import math
import argparse
from pathlib import Path
from PIL import Image
from typing import Callable, Dict
import shutil
import bezier
from tqdm import tqdm
import numpy as np
from pycocotools.coco import COCO
from pycocotools import mask as cocomask
from collections import defaultdict
import concurrent.futures
from functools import partial

def find_all_subfix(root: Path, subfix: str):
    return [p for p in root.rglob(f'*{subfix}') if p.is_file()]

def edit_distance(s1, s2):
    """Compute the edit distance between two strings."""
    if len(s1) < len(s2):
        return edit_distance(s2, s1)

    # Now s1 is guaranteed to be the longer string.
    if len(s2) == 0:
        return len(s1)

    previous_row = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row

    return previous_row[-1]

# from official qwen3 vl codebase
def smart_resize(
    height: int, width: int, factor: int = 28, min_pixels: int = 56 * 56, max_pixels: int = 14 * 14 * 4 * 1280
):
    """Rescales the image so that the following conditions are met:

    1. Both dimensions (height and width) are divisible by 'factor'.

    2. The total number of pixels is within the range ['min_pixels', 'max_pixels'].

    3. The aspect ratio of the image is maintained as closely as possible.

    """
    if max(height, width) / min(height, width) > 200:
        raise ValueError(
            f"absolute aspect ratio must be smaller than 200, got {max(height, width) / min(height, width)}"
        )
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar

def bezier_point(points, t):
    """
    Compute a point on a cubic Bézier curve.
    
    points: list of 4 control points [(x0,y0), (x1,y1), (x2,y2), (x3,y3)]
    t: parameter in [0,1]
    """
    P0, P1, P2, P3 = map(np.array, points)

    # Cubic Bezier formula
    B = ((1 - t)**3) * P0 \
        + 3 * ((1 - t)**2) * t * P1 \
        + 3 * (1 - t) * (t**2) * P2 \
        + (t**3) * P3

    return np.array([B[0], B[1]])   

def sample_bezier_curve(bezier_pts, num_points=10, mid_point=False):
    curve = bezier.Curve.from_nodes(bezier_pts.transpose())
    if mid_point:
        x_vals = np.array([0.5])
    else:
        x_vals = np.linspace(0, 1, num_points)
    points = curve.evaluate_multi(x_vals).transpose()
    return points 

def bezier2bbox(bezier_pts):
    bezier_pts = np.array(bezier_pts)
    bezier_pts = bezier_pts.reshape(8, 2)
    points1 = sample_bezier_curve(bezier_pts[:4], 20)
    points2 = sample_bezier_curve(bezier_pts[4:], 20)
    points = np.concatenate((points1, points2))
    xmin = np.min(points[:, 0])
    ymin = np.min(points[:, 1])
    xmax = np.max(points[:, 0])
    ymax = np.max(points[:, 1])
    return [int(xmin), int(ymin), int(xmax), int(ymax)]

def bezier2point(bezier_pts, position='center'):
    bezier_pts = np.array(bezier_pts)
    bezier_pts = bezier_pts.reshape(8, 2)
    upper = bezier_pts[:4]
    lower = bezier_pts[4:]
    
    if position == 'top-left':
        point = upper[0].tolist()
    elif position == 'top-right':
        point = upper[3].tolist()
    elif position == 'bottom-left':
        point = lower[0].tolist()
    elif position == 'bottom-right':
        point = lower[3].tolist()
    else:  # center
        upper_mid = bezier_point(upper, t=0.5)
        lower_mid = bezier_point(lower, t=0.5)
        point = ((upper_mid + lower_mid) / 2).tolist()
    
    return [int(point[0]), int(point[1])]

def process_coco_dataset(input_json_path, output_filtered_json, image_root, target_image_root, num_workers=8, patch_size=16, min_pixels=128*128, max_pixels=4096*4096, task='spot', is_train=True):
    os.makedirs(os.path.dirname(output_filtered_json), exist_ok=True)
    with open(output_filtered_json, 'w') as f:
        f.write("")

    coco = COCO(input_json_path)
    # Get all image ids and category ids
    image_ids = coco.getImgIds()
    category_ids = set(coco.getCatIds())
    categories_info = coco.loadCats(category_ids)
    
    id_to_category_name = {cat['id']: cat['name'] for cat in categories_info}

    category_index = np.array(list(category_ids))
    
    total_number = 0

    # prepare for multithreaded processing per image
    image_count = len(image_ids)
    progress = tqdm(total=image_count, desc="Processing images", unit="img", dynamic_ncols=True)

    # worker processes a single image id and returns a JSON string or None
    def process_one_image(img_id, is_train=True):
        # try:
            image_info = coco.loadImgs(img_id)[0]
            
            # Copy image to target dispottory if it doesn't exist
            source_image_path = os.path.join(image_root, image_info['file_name'])
            target_image_path = os.path.join(target_image_root, image_info['file_name'])
            if not os.path.exists(target_image_path):
                os.makedirs(os.path.dirname(target_image_path), exist_ok=True)
                shutil.copy2(source_image_path, target_image_path)
                
            ann_ids = coco.getAnnIds(imgIds=[img_id])
            annotations = coco.loadAnns(ann_ids)
            image_category_bbox_counts = defaultdict(int)

            ori_h, ori_w = image_info['height'], image_info['width']
            resized_h, resized_w = smart_resize(
                height=ori_h,
                width=ori_w,
                factor=2*patch_size,
                min_pixels=min_pixels,
                max_pixels=max_pixels,
            )
            num_vrts = (resized_h // (2*patch_size)) * (resized_w // (2*patch_size))
            max_side = max(ori_h, ori_w)
            # 45 tokens per side limit
            if is_train and max_side > round(1440 / (2*patch_size)) * (2*patch_size):
                return None
            

            for ann in annotations:
                category_id = ann['category_id']
                image_category_bbox_counts[category_id] += 1

            remove_category_ids = set()

            category_to_index = {val: idx for idx, val in enumerate(category_index)}
            answer_list = []
            local_total = 0
            for category_id, count in sorted(image_category_bbox_counts.items(), key=lambda item: category_to_index[item[0]]):

                this_cat_objects = []
                ann_ids = coco.getAnnIds(imgIds=[img_id], catIds=[category_id])
                annotations = coco.loadAnns(ann_ids)

                for ann in annotations:
                    spot = ann.get('rec', None)
                    if isinstance(spot, str):
                        text = spot
                    elif isinstance(spot, list):
                        text = ""

                        if is_train and spot[-1] < len(alphabet):
                            continue
                        
                        for char_id in spot:
                            char = alphabet[char_id] if char_id < len(alphabet) else ''
                            text += char
                    else:
                        raise ValueError(f"spot is None.")        
                    
                        
                            
                    bbox_from_bezier = bezier2bbox(ann['bezier_pts'])
                    point_from_bezier = bezier2point(ann['bezier_pts'], position='center')
                    
                    mask = np.zeros((ori_h, ori_w)).astype(np.uint8) 
                    bezier_pts = np.array(ann['bezier_pts'], dtype=np.int32).reshape((-1, 1, 2))  # 转换为 OpenCV 能够识别的格式
                    cv2.fillPoly(mask, [bezier_pts], color=255)  # 填充曲线内的区域为 255（白色）
                    
                    resized_mask = cv2.resize(mask, (resized_w, resized_h))

                    patch_mask = resized_mask.reshape(resized_h // (2*patch_size), 2*patch_size, resized_w//(2*patch_size), 2*patch_size).transpose(0, 2, 1, 3).mean(axis=-1).mean(axis=-1) >= 255 / (2*patch_size)
                    
                    if is_train and patch_mask.sum() < 1:
                        return None
                    
                    this_cat_objects.append({
                        'patches': np.where(patch_mask.reshape(-1))[0].tolist(),
                        'point': point_from_bezier,
                        'bbox': bbox_from_bezier,
                        'bezier_pts': ann['bezier_pts'],
                        'iscrowd': ann.get('iscrowd', 0),
                        'text': text,
                        'area': ann.get('area', 0),
                    })
                    
                    for patch_id in this_cat_objects[-1]['patches']:
                        if patch_id >= num_vrts:
                            raise ValueError(f"Patch id {patch_id} exceeds number of VR patches {num_vrts} for image {image_info['file_name']}")

                    local_total += 1

                if len(this_cat_objects) > 0:
                    answer_list.append({
                        'label': id_to_category_name[category_id],
                        'objects': this_cat_objects
                    })

            # create answer template
            object_num_per_category = [len(item['objects']) for item in answer_list]
            if len(object_num_per_category) == 0:
                if is_train:
                    return None
                else:
                    answer_template = 'No objects from the list are present in the image'
            elif len(object_num_per_category) == 1:
                if sum(object_num_per_category) == 1:
                    answer_template = "There is "
                else:
                    answer_template = "There are "
            else:
                answer_template = "In this image, there are "

            objects = []
            for cat_idx, cat_answer_list in enumerate(answer_list):
                answer_template += str(len(cat_answer_list['objects'])) + " [\"%s\"] " % cat_answer_list['label']
                
                for obj_idx, obj in enumerate(cat_answer_list['objects']):
                    obj['label'] = cat_answer_list['label']
                    answer_template += "<|Obj_%d|><content>%s</content>" % (len(objects), obj['text'])
                    objects.append(obj)
                    if obj_idx < len(cat_answer_list['objects']) - 2:
                        answer_template += ", "
                    elif obj_idx < len(cat_answer_list['objects']) - 1:
                        answer_template += " and "
                    else:
                        answer_template += ""
                if cat_idx < len(answer_list) - 1:
                    answer_template += ", "

            if len(object_num_per_category) == 1:
                answer_template += " in this image."                
            else:
                answer_template += "."

            # make conversation.
            target_list = list(category_ids - remove_category_ids)
            target_list = sorted(target_list, key=lambda item: category_to_index[item])

            ref_list_in_group = coco.loadCats(target_list)
            ref_list_in_group = [cat['name'] for cat in ref_list_in_group]
            
            sft_data = {
                'conversations': [
                    {
                        "from": "human",
                        "value": "Please carefully check the image and detect the following objects: " + json.dumps(ref_list_in_group) + "."
                    }
                ],
                'answer_template': answer_template,
            }

            data_item = {
                'id': img_id,
                'image': image_info['file_name'],
                'size': [ori_w, ori_h],
                'resize': [resized_w, resized_h],
                'num_patch': num_vrts,
                'sft': sft_data,
                "objects": objects,
                "task": task,
            }

            return json.dumps(data_item)
        # except Exception:
        #     # don't raise in worker; return None so main thread continues
        #     return None

    partial_process_one_image = partial(process_one_image, is_train=is_train)

    num_workers = min(num_workers, os.cpu_count()*4)
    progress.set_postfix({"workers": num_workers})
    # submit tasks and write results as they complete
    with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = {executor.submit(partial_process_one_image, img_id): img_id for img_id in image_ids}
        with open(os.path.join(output_filtered_json), "a+") as f:
            for fut in concurrent.futures.as_completed(futures):
                res = fut.result()
                if res:
                    f.write(res + "\n")
                    total_number += 1
                progress.update(1)
    progress.close()


def CTW1500(data_dir: Path, out_dir: Path = None, num_workers: int = 8, patch_size=16, min_pixels=128*128, max_pixels=4096*4096):
    # train (SPTS release uses maxlen25 filenames)
    train_anns = data_dir / "annotations" / "train_ctw1500_maxlen25_v2.json"
    if not train_anns.is_file():
        train_anns = data_dir / "annotations" / "train_ctw1500_maxlen100_v2.json"
    train_dataset = data_dir / "ctwtrain_text_image"
    target_train_dir = out_dir / "train"
    target_train_imgs = target_train_dir / "images"
    target_train_anns = target_train_dir / "annotations.jsonl"
    target_train_dir.mkdir(parents=True, exist_ok=True)
    target_train_imgs.mkdir(parents=True, exist_ok=True)
    process_coco_dataset(train_anns, target_train_anns, train_dataset, target_train_imgs, num_workers=num_workers, patch_size=patch_size, min_pixels=min_pixels, max_pixels=max_pixels)
    
    # test
    test_anns = data_dir / "annotations" / "test_ctw1500_maxlen25.json"
    if not test_anns.is_file():
        test_anns = data_dir / "annotations" / "test_ctw1500_maxlen100.json"
    test_dataset = data_dir / "ctwtest_text_image"
    target_test_dir = out_dir / "test"
    target_test_imgs = target_test_dir / "images"
    target_test_anns = target_test_dir / "annotations.jsonl"
    target_test_dir.mkdir(parents=True, exist_ok=True)
    target_test_imgs.mkdir(parents=True, exist_ok=True)
    process_coco_dataset(test_anns, target_test_anns, test_dataset, target_test_imgs, num_workers=num_workers, patch_size=patch_size, min_pixels=min_pixels, max_pixels=max_pixels, is_train=False)
    
def icdar2013(data_dir: Path, out_dir: Path = None, num_workers: int = 8, patch_size=16, min_pixels=128*128, max_pixels=4096*4096):
    # train
    train_anns = data_dir / "ic13_train.json"
    train_dataset = data_dir / "train_images"
    target_train_dir = out_dir / "train"
    target_train_imgs = target_train_dir / "images"
    target_train_anns = target_train_dir / "annotations.jsonl"
    target_train_dir.mkdir(parents=True, exist_ok=True)
    target_train_imgs.mkdir(parents=True, exist_ok=True)
    process_coco_dataset(train_anns, target_train_anns, train_dataset, target_train_imgs, num_workers=num_workers, patch_size=patch_size, min_pixels=min_pixels, max_pixels=max_pixels)
    
    # test
    test_anns = data_dir / "ic13_test.json"
    test_dataset = data_dir / "test_images"
    target_test_dir = out_dir / "test"
    target_test_imgs = target_test_dir / "images"
    target_test_anns = target_test_dir / "annotations.jsonl"
    target_test_dir.mkdir(parents=True, exist_ok=True)
    target_test_imgs.mkdir(parents=True, exist_ok=True)
    process_coco_dataset(test_anns, target_test_anns, test_dataset, target_test_imgs, num_workers=num_workers, patch_size=patch_size, min_pixels=min_pixels, max_pixels=max_pixels, is_train=False)
    
def icdar2015(data_dir: Path, out_dir: Path = None, num_workers: int = 8, patch_size=16, min_pixels=128*128, max_pixels=4096*4096):
    # train
    train_anns = data_dir / "ic15_train.json"
    train_dataset = data_dir / "train_images"
    target_train_dir = out_dir / "train"
    target_train_imgs = target_train_dir / "images"
    target_train_anns = target_train_dir / "annotations.jsonl"
    target_train_dir.mkdir(parents=True, exist_ok=True)
    target_train_imgs.mkdir(parents=True, exist_ok=True)
    process_coco_dataset(train_anns, target_train_anns, train_dataset, target_train_imgs, num_workers=num_workers, patch_size=patch_size, min_pixels=min_pixels, max_pixels=max_pixels)
    
    # test (SPTS release uses ic15_test.json)
    test_anns = data_dir / "ic15_test.json"
    if not test_anns.is_file():
        test_anns = data_dir / "ic15_test_gt.json"
    test_dataset = data_dir / "test_images"
    target_test_dir = out_dir / "test"
    target_test_imgs = target_test_dir / "images"
    target_test_anns = target_test_dir / "annotations.jsonl"
    target_test_dir.mkdir(parents=True, exist_ok=True)
    target_test_imgs.mkdir(parents=True, exist_ok=True)
    process_coco_dataset(test_anns, target_test_anns, test_dataset, target_test_imgs, num_workers=num_workers, patch_size=patch_size, min_pixels=min_pixels, max_pixels=max_pixels, is_train=False)
    
def mlt2017(data_dir: Path, out_dir: Path = None, num_workers: int = 8, patch_size=16, min_pixels=128*128, max_pixels=4096*4096):
    # train
    train_anns = data_dir / "train.json"
    train_dataset = data_dir / "MLT_train_images"
    target_train_dir = out_dir / "train"
    target_train_imgs = target_train_dir / "images"
    target_train_anns = target_train_dir / "annotations.jsonl"
    target_train_dir.mkdir(parents=True, exist_ok=True)
    target_train_imgs.mkdir(parents=True, exist_ok=True)
    process_coco_dataset(train_anns, target_train_anns, train_dataset, target_train_imgs, num_workers=num_workers, patch_size=patch_size, min_pixels=min_pixels, max_pixels=max_pixels)
    
def syntext1(data_dir: Path, out_dir: Path = None, num_workers: int = 8, patch_size=16, min_pixels=128*128, max_pixels=4096*4096):
    # train
    train_anns = data_dir / "train.json"
    train_dataset = data_dir / "syntext_word_eng"
    target_train_dir = out_dir / "train"
    target_train_imgs = target_train_dir / "images"
    target_train_anns = target_train_dir / "annotations.jsonl"
    target_train_dir.mkdir(parents=True, exist_ok=True)
    target_train_imgs.mkdir(parents=True, exist_ok=True)
    process_coco_dataset(train_anns, target_train_anns, train_dataset, target_train_imgs, num_workers=num_workers, patch_size=patch_size, min_pixels=min_pixels, max_pixels=max_pixels)
    
def syntext2(data_dir: Path, out_dir: Path = None, num_workers: int = 8, patch_size=16, min_pixels=128*128, max_pixels=4096*4096):
    # train
    train_anns = data_dir / "train.json"
    train_dataset = data_dir / "emcs_imgs"
    target_train_dir = out_dir / "train"
    target_train_imgs = target_train_dir / "images"
    target_train_anns = target_train_dir / "annotations.jsonl"
    target_train_dir.mkdir(parents=True, exist_ok=True)
    target_train_imgs.mkdir(parents=True, exist_ok=True)
    process_coco_dataset(train_anns, target_train_anns, train_dataset, target_train_imgs, num_workers=num_workers, patch_size=patch_size, min_pixels=min_pixels, max_pixels=max_pixels)
    
def totaltext(data_dir: Path, out_dir: Path = None, num_workers: int = 8, patch_size=16, min_pixels=128*128, max_pixels=4096*4096):
    # train
    train_anns = data_dir / "train.json"
    train_dataset = data_dir / "train_images"
    target_train_dir = out_dir / "train"
    target_train_imgs = target_train_dir / "images"
    target_train_anns = target_train_dir / "annotations.jsonl"
    target_train_dir.mkdir(parents=True, exist_ok=True)
    target_train_imgs.mkdir(parents=True, exist_ok=True)
    process_coco_dataset(train_anns, target_train_anns, train_dataset, target_train_imgs, num_workers=num_workers, patch_size=patch_size, min_pixels=min_pixels, max_pixels=max_pixels)

    # test
    test_anns = data_dir / "test.json"
    test_dataset = data_dir / "test_images"
    target_test_dir = out_dir / "test"
    target_test_imgs = target_test_dir / "images"
    target_test_anns = target_test_dir / "annotations.jsonl"
    target_test_dir.mkdir(parents=True, exist_ok=True)
    target_test_imgs.mkdir(parents=True, exist_ok=True)
    process_coco_dataset(test_anns, target_test_anns, test_dataset, target_test_imgs, num_workers=num_workers, patch_size=patch_size, min_pixels=min_pixels, max_pixels=max_pixels, is_train=False)



def parse_sroie_txt(txt_path):
    import chardet

    """
    Parse SROIE txt annotation file.
    Format per line: x1,y1,x2,y2,x3,y3,x4,y4,text
    Or for task2/3: x1,y1,x2,y2,x3,y3,x4,y4,text,class
    Returns: list of dict with keys: points, text, class (optional)
    """
    annotations = []
    raw = open(txt_path, "rb").read()
    encoding = chardet.detect(raw)["encoding"]
    with open(txt_path, 'r', encoding=encoding) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            parts = line.split(',')
            if len(parts) < 9:
                continue

            # Extract coordinates (8 values for 4 points)
            try:
                points = [int(float(x)) for x in parts[:8]]
            except ValueError:
                continue

            # Extract text (everything between coords and class)
            # For task1: text is parts[8:]
            # For task2/3: class might be at the end
            text_parts = parts[8:]
            text_class = None

            
            text = text_parts[0]

            annotations.append({
                'points': points,  # [x1,y1,x2,y2,x3,y3,x4,y4]
                'text': text,
                'class': text_class
            })

    return annotations



def sroie_to_coco(task, img_files, spot_txt_files, split_name='train', kie_txt_files=None):
    """
    Convert SROIE txt annotations to COCO format.
    """
    images = []
    annotations = []

    # Create category mapping for KIE classes (matching CTW1500 format)
    if task == 'kie':
        categories = [
            {'id': 0, 'name': 'company', 'supercategory': 'kie'},
            {'id': 1, 'name': 'date', 'supercategory': 'kie'},
            {'id': 2, 'name': 'address', 'supercategory': 'kie'},
            {'id': 3, 'name': 'total', 'supercategory': 'kie'},
        ]
    elif task == 'spot':
        categories = [
            {'id': 0, 'name': 'text', 'supercategory': 'be'}
        ]
    else:
        raise ValueError(f"Unsupported task: {task}")
    
    class_name_to_id = {cat['name']: cat['id'] for cat in categories}

    # Map txt files to corresponding images
    spot_txt_dict = {txt.stem: txt for txt in spot_txt_files}
    if kie_txt_files is not None:
        kie_txt_dict = {txt.stem: txt for txt in kie_txt_files}

    ann_id = 0
    for img_path in tqdm(img_files, desc=f"Converting {split_name} to COCO"):
        img_stem = img_path.stem
        if img_stem not in spot_txt_dict or (kie_txt_files is not None and img_stem not in kie_txt_dict):
            continue

        # Read image to get dimensions
        try:
            with Image.open(img_path) as img:
                img_w, img_h = img.size
        except Exception:
            continue

        # Match CTW1500 image structure
        images.append({
            'id': len(images),
            'file_name': img_path.name,
            'width': img_w,
            'height': img_h,
            'date_captured': '',
            'license': 0,
            'flickr_url': '',
            'coco_url': ''
        })

        # Parse annotations
        if task == 'spot':
            spot_txt_path = spot_txt_dict[img_stem]
            spot_anns = parse_sroie_txt(spot_txt_path)

            for ann in spot_anns:
                points = ann['points']
                text = ann['text']
                text_class = ann['class']
                
                if text_class is None:
                    text_class = categories[0]['name']

                # SROIE format: [x1,y1, x2,y2, x3,y3, x4,y4]
                # Typical order: top-left, top-right, bottom-right, bottom-left
                x1, y1 = points[0], points[1]   # top-left
                x2, y2 = points[2], points[3]   # top-right
                x3, y3 = points[4], points[5]   # bottom-right
                x4, y4 = points[6], points[7]   # bottom-left

                # Convert 4 corner points to 8-point bezier format
                # Upper curve (4 control points): top-left -> top-right
                # Lower curve (4 control points): bottom-left -> bottom-right
                bezier_pts_8 = [
                    x1, y1,  # upper-left
                    (x1 + 2*x2) // 3, (y1 + 2*y2) // 3,  # upper-mid
                    (2*x1 + x2) // 3, (2*y1 + y2) // 3,  # upper-mid (duplicate for smooth curve)
                    x2, y2,  # upper-right
                    x4, y4,  # lower-left
                    (x4 + 2*x3) // 3, (y4 + 2*y3) // 3,  # lower-mid
                    (2*x4 + x3) // 3, (2*y4 + y3) // 3,  # lower-mid (duplicate for smooth curve)
                    x3, y3,  # lower-right
                ]

                # Convert 4 points to bbox [x, y, w, h]
                x_coords = points[0::2]
                y_coords = points[1::2]
                bbox_x1, bbox_y1 = min(x_coords), min(y_coords)
                bbox_x2, bbox_y2 = max(x_coords), max(y_coords)

                # Determine category_id
                if text_class and text_class in class_name_to_id:
                    category_id = class_name_to_id[text_class]
                else:
                    continue

                annotation = {
                    'id': ann_id,
                    'image_id': images[-1]['id'],
                    'category_id': category_id,
                    'bbox': [bbox_x1, bbox_y1, bbox_x2, bbox_y2],
                    'area': (bbox_x2 - bbox_x1) * (bbox_y2 - bbox_y1),
                    'iscrowd': 0,
                    'bezier_pts': bezier_pts_8,  # 8-point bezier format: [x1,y1, ..., x8,y8]
                    'spot': text
                }
                annotations.append(annotation)
                ann_id += 1
                
        elif task == 'kie':
            spot_txt_path = spot_txt_dict[img_stem]
            kie_txt_path = kie_txt_dict[img_stem]
            spot_anns = parse_sroie_txt(spot_txt_path)
            with open(kie_txt_path, 'r', encoding='utf-8-sig') as f:
                kie_anns = json.load(f)
                
            
            for key, value in kie_anns.items():
                edit_distance_list = []
                for ann in spot_anns:
                    if len(ann['text']) == 0:
                        edit_distance_list.append(float('inf'))
                    else:
                        edit_distance_list.append(
                            edit_distance(ann['text'], value)
                        )
                min_distance_idx = np.argmin(edit_distance_list)
                spot_anns[min_distance_idx]['class'] = key.lower()
                spot_anns[min_distance_idx]['text'] = value

            for ann in spot_anns:
                points = ann['points']
                text = ann['text']
                text_class = ann['class']
                
                if text_class is None:
                    text_class = 'other'

                # SROIE format: [x1,y1, x2,y2, x3,y3, x4,y4]
                # Typical order: top-left, top-right, bottom-right, bottom-left
                x1, y1 = points[0], points[1]   # top-left
                x2, y2 = points[2], points[3]   # top-right
                x3, y3 = points[4], points[5]   # bottom-right
                x4, y4 = points[6], points[7]   # bottom-left

                # Convert 4 corner points to 8-point bezier format
                # Upper curve (4 control points): top-left -> top-right
                # Lower curve (4 control points): bottom-left -> bottom-right
                bezier_pts_8 = [
                    x1, y1,  # upper-left
                    (x1 + 2*x2) // 3, (y1 + 2*y2) // 3,  # upper-mid
                    (2*x1 + x2) // 3, (2*y1 + y2) // 3,  # upper-mid (duplicate for smooth curve)
                    x2, y2,  # upper-right
                    x4, y4,  # lower-left
                    (x4 + 2*x3) // 3, (y4 + 2*y3) // 3,  # lower-mid
                    (2*x4 + x3) // 3, (2*y4 + y3) // 3,  # lower-mid (duplicate for smooth curve)
                    x3, y3,  # lower-right
                ]

                # Convert 4 points to bbox [x, y, w, h]
                x_coords = points[0::2]
                y_coords = points[1::2]
                bbox_x1, bbox_y1 = min(x_coords), min(y_coords)
                bbox_x2, bbox_y2 = max(x_coords), max(y_coords)

                # Determine category_id
                if text_class and text_class in class_name_to_id:
                    category_id = class_name_to_id[text_class]
                else:
                    continue

                annotation = {
                    'id': ann_id,
                    'image_id': images[-1]['id'],
                    'category_id': category_id,
                    'bbox': [bbox_x1, bbox_y1, bbox_x2, bbox_y2],
                    'area': (bbox_x2 - bbox_x1) * (bbox_y2 - bbox_y1),
                    'iscrowd': 0,
                    'bezier_pts': bezier_pts_8,  # 8-point bezier format: [x1,y1, ..., x8,y8]
                    'spot': text
                }
                annotations.append(annotation)
                ann_id += 1

    # Use CTW1500 format structure
    coco_data = {
        'licenses': [],
        'info': {},
        'images': images,
        'annotations': annotations,
        'categories': categories
    }

    return coco_data


def sroie(data_dir: Path, out_dir: Path = None, num_workers: int = 8, patch_size=16, min_pixels=128*128, max_pixels=4096*4096, task='kie'):
    """
    Process SROIE dataset for KIE or spot task.

    SROIE dataset structure:
    - data_dir/
        - train/
            - task1/      (Text detection and spotognition)
            - task2/      (KIE training)
        - test/
            - task1-2/    (Detection + spotognition test)
            - task3/      (KIE test)

    Annotation format (txt file per image):
    x1,y1,x2,y2,x3,y3,x4,y4,text[,class]

    Args:
        task: 'spot' for detection/spotognition, 'kie' for key information extraction
    """
    train_root = data_dir / "train"
    test_root = data_dir / "test"

    if task == 'spot':
        # Task 1: Text detection and spotognition
        print(f"Processing SROIE task (spot)")

        # Train
        train_txts = find_all_subfix(train_root / 'task1', "txt")
        train_imgs = find_all_subfix(train_root / 'task1', "jpg")

        if train_txts and train_imgs:
            train_coco = sroie_to_coco(
                spot_txt_files=train_txts,
                img_files=train_imgs, 
                split_name='train',
                task=task,
                kie_txt_files=None
            )

            target_train_dir = out_dir / "train"
            target_train_imgs = target_train_dir / "images"
            target_train_anns = target_train_dir / "annotations.jsonl"
            target_train_dir.mkdir(parents=True, exist_ok=True)
            target_train_imgs.mkdir(parents=True, exist_ok=True)

            # Save temporary COCO json
            temp_train_json = target_train_dir / "temp_coco.json"
            with open(temp_train_json, 'w') as f:
                json.dump(train_coco, f)

            process_coco_dataset(
                temp_train_json, target_train_anns,
                train_root / 'task1', target_train_imgs,
                num_workers=num_workers, patch_size=patch_size,
                min_pixels=min_pixels, max_pixels=max_pixels, is_train=True, task=task
            )

            # Clean up temp file
            temp_train_json.unlink()

        # Test (task1-2 combines detection and spotognition)
        test_txts = find_all_subfix(test_root / 'task1-2', "txt")
        test_imgs = find_all_subfix(test_root / 'task1-2', "jpg")

        if test_txts and test_imgs:
            test_coco = sroie_to_coco(
                task=task,
                spot_txt_files=test_txts,
                img_files=test_imgs,
                split_name='test',
                kie_txt_files=None
            )

            target_test_dir = out_dir / "test"
            target_test_imgs = target_test_dir / "images"
            target_test_anns = target_test_dir / "annotations.jsonl"
            target_test_dir.mkdir(parents=True, exist_ok=True)
            target_test_imgs.mkdir(parents=True, exist_ok=True)

            temp_test_json = target_test_dir / "temp_coco.json"
            with open(temp_test_json, 'w') as f:
                json.dump(test_coco, f)

            process_coco_dataset(
                temp_test_json, target_test_anns,
                test_root / 'task1-2', target_test_imgs,
                num_workers=num_workers, patch_size=patch_size,
                min_pixels=min_pixels, max_pixels=max_pixels, is_train=False, task=task
            )

            temp_test_json.unlink()

    elif task == 'kie':
        # Task 2/3: Key Information Extraction
        print(f"Processing SROIE task (kie)")

        # Train (task2)
        train_kie_txts = find_all_subfix(train_root / 'task2', "txt")
        train_spot_txts = find_all_subfix(train_root / 'task1', "txt")
        train_imgs = find_all_subfix(train_root / 'task2', "jpg")

        if train_kie_txts and train_imgs:
            train_coco = sroie_to_coco(
                task=task,
                spot_txt_files=train_spot_txts,
                kie_txt_files=train_kie_txts,
                img_files=train_imgs,
                split_name='train'
            )

            target_train_dir = out_dir / "train"
            target_train_imgs = target_train_dir / "images"
            target_train_anns = target_train_dir / "annotations.jsonl"
            target_train_dir.mkdir(parents=True, exist_ok=True)
            target_train_imgs.mkdir(parents=True, exist_ok=True)

            temp_train_json = target_train_dir / "temp_coco.json"
            with open(temp_train_json, 'w', encoding='utf-8') as f:
                json.dump(train_coco, f)
                 
            process_coco_dataset(
                temp_train_json, target_train_anns,
                train_root / 'task2', target_train_imgs,
                num_workers=num_workers, patch_size=patch_size,
                min_pixels=min_pixels, max_pixels=max_pixels, is_train=True, task=task
            )

            temp_train_json.unlink()

        # Test (task3)
        test_spot_txts = find_all_subfix(test_root / 'task1-2', "txt")
        test_kie_txts = find_all_subfix(test_root / 'task3', "txt")
        test_imgs = find_all_subfix(test_root / 'task3', "jpg")

        if test_kie_txts and test_imgs:
            test_coco = sroie_to_coco(
                task=task,
                spot_txt_files=test_spot_txts,
                kie_txt_files=test_kie_txts,
                img_files=test_imgs,
                split_name='test'
            )

            target_test_dir = out_dir / "test"
            target_test_imgs = target_test_dir / "images"
            target_test_anns = target_test_dir / "annotations.jsonl"
            target_test_dir.mkdir(parents=True, exist_ok=True)
            target_test_imgs.mkdir(parents=True, exist_ok=True)

            temp_test_json = target_test_dir / "temp_coco.json"
            with open(temp_test_json, 'w', encoding='utf-8') as f:
                json.dump(test_coco, f)

            process_coco_dataset(
                temp_test_json, target_test_anns,
                test_root / 'task3', target_test_imgs,
                num_workers=num_workers, patch_size=patch_size,
                min_pixels=min_pixels, max_pixels=max_pixels, is_train=False, task=task
            )

            temp_test_json.unlink()


def cord_to_coco(parquet_files, split_name='train', target_image_root=None, task='spot'):
    import pyarrow.parquet as pq

    """
    Convert CORD parquet annotations to COCO format.

    CORD format:
    - image: dict with 'bytes' and 'path'
    - ground_truth: dict with 'gt_parse', 'meta', 'valid_line'
    - valid_line: list of annotations with words, category, group_id

    Args:
        parquet_files: list of parquet file paths
        split_name: 'train', 'test', or 'validation'
        target_image_root: path to save extracted images

    Returns:
        COCO format dict with images, annotations, categories
    """
    images = []
    annotations = []

    if target_image_root:
        os.makedirs(target_image_root, exist_ok=True)

    # CORD categories (spoteipt key information extraction)
    if task == 'spot':
        categories = [
            {'id': 0, 'name': 'text', 'supercategory': 'spot'},
        ]
    elif task == 'kie':
        categories = [
            {'id': 0, 'name': 'menu.cnt', 'supercategory': 'menu'},
            {'id': 1, 'name': 'menu.nm', 'supercategory': 'menu'},
            {'id': 2, 'name': 'menu.price', 'supercategory': 'menu'},
            {'id': 3, 'name': 'menu.subtotal', 'supercategory': 'menu'},
            {'id': 4, 'name': 'menu.totalprice', 'supercategory': 'menu'},
            {'id': 5, 'name': 'menu.vatyn', 'supercategory': 'menu'},
            {'id': 6, 'name': 'menu.unitprice', 'supercategory': 'menu'},
            {'id': 7, 'name': 'menu.etc', 'supercategory': 'menu'},
            {'id': 8, 'name': 'menu.itemsubtotal', 'supercategory': 'menu'},
            {'id': 9, 'name': 'menu.discountprice', 'supercategory': 'menu'},
            {'id': 10, 'name': 'menu.num', 'supercategory': 'menu'},
            {'id': 11, 'name': 'subtotal.subtotal_price', 'supercategory': 'subtotal'},
            {'id': 12, 'name': 'subtotal.service_price', 'supercategory': 'subtotal'},
            {'id': 13, 'name': 'subtotal.tax_price', 'supercategory': 'subtotal'},
            {'id': 14, 'name': 'subtotal.etc', 'supercategory': 'subtotal'},
            {'id': 15, 'name': 'subtotal.menuqty', 'supercategory': 'subtotal'},
            {'id': 16, 'name': 'subtotal.menutypeprice', 'supercategory': 'subtotal'},
            {'id': 17, 'name': 'subtotal.subtotal', 'supercategory': 'subtotal'},
            {'id': 18, 'name': 'subtotal.totalprice', 'supercategory': 'subtotal'},
            {'id': 19, 'name': 'total.total_price', 'supercategory': 'total'},
        ]
    category_name_to_id = {cat['name']: cat['id'] for cat in categories}

    ann_id = 0
    image_id = 0

    for parquet_path in tqdm(parquet_files, desc=f"Converting {split_name} parquet to COCO"):
        
            # Read parquet file
            table = pq.read_table(parquet_path)
            df = table.to_pandas()

            for _, row in df.iterrows():
                # Extract image info
                image_data = row['image']
                gt_data = row['ground_truth']
                
                gt_data = json.loads(gt_data)

                # Get image size from meta
                img_w = gt_data['meta']['image_size']['width']
                img_h = gt_data['meta']['image_size']['height']

                # Use image_id from meta or generate one
                img_id = gt_data['meta'].get('image_id', image_id)
                image_id = img_id + 1

                # Generate filename from image_id
                file_name = f"image_{img_id:04d}.jpg"

                # Match CTW1500 image structure
                images.append({
                    'id': img_id,
                    'file_name': file_name,
                    'width': img_w,
                    'height': img_h,
                    'date_captured': '',
                    'license': 0,
                    'flickr_url': '',
                    'coco_url': ''
                })

                # Extract and save image if target_image_root is provided
                if target_image_root:
                    target_image_path = os.path.join(target_image_root, file_name)
                    if not os.path.exists(target_image_path):
                        try:
                            image_bytes = image_data.get('bytes')
                            if image_bytes:
                                with open(target_image_path, 'wb') as img_f:
                                    img_f.write(image_bytes)
                        except Exception as e:
                            print(f"Error saving image {file_name}: {e}")

                # Process valid_line annotations
                valid_lines = gt_data.get('valid_line', [])

                for line in valid_lines:
                    category = line.get('category', 'other')
                    words = line.get('words', [])

                    if not words:
                        continue

                    # Determine category_id
                    if task == 'kie':
                        if category in category_name_to_id:
                            category_id = category_name_to_id[category]
                        else:
                            new_category_id = len(category_name_to_id)
                            category_name_to_id[category] = new_category_id
                            categories.append({'id': new_category_id, 'name': category, 'supercategory': 'kie'})
                            category_id = new_category_id
                    else:
                        category_id = category_name_to_id['text']

                    # Combine all words in this line to get text and bounding box
                    text_parts = []
                    quad_points = []

                    for word in words:
                        text_parts.append(word.get('text', ''))
                        quad = word.get('quad', {})
                        # quad format: {'x1':, 'y1':, 'x2':, 'y2':, 'x3':, 'y3':, 'x4':, 'y4':}
                        if quad:
                            quad_points.append([
                                quad.get('x1', 0), quad.get('y1', 0),
                                quad.get('x2', 0), quad.get('y2', 0),
                                quad.get('x3', 0), quad.get('y3', 0),
                                quad.get('x4', 0), quad.get('y4', 0),
                            ])

                    text = ' '.join(text_parts)

                    if not quad_points:
                        continue

                    # Merge quads to get overall bbox (use min/max of all points)
                    all_x = []
                    all_y = []
                    for qp in quad_points:
                        all_x.extend([qp[0], qp[2], qp[4], qp[6]])
                        all_y.extend([qp[1], qp[3], qp[5], qp[7]])

                    bbox_x1 = min(all_x)
                    bbox_y1 = min(all_y)
                    bbox_x2 = max(all_x)
                    bbox_y2 = max(all_y)

                    # Convert to bezier_pts format (8 points)
                    # Use simplified bezier: 4 corners extended
                    bezier_pts_8 = [
                        qp[0], qp[1],  # upper-left
                        (2*qp[0] + qp[2]) // 3, (2*qp[1] + qp[3]) // 3,  # upper-mid
                        (qp[0] + 2*qp[2]) // 3, (qp[1] + 2*qp[3]) // 3,  # upper-mid (duplicate)
                        qp[2], qp[3],  # upper-right
                        qp[6], qp[7],  # lower-left
                        (2*qp[6] + qp[4]) // 3, (2*qp[7] + qp[5]) // 3,  # lower-mid
                        (qp[6] + 2*qp[4]) // 3, (qp[7] + 2*qp[5]) // 3,  # lower-mid (duplicate)
                        qp[4], qp[5],  # lower-right
                    ]


                    annotation = {
                        'id': ann_id,
                        'image_id': img_id,
                        'category_id': category_id,
                        'bbox': [bbox_x1, bbox_y1, bbox_x2, bbox_y2],
                        'area': (bbox_x2 - bbox_x1) * (bbox_y2 - bbox_y1),
                        'iscrowd': 0,
                        'bezier_pts': bezier_pts_8,
                        'spot': text,
                    }
                    annotations.append(annotation)
                    ann_id += 1



    # Use CTW1500 format structure
    coco_data = {
        'licenses': [],
        'info': {},
        'images': images,
        'annotations': annotations,
        'categories': categories
    }

    return coco_data


def cord(data_dir: Path, out_dir: Path = None, num_workers: int = 8, patch_size=16, min_pixels=128*128, max_pixels=4096*4096, task='spot'):
    """
    Process CORD dataset for KIE task.

    CORD (Comprehensive spoteipts Dataset) is for spoteipt understanding.
    Dispottory structure:
    - data_dir/
        - data/
            - train-*.parquet
            - test-*.parquet
            - validation-*.parquet
    """
    data_path = data_dir / "data"

    # Train
    train_parquets = sorted(data_path.glob("train-*.parquet"))
    if train_parquets:
        target_train_dir = out_dir / "train"
        target_train_imgs = target_train_dir / "images"
        target_train_anns = target_train_dir / "annotations.jsonl"
        target_train_dir.mkdir(parents=True, exist_ok=True)
        target_train_imgs.mkdir(parents=True, exist_ok=True)

        # Convert to COCO format and extract images
        train_coco = cord_to_coco(train_parquets, 'train', target_image_root=str(target_train_imgs), task=task)

        # Save COCO format
        temp_train_json = target_train_dir / "temp_coco.json"
        with open(temp_train_json, 'w', encoding='utf-8') as f:
            json.dump(train_coco, f)

        # Process with COCO dataset function
        process_coco_dataset(
            temp_train_json, target_train_anns,
            str(target_train_imgs), str(target_train_imgs),
            num_workers=num_workers, patch_size=patch_size,
            min_pixels=min_pixels, max_pixels=max_pixels, is_train=True, task=task
        )

        temp_train_json.unlink()

    # Validation (dev)
    val_parquets = sorted(data_path.glob("validation-*.parquet"))
    if val_parquets:
        target_val_dir = out_dir / "validation"
        target_val_imgs = target_val_dir / "images"
        target_val_anns = target_val_dir / "annotations.jsonl"
        target_val_dir.mkdir(parents=True, exist_ok=True)
        target_val_imgs.mkdir(parents=True, exist_ok=True)

        val_coco = cord_to_coco(val_parquets, 'validation', target_image_root=str(target_val_imgs), task=task)

        temp_val_json = target_val_dir / "temp_coco.json"
        with open(temp_val_json, 'w', encoding='utf-8') as f:
            json.dump(val_coco, f)

        process_coco_dataset(
            temp_val_json, target_val_anns,
            str(target_val_imgs), str(target_val_imgs),
            num_workers=num_workers, patch_size=patch_size,
            min_pixels=min_pixels, max_pixels=max_pixels, is_train=False, task=task
        )

        temp_val_json.unlink()

    # Test
    test_parquets = sorted(data_path.glob("test-*.parquet"))
    if test_parquets:
        target_test_dir = out_dir / "test"
        target_test_imgs = target_test_dir / "images"
        target_test_anns = target_test_dir / "annotations.jsonl"
        target_test_dir.mkdir(parents=True, exist_ok=True)
        target_test_imgs.mkdir(parents=True, exist_ok=True)

        test_coco = cord_to_coco(test_parquets, 'test', target_image_root=str(target_test_imgs), task=task)

        temp_test_json = target_test_dir / "temp_coco.json"
        with open(temp_test_json, 'w', encoding='utf-8') as f:
            json.dump(test_coco, f)

        process_coco_dataset(
            temp_test_json, target_test_anns,
            str(target_test_imgs), str(target_test_imgs),
            num_workers=num_workers, patch_size=patch_size,
            min_pixels=min_pixels, max_pixels=max_pixels, is_train=False, task=task
        )

        temp_test_json.unlink()

        print(f"Saved COCO annotations to {temp_test_json}")
        print(f"Note: Images need to be extracted from parquet files separately")



DATASETS: Dict[str, Callable] = {
    "totaltext": totaltext,
    "CTW1500": CTW1500,
    "icdar2013": icdar2013,
    "icdar2015": icdar2015,
    "mlt2017": mlt2017,
    "syntext1": syntext1,
    "syntext2": syntext2,
}

# Prefer SPTS flat layout under data/origin/; fall back to TextSpotting/ subfolder.
DATASET_DIRS = {
    'totaltext': 'totaltext',
    'CTW1500': 'CTW1500',
    'icdar2013': 'icdar2013',
    'icdar2015': 'icdar2015',
    'mlt2017': 'mlt2017',
    'syntext1': 'syntext1',
    'syntext2': 'syntext2',
}

alphabet: str = ' !"#$%&\'()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`abcdefghijklmnopqrstuvwxyz{|}~'

def main(args):
    data_root = Path(args.data_root)
    out_root = Path(args.out_root)

    for dataset_name in args.datasets:
        dataset_fn = DATASETS[dataset_name]
        print(f"Processing dataset: {dataset_name}")

        dataset_dir = data_root / DATASET_DIRS[dataset_name]
        if not dataset_dir.is_dir():
            dataset_dir = data_root / "TextSpotting" / DATASET_DIRS[dataset_name]
        if not dataset_dir.is_dir():
            print(f"  skip (missing): {dataset_name}")
            continue

        output_dir = out_root / "spot" / dataset_name
        output_dir.mkdir(parents=True, exist_ok=True)
        dataset_fn(
            dataset_dir,
            output_dir,
            num_workers=args.num_workers,
            patch_size=args.patch_size,
            min_pixels=args.min_pixels,
            max_pixels=args.max_pixels,
        )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Convert SPTS datasets to SPaTS JSONL")
    parser.add_argument('--data_root', type=str, required=True, help='Root folder containing dataset subfolders')
    parser.add_argument('--out_root', type=str, default='data/SPaTS', help='Output root')
    parser.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS), help='Datasets to convert')
    parser.add_argument('--num_workers', type=int, default=8, help='Number of worker threads for processing')
    parser.add_argument('--patch_size', type=int, default=16)
    parser.add_argument('--min_pixels', type=int, default=3136)
    parser.add_argument('--max_pixels', type=int, default=451584)
    main(parser.parse_args())
