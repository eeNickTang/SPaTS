import os
import sys
import json
import argparse
from collections import defaultdict
from math import inf
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from pathlib import Path
from shapely.geometry import Point, LineString, Polygon
import copy
import glob
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm

from lexicon import include_in_dictionary, norm_transcription, read_lexicon, read_pair, get_lexicon_path, is_need_ignore, find_match_word

# Try to use faster Levenshtein implementation
try:
    from Levenshtein import distance as levenshtein_distance
    LEVENSHTEIN_AVAILABLE = True
except ImportError:
    LEVENSHTEIN_AVAILABLE = False

### ----------------------------- ###
### Utils 
### ----------------------------- ###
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

    return (B[0], B[1])

def position_relative_to_absolute(position, width, height):
    x, y = position
    x = x * width
    y = y * height
    return (int(x), int(y))

def bbox_relative_to_absolute(bbox, width, height):
    x1, y1, x2, y2 = bbox
    x1 = x1 * width
    y1 = y1 * height
    x2 = x2 * width
    y2 = y2 * height
    return (int(x1), int(y1), int(x2), int(y2))

def cxcywh_to_x1y1x2y2(cxcywh):
    cx, cy, w, h = cxcywh
    x1 = cx - w / 2
    y1 = cy - h / 2
    x2 = cx + w / 2
    y2 = cy + h / 2
    return (x1, y1, x2, y2)

def xywh_to_x1y1x2y2(xywh):
    x, y, w, h = xywh
    x1 = x
    y1 = y
    x2 = x + w
    y2 = y + h
    return (x1, y1, x2, y2)

def iou_xyxy(boxA, boxB):
    boxA = [int(b) for b in boxA]
    boxB = [int(b) for b in boxB]
    # boxes in [x1,y1,x2,y2]
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interW = max(0, xB - xA)
    interH = max(0, yB - yA)
    interArea = interW * interH

    boxAArea = max(0, boxA[2] - boxA[0]) * max(0, boxA[3] - boxA[1])
    boxBArea = max(0, boxB[2] - boxB[0]) * max(0, boxB[3] - boxB[1])

    union = boxAArea + boxBArea - interArea
    if union <= 0:
        return 0.0
    return interArea / union

def get_bezier_point(bezier, t=0.5):
    top = [(bezier[0], bezier[1]), (bezier[2], bezier[3]), (bezier[4], bezier[5]), (bezier[6], bezier[7])]
    bottom = [(bezier[8], bezier[9]), (bezier[10], bezier[11]), (bezier[12], bezier[13]), (bezier[14], bezier[15])]
    middle = ((bezier_point(top, t)[0] + bezier_point(bottom, t)[0]) / 2, (bezier_point(top, t)[1] + bezier_point(bottom, t)[1]) / 2)
    return middle


def bezier_to_polygon(bezier, num_samples=20):
    """
    Convert bezier curve representation to polygon by sampling points along the curves.

    Args:
        bezier: List of 16 coordinates [x0,y0, x1,y1, x2,y2, x3,y3, x4,y4, x5,y5, x6,y6, x7,y7]
                where (x0,y0)-(x3,y3) is top curve and (x4,y4)-(x7,y7) is bottom curve
        num_samples: Number of points to sample along each bezier curve

    Returns:
        List of (x, y) tuples forming the polygon boundary
    """
    # Extract top and bottom bezier curves
    top = [(bezier[0], bezier[1]), (bezier[2], bezier[3]), (bezier[4], bezier[5]), (bezier[6], bezier[7])]
    bottom = [(bezier[8], bezier[9]), (bezier[10], bezier[11]), (bezier[12], bezier[13]), (bezier[14], bezier[15])]

    # Sample points along top curve (left to right)
    top_points = []
    for i in range(num_samples):
        t = i / (num_samples - 1)
        point = bezier_point(top, t)
        top_points.append(point)

    # Sample points along bottom curve (right to left, to close the polygon)
    bottom_points = []
    for i in range(num_samples - 1, -1, -1):
        t = i / (num_samples - 1)
        point = bezier_point(bottom, t)
        bottom_points.append(point)

    # Combine to form closed polygon
    polygon_points = top_points + bottom_points
    return polygon_points


def polygon_iou(poly1_points, poly2_points):
    """
    Calculate IoU between two polygons.

    Args:
        poly1_points: List of (x, y) tuples for first polygon
        poly2_points: List of (x, y) tuples for second polygon

    Returns:
        IoU value between 0 and 1
    """
    try:
        poly1 = Polygon(poly1_points)
        poly2 = Polygon(poly2_points)

        # Check if polygons are valid
        if not poly1.is_valid or not poly2.is_valid:
            return 0.0

        # Calculate intersection and union
        intersection = poly1.intersection(poly2)
        union = poly1.union(poly2)

        if union.area == 0:
            return 0.0

        return intersection.area / union.area
    except Exception:
        return 0.0


def gather_datasets(datasets, dataset_root="data/SPaTS/spot"):
    data_files = []
    
    datasets = datasets.split(":")
    print("Datasets to evaluate:", datasets)
    
    for dataset in datasets:
        if dataset == "all":
            data_files.extend([
                os.path.join(dataset_root, "totaltext", "test", "annotations.jsonl"),
                os.path.join(dataset_root, "CTW1500", "test", "annotations.jsonl"),
                os.path.join(dataset_root, "icdar2013", "test", "annotations.jsonl"),
                os.path.join(dataset_root, "icdar2015", "test", "annotations.jsonl"),
            ])
        elif dataset == "totaltext":
            data_files.append(os.path.join(dataset_root, "totaltext", "test", "annotations.jsonl"))
        elif dataset == "CTW1500":
            data_files.append(os.path.join(dataset_root, "CTW1500", "test", "annotations.jsonl"))
        elif dataset == "icdar2013":
            data_files.append(os.path.join(dataset_root, "icdar2013", "test", "annotations.jsonl"))
        elif dataset == "icdar2015":
            data_files.append(os.path.join(dataset_root, "icdar2015", "test", "annotations.jsonl"))
        else:
            raise ValueError(f"Unknown dataset: {dataset}")
        
    return data_files


def normalize_text(t):
    if t is None:
        return ''
    s = str(t).strip()
    # basic normalization: lower + collapse spaces
    s = ' '.join(s.lower().split())
    return s


def edit_distance(a, b):
    # Fast Levenshtein distance using python-Levenshtein if available
    a = a or ''
    b = b or ''
    if LEVENSHTEIN_AVAILABLE:
        return levenshtein_distance(a, b)

    # Fallback to pure Python implementation (slower)
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    dp = [[0] * (lb + 1) for _ in range(la + 1)]
    for i in range(la + 1):
        dp[i][0] = i
    for j in range(lb + 1):
        dp[0][j] = j
    for i in range(1, la + 1):
        for j in range(1, lb + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[la][lb]

### ----------------------------- ###
### Single Point Evaluator
### ----------------------------- ###

# Global function for multiprocessing (must be picklable)
def _process_single_image_wrapper(args):
    """Wrapper for multiprocessing - unpacks arguments and calls the instance method."""
    self, item_id, gt_item, eval_items_dict, score_thres, dataset_name, lexicon_type, lexicons, pairs, is_wordspotting = args
    return self._process_single_image(
        item_id, gt_item, eval_items_dict, score_thres,
        dataset_name, lexicon_type, lexicons, pairs, is_wordspotting
    )
    
    
class SpotPatchEvaluator:
    def __init__(self, args):
        self.output_root = args.output_root
        self.exp_name = args.exp_name
        self.time_stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.dataset_root = args.dataset_root
        self.task = args.task
        self.match_method = args.match_method
        self.coords_format = args.coords_format
        self.with_lexicon = args.with_lexicon
        self.lexicon_root = args.lexicon_root
        self.lexicon_type = args.lexicon_type
        self.match_dist_thres = args.match_dist_thres
        self.score_thres_list = args.score_thres_list
        self.num_workers = getattr(args, 'num_workers', 16)  # Default to 16 workers
        self.debug = getattr(args, 'debug', False)  # Debug mode flag

        if self.lexicon_type == 0:
            self.with_lexicon = False # disable for global lexicon type 0

        # Disable multiprocessing in debug mode
        if self.debug:
            self.num_workers = 1
            
        
    def load_gts(self, path, dataset_name, lexicons=None, pairs=None, is_wordspotting=False, lexicon_type=None):
        """
        Load ground truth annotations from file.

        Args:
            lexicon_type: Use this parameter instead of self.lexicon_type for consistency
                         If None, falls back to self.lexicon_type
        """
        if lexicon_type is None:
            lexicon_type = self.lexicon_type

        items = []

        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    gt_item = json.loads(line)
                    if self.with_lexicon and lexicon_type != 2:
                        objects = []
                        for obj in gt_item.get("objects", []):
                            rec = obj.get("text", "")
                            if is_wordspotting:
                                if include_in_dictionary(rec) == False:
                                    continue
                                else:
                                    rec = norm_transcription(rec)
                            matched_text, matched_dist = find_match_word(obj.get("text", ""), lexicons, pairs)
                            if matched_dist < self.match_dist_thres or \
                                (('icdar2013' in dataset_name or 'icdar2015' in dataset_name) and lexicon_type == 0):
                                obj["text"] = matched_text
                            objects.append(obj)
                        gt_item["objects"] = objects
                    items.append(gt_item)
                except Exception:
                    import traceback
                    traceback.print_exc()
                    continue
        # Convert to dict for O(1) lookup by id
        return {item['id']: item for item in items}
    
    def match_objects_by_patch(self, gt_objects, eval_objects, width, height, method='center', is_wordspotting=False, score_thres=0.85):
        matches = []

        if len(gt_objects) == 0:
            valid_pred_nums = [eval_object['score'] >= score_thres and (not is_need_ignore(eval_object.get("content", ""), is_wordspotting)) for eval_object in eval_objects].count(True)
            return [], 0, valid_pred_nums
        elif len(eval_objects) == 0:
            valid_gt_nums = [(not is_need_ignore(gt_object.get("text", ""), is_wordspotting)) for gt_object in gt_objects].count(True)
            return [], valid_gt_nums, 0

        # ------ Extract GT reference patches ------
        # 保存原始索引，因为 gt_patches 可能只包含部分 gt_objects
        gt_patches = []
        gt_patch_indices = []  # 保存每个gt_patch在原始gt_objects中的索引
        for idx, gt in enumerate(gt_objects):
            gt_patch = gt.get("patches", None)
            if gt_patch is not None:
                gt_patches.append(gt_patch)
                gt_patch_indices.append(idx)

        # If no objects with patches, return early
        if len(gt_patches) == 0:
            valid_gt_nums = [(not is_need_ignore(gt_object.get("text", ""), is_wordspotting)) for gt_object in gt_objects].count(True)
            valid_pred_nums = [eval_object['score'] >= score_thres and (not is_need_ignore(eval_object.get("content", ""), is_wordspotting)) for eval_object in eval_objects].count(True)
            return [], valid_gt_nums, valid_pred_nums

        # 初始化距离矩阵
        dist_array = np.full((len(gt_patches), len(eval_objects)), inf, dtype=np.float32)

        for j, eval_object in enumerate(eval_objects):
            eval_patch = eval_object.get("vt", None)
            eval_text = eval_object.get("content", "")
            pred_score = eval_object.get("score", 0.0)

            # 过滤低置信度和需要忽略的预测
            if pred_score < score_thres:
                continue  # dist_array[:, j] 已经是 inf
            if is_need_ignore(eval_text, is_wordspotting):
                continue  # dist_array[:, j] 已经是 inf
            if eval_patch is None:
                continue  # dist_array[:, j] 已经是 inf

            vrt_id = self._vt_id(eval_patch)
            for i, gt_patch in enumerate(gt_patches):
                orig_idx = gt_patch_indices[i]  # 获取原始gt_objects中的索引
                gt_text = gt_objects[orig_idx].get("text", "")

                # 过滤需要忽略的GT
                if is_need_ignore(gt_text, is_wordspotting):
                    continue  # dist_array[i, j] 已经是 inf

                if vrt_id not in gt_patch:
                    continue  # dist_array[i, j] 已经是 inf，没有匹配的patch

                # 计算编辑距离作为匹配分数
                dist_array[i, j] = edit_distance(gt_text, eval_text)

        # Build list of all possible (GT, Pred) matches with their distances
        # 注意：这里使用 gt_patch_indices 的长度（gt_patches的长度），而不是 gt_objects
        all_matches = []
        for i in range(len(gt_patches)):
            for j in range(len(eval_objects)):
                dist = dist_array[i, j]
                if dist != inf:  # Valid match
                    orig_idx = gt_patch_indices[i]  # 使用原始索引
                    all_matches.append((orig_idx, j, dist))

        # Sort by distance (ascending) and perform greedy one-to-one matching
        all_matches.sort(key=lambda x: x[2])
        matched_gt_indices = set()
        matched_pred_indices = set()
        matches = []

        for gt_idx, pred_idx, dist in all_matches:
            if gt_idx not in matched_gt_indices and pred_idx not in matched_pred_indices:
                matches.append((gt_objects[gt_idx], eval_objects[pred_idx]))
                matched_gt_indices.add(gt_idx)
                matched_pred_indices.add(pred_idx)

        # Valid GTs: Count all GTs that are not ignored (not just those with matches)
        valid_gt_nums = [(not is_need_ignore(gt_object.get("text", ""), is_wordspotting))
                         for gt_object in gt_objects].count(True)
        # Valid predictions: Count predictions with score >= threshold (before filtering)
        valid_pred_nums = [eval_object['score'] >= score_thres and (not is_need_ignore(eval_object.get("content", ""), is_wordspotting)) for eval_object in eval_objects].count(True)

        return matches, valid_gt_nums, valid_pred_nums 
    
    def _vt_id(self, token_str) -> int:
        # ponytail: accept legacy <|VRT_|> from PaDT checkpoints
        return int(token_str.replace('<|VT_', '').replace('<|VRT_', '').replace('|>', ''))

    def _process_single_image(self, item_id, gt_item, eval_items_dict, score_thres, dataset_name, lexicon_type, lexicons, pairs, is_wordspotting):
        """Process a single image and return its evaluation metrics."""
        eval_item = eval_items_dict.get(item_id)
        img_w, img_h = gt_item.get('size', (None, None))
        gt_objects = gt_item.get('objects', [])
        eval_objects = eval_item.get('objects', []) if eval_item else []

        # Initialize result counters for this image
        result = {
            'total_gt': 0,
            'total_pred': 0,
            'tp_det': 0,
            'tp_e2e': 0,
            'recog_exact_matches': 0,
            'recog_total_matches': 0,
            'recog_edit_sum': 0.0
        }

        matched, num_gts, num_preds = self.match_objects_by_patch(
            gt_objects, eval_objects, img_w, img_h,
            method=self.match_method, is_wordspotting=is_wordspotting, score_thres=score_thres
        )

        if not matched:
            result['total_gt'] = num_gts
            result['total_pred'] = num_preds
            return result

        result['total_gt'] = num_gts
        result['total_pred'] = num_preds
        result['tp_det'] = len(matched)

        for gt_obj, eval_obj in matched:
            pred_text = eval_obj.get('content') or ''
            gt_text = gt_obj.get('text') or ''

            if self.with_lexicon:
                if lexicon_type == 2:
                    lexicon = lexicons[item_id - 1]
                    pair = pairs[item_id - 1]
                else:
                    lexicon = lexicons
                    pair = pairs

                match_word, match_dist = find_match_word(pred_text, lexicon, pair)
                if match_dist < self.match_dist_thres or \
                    (('icdar2013' in dataset_name or 'icdar2015' in dataset_name) and lexicon_type == 0):
                        pred_text = match_word

            result['recog_total_matches'] += 1
            if normalize_text(pred_text) == normalize_text(gt_text):
                result['recog_exact_matches'] += 1
                result['tp_e2e'] += 1

            edv = edit_distance(pred_text, gt_text)
            maxlen = max(1, max(len(pred_text), len(gt_text)))
            result['recog_edit_sum'] += (edv / maxlen)

        return result


    def eval(self, dataset_name, gt_items_dict, eval_items, score_thres, lexicon_type, lexicons, pairs, is_wordspotting):
        total_gt = 0
        total_pred = 0
        tp_det = 0
        tp_e2e = 0
        recog_exact_matches = 0
        recog_total_matches = 0
        recog_edit_sum = 0.0

        # Convert eval_items to dict for O(1) lookup
        eval_items_dict = {item['id']: item for item in eval_items}

        # Prepare arguments for processing
        tasks = [
            (self, item_id, gt_item, eval_items_dict, score_thres,
             dataset_name, lexicon_type, lexicons, pairs, is_wordspotting)
            for item_id, gt_item in gt_items_dict.items()
        ]

        # Process tasks: use for loop in debug mode, multiprocessing otherwise
        all_results = []

        if self.debug:
            # Debug mode: simple for loop without multiprocessing
            for task in tqdm(tasks, desc=f"  Processing {dataset_name}", unit="img", leave=False):
                result = self._process_single_image(
                    task[1], task[2], task[3], task[4],
                    task[5], task[6], task[7], task[8], task[9]
                )
                all_results.append(result)
        else:
            # Normal mode: use ProcessPoolExecutor for parallel processing
            with ProcessPoolExecutor(max_workers=self.num_workers) as executor:
                # Submit all tasks
                future_to_item = {
                    executor.submit(_process_single_image_wrapper, task): task[1]  # task[1] is item_id
                    for task in tasks
                }

                # Collect results as they complete with progress bar
                for future in tqdm(as_completed(future_to_item), total=len(future_to_item),
                                   desc=f"  Processing {dataset_name}", unit="img", leave=False):
                    try:
                        result = future.result()
                        all_results.append(result)
                    except Exception as e:
                        item_id = future_to_item[future]
                        print(f"[Error] Failed to process image {item_id}: {e}")

        # Aggregate results from all processes
        for result in all_results:
            total_gt += result['total_gt']
            total_pred += result['total_pred']
            tp_det += result['tp_det']
            tp_e2e += result['tp_e2e']
            recog_exact_matches += result['recog_exact_matches']
            recog_total_matches += result['recog_total_matches']
            recog_edit_sum += result['recog_edit_sum']

        recog_exact_rate = recog_exact_matches / recog_total_matches if recog_total_matches > 0 else 0.0
        recog_edit_avg = recog_edit_sum / recog_total_matches if recog_total_matches > 0 else 0.0

        # Detection metrics
        precision_det = tp_det / total_pred if total_pred > 0 else 0.0
        recall_det = tp_det / total_gt if total_gt > 0 else 0.0
        f1_det = 2 * precision_det * recall_det / (precision_det + recall_det) if (precision_det + recall_det) > 0 else 0.0

        # E2E metrics
        precision_e2e = tp_e2e / total_pred if total_pred > 0 else 0.0
        recall_e2e = tp_e2e / total_gt if total_gt > 0 else 0.0
        f1_e2e = 2 * precision_e2e * recall_e2e / (precision_e2e + recall_e2e) if (precision_e2e + recall_e2e) > 0 else 0.0

        return {
            'total_gt': total_gt,
            'total_pred': total_pred,
            'tp_det': tp_det,
            'tp_e2e': tp_e2e,
            'precision_det': precision_det,
            'recall_det': recall_det,
            'f1_det': f1_det,
            'recog_exact_rate': recog_exact_rate,
            'recog_edit_avg': recog_edit_avg,
            'precision_e2e': precision_e2e,
            'recall_e2e': recall_e2e,
            'f1_e2e': f1_e2e
        }
        
    def save_metrics(self, metrics):
        
        output_root = Path(self.output_root) / self.exp_name / self.time_stamp
        config_path = output_root / 'config.json'
        metrics_path = output_root / 'metrics.json'
        output_root.mkdir(parents=True, exist_ok=True)
        
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump({
                'task': self.task,
                'match_method': self.match_method,
                'coords_format': self.coords_format,
                'with_lexicon': self.with_lexicon,
                'lexicon_type': self.lexicon_type,
                'match_dist_thres': self.match_dist_thres
            }, f, indent=4)
            
        with open(metrics_path, 'w', encoding='utf-8') as f:
            json.dump(metrics, f, indent=4)

    def run(self, eval_outputs, datasets='all'):
        data_files = gather_datasets(datasets, self.dataset_root)
            
        print("<<Point-based Evaluation Configuration>>")
        print(f"  Task: {self.task}")
        print(f"  Datasets: {datasets}")
        print(f"  Exp Name: {self.exp_name}")
        print(f"  Coords Format: {self.coords_format}")
        print(f"  With Lexicon: {self.with_lexicon}")
        print(f"  Lexicon Type: {self.lexicon_type}")
        print(f"  Match Edit Distance Threshold: {self.match_dist_thres}")

        dataset_metrics = defaultdict(list)

        for data_file in data_files:
            data_file = Path(data_file)
            dataset_name = data_file.parent.parent.name
            
            if self.with_lexicon:
                lexicon_paths, pair_paths, is_wordspotting, lexicon_type = get_lexicon_path(self.lexicon_root, self.lexicon_type, dataset_name)
                lexicon_path = lexicon_paths[lexicon_type]
                pair_path = pair_paths[lexicon_type]
                lexicons = read_lexicon(lexicon_path)
                pairs = read_pair(pair_path)
            else:
                lexicons = None; pairs = None; is_wordspotting = False; lexicon_type = 0
                
            print(f"\nEvaluating dataset: {dataset_name}")
            
            eval_items = eval_outputs.get(dataset_name, [])
            if not eval_items:
                print(f"No evaluation items found for dataset: {dataset_name}")
                continue
            
            with open(data_file, 'r', encoding='utf-8') as f:
                gt_items = self.load_gts(data_file, dataset_name, lexicons, pairs, is_wordspotting, lexicon_type)

            # Check for missing predictions
            eval_ids = set(item['id'] for item in eval_items)
            gt_ids = set(gt_items.keys())
            missing_ids = gt_ids - eval_ids
            if missing_ids:
                print(f"[Warning] {len(missing_ids)}/{len(gt_ids)} images have no predictions (will be evaluated with 0 predictions)")
                if len(missing_ids) <= 10:
                    print(f"  Missing image IDs: {sorted(missing_ids)}")
                else:
                    print(f"  First 10 missing image IDs: {sorted(list(missing_ids))[:10]}")

            # --- Modified Logic: Iterate thresholds but accumulate best ---
            all_threshold_results = []

            for score_thres in tqdm(self.score_thres_list, desc=f"  Evaluating thresholds ({dataset_name})", unit="thres", leave=False):
                # print(f"  Processing Score Threshold: {score_thres} ...", end='\r')
                metrics = {
                    'score_thres': score_thres
                }
                metrics.update(self.eval(dataset_name, gt_items, eval_items, score_thres=score_thres, lexicon_type=lexicon_type, lexicons=lexicons, pairs=pairs, is_wordspotting=is_wordspotting))
                all_threshold_results.append(metrics)
            
            # Select best metrics based on task priority
            best_metrics = None
            if not all_threshold_results:
                continue

            if self.task in ['end2end', 'all']:
                # Maximize E2E F1
                best_metrics = max(all_threshold_results, key=lambda x: x['f1_e2e'])
            elif self.task == 'detection':
                # Maximize Detection F1
                best_metrics = max(all_threshold_results, key=lambda x: x['f1_det'])
            elif self.task == 'recognition':
                # Maximize Recognition Exact Rate
                best_metrics = max(all_threshold_results, key=lambda x: x['recog_exact_rate'])
            else:
                # Fallback to last or first if undefined
                best_metrics = all_threshold_results[0]
            
            # Print Final Best Results
            metrics = best_metrics
            print(f'\n[Eval][{dataset_name}] Best result at score_thres: {metrics["score_thres"]}')
            print(f'[Eval][{dataset_name}] GT Patches: {metrics["total_gt"]}  Pred Patches: {metrics["total_pred"]}')
            
            if self.task in ['detection', 'all']:
                print(f'[Eval][{dataset_name}] Detection TP: {metrics["tp_det"]}')
                print(f'[Eval][{dataset_name}] Detection Precision: {metrics["precision_det"]:.4f}')
                print(f'[Eval][{dataset_name}] Detection Recall: {metrics["recall_det"]:.4f}')
                print(f'[Eval][{dataset_name}] Detection F1: {metrics["f1_det"]:.4f}')

            if self.task in ['recognition', 'all']:
                print(f'[Eval][{dataset_name}] Recognition exact-match rate: {metrics["recog_exact_rate"]:.4f}')
                print(f'[Eval][{dataset_name}] Recognition avg edit-distance: {metrics["recog_edit_avg"]:.4f}')

            if self.task in ['end2end', 'all']:
                print(f'[Eval][{dataset_name}] E2E TP: {metrics["tp_e2e"]}')
                print(f'[Eval][{dataset_name}] E2E Precision: {metrics["precision_e2e"]:.4f}')
                print(f'[Eval][{dataset_name}] E2E Recall: {metrics["recall_e2e"]:.4f}')
                print(f'[Eval][{dataset_name}] E2E F1: {metrics["f1_e2e"]:.4f}')

            dataset_metrics[dataset_name].append(best_metrics)

            dataset_metrics[dataset_name].append(best_metrics)

        self.save_metrics(dataset_metrics)

class SpotBezierEvaluator:
    def __init__(self, args):
        self.output_root = args.output_root
        self.exp_name = args.exp_name
        self.time_stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.dataset_root = args.dataset_root
        self.task = args.task
        self.match_method = args.match_method
        self.coords_format = args.coords_format
        self.with_lexicon = args.with_lexicon
        self.lexicon_root = args.lexicon_root
        self.lexicon_type = args.lexicon_type
        self.match_dist_thres = args.match_dist_thres
        self.iou_thres = getattr(args, 'iou_thres', 0.5)
        self.bezier_num_samples = getattr(args, 'bezier_num_samples', 10)
        self.score_thres_list = args.score_thres_list
        self.num_workers = getattr(args, 'num_workers', 16)  # Default to 16 workers
        self.debug = getattr(args, 'debug', False)  # Debug mode flag

        if self.lexicon_type == 0:
            self.with_lexicon = False

        if self.debug:
            self.num_workers = 1

    def _safe_polygon(self, points):
        """修复几何鲁棒性：处理自交或无效形状，确保计算不崩溃"""
        try:
            if points is None or len(points) < 3: return None
            poly = Polygon(points)
            if not poly.is_valid:
                poly = poly.buffer(0) # 自动修复简单的自交问题
            return poly if poly.area > 1e-5 else None
        except Exception:
            return None

    def _get_poly_points_from_position(self, position, width, height):
        """将 8 点坐标转换为闭合多边形顶点"""
        if position is None or len(position) != 8: return None
        upper = position[:4]
        lower = position[4:]
        if self.coords_format == 'relative':
            upper = [[p[0]*width, p[1]*height] for p in upper]
            lower = [[p[0]*width, p[1]*height] for p in lower]
        # 顺时针闭合路径 (Upper + Reversed Lower)
        return upper + lower[::-1]

    def load_gts(self, path, dataset_name, lexicons=None, pairs=None, is_wordspotting=False, lexicon_type=None):
        if lexicon_type is None: lexicon_type = self.lexicon_type
        items = []
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line: continue
                try:
                    gt_item = json.loads(line)
                    if self.with_lexicon and lexicon_type != 2:
                        valid_objs = []
                        for obj in gt_item.get("objects", []):
                            txt = obj.get("text", "")
                            
                            if is_wordspotting and not include_in_dictionary(txt): continue
                            m_text, m_dist = find_match_word(txt, lexicons, pairs)
                            if m_dist < self.match_dist_thres or (('icdar' in dataset_name.lower()) and lexicon_type == 0):
                                obj["text"] = m_text
                            valid_objs.append(obj)
                        gt_item["objects"] = valid_objs
                    items.append(gt_item)
                except Exception: continue
        return {item['id']: item for item in items}

    def _process_single_image(self, item_id, gt_item, eval_items_dict, score_thres, dataset_name, lexicon_type, lexicons, pairs, is_wordspotting):
        eval_item = eval_items_dict.get(item_id)
        img_w, img_h = gt_item.get('size', (1, 1))
        gt_objects = gt_item.get('objects', [])
        eval_objects = eval_item.get('objects', []) if eval_item else []

        # 核心匹配逻辑：获取此图像下的匹配对
        matched, num_gts, num_preds = self.match_objects_by_polygon_iou(
            gt_objects, eval_objects, img_w, img_h, is_wordspotting, score_thres
        )

        res = {
            'total_gt': num_gts, 
            'total_pred': num_preds, 
            'tp_det': len(matched), 
            'tp_e2e': 0, 
            'recog_exact_matches': 0, 
            'recog_total_matches': 0, 
            'recog_edit_sum': 0.0
        }

        for gt_obj, eval_obj, iou in matched:
            pred_text = eval_obj.get('content') or ''
            gt_text = gt_obj.get('text') or ''
            
            # Lexicon 修正
            if self.with_lexicon:
                lex = lexicons[item_id-1] if lexicon_type == 2 else lexicons
                pr = pairs[item_id-1] if lexicon_type == 2 else pairs
                m_word, m_dist = find_match_word(pred_text, lex, pr)
                if m_dist < self.match_dist_thres or (('icdar' in dataset_name.lower()) and lexicon_type == 0):
                    pred_text = m_word
            
            res['recog_total_matches'] += 1
            if normalize_text(pred_text) == normalize_text(gt_text):
                res['recog_exact_matches'] += 1
                res['tp_e2e'] += 1
            
            # 计算编辑距离得分
            edv = edit_distance(pred_text, gt_text)
            maxlen = max(1, len(pred_text), len(gt_text))
            res['recog_edit_sum'] += (edv / maxlen)
            
        return res

    def match_objects_by_polygon_iou(self, gt_objects, eval_objects, width, height, is_wordspotting=False, score_thres=0.85):
        """核心修复：预过滤有效预测，确保矩阵对齐"""
        valid_preds = [o for o in eval_objects if o.get('score', 0) >= score_thres and not is_need_ignore(o.get('content',''), is_wordspotting)]
        valid_gts = [o for o in gt_objects if not is_need_ignore(o.get('text',''), is_wordspotting)]

        if not valid_gts: return [], 0, 0
        if not valid_preds: return [], len(valid_gts), 0

        # 构造 GT 多边形
        gt_polys = []
        for g in valid_gts:
            pts = bezier_to_polygon(g["bezier_pts"], self.bezier_num_samples)
            gt_polys.append(self._safe_polygon(pts))

        # 构造预测多边形
        pred_polys = []
        for p in valid_preds:
            pts = self._get_poly_points_from_position(p.get("position"), width, height)
            pred_polys.append(self._safe_polygon(pts))

        # 计算 IoU 矩阵
        scores = np.zeros((len(gt_polys), len(pred_polys)))
        for i, gp in enumerate(gt_polys):
            if gp is None: continue
            for j, pp in enumerate(pred_polys):
                if pp is None: continue
                try:
                    inter = gp.intersection(pp).area
                    union = gp.area + pp.area - inter
                    scores[i, j] = inter / union if union > 0 else 0
                except: scores[i, j] = 0

        # 贪心匹配逻辑 (Greedy Match)
        matches = []
        indices = np.where(scores >= self.iou_thres)
        possible_matches = sorted(zip(indices[0], indices[1], scores[indices]), key=lambda x: x[2], reverse=True)
        
        used_g, used_p = set(), set()
        for g_idx, p_idx, iou in possible_matches:
            if g_idx not in used_g and p_idx not in used_p:
                matches.append((valid_gts[g_idx], valid_preds[p_idx], float(iou)))
                used_g.add(g_idx)
                used_p.add(p_idx)

        return matches, len(valid_gts), len(valid_preds)

    def eval(self, dataset_name, gt_items_dict, eval_items, score_thres, lexicon_type, lexicons, pairs, is_wordspotting):
        """修复：适配多进程调用"""
        eval_items_dict = {item['id']: item for item in eval_items}

        # 封装任务参数 - 必须展开为独立参数以适配 wrapper
        tasks = [
            (self, item_id, gt_item, eval_items_dict, score_thres,
             dataset_name, lexicon_type, lexicons, pairs, is_wordspotting)
            for item_id, gt_item in gt_items_dict.items()
        ]

        all_results = []
        if self.debug:
            # Debug mode: simple for loop
            for task in tqdm(tasks, desc=f"  Eval {dataset_name}", unit="img", leave=False):
                self, item_id, gt_item, eval_items_dict, score_thres, dataset_name, lexicon_type, lexicons, pairs, is_wordspotting = task
                all_results.append(self._process_single_image(
                    item_id, gt_item, eval_items_dict, score_thres,
                    dataset_name, lexicon_type, lexicons, pairs, is_wordspotting
                ))
        else:
            # Normal mode: use multiprocessing
            with ProcessPoolExecutor(max_workers=self.num_workers) as executor:
                futures = [executor.submit(_process_single_image_wrapper, t) for t in tasks]
                for f in tqdm(as_completed(futures), total=len(futures), desc=f"  Eval {dataset_name}", unit="img", leave=False):
                    try:
                        all_results.append(f.result())
                    except Exception as e:
                        print(f"[Error] Subprocess failed: {e}")

        # 汇总
        summary = {
            'total_gt': sum(r['total_gt'] for r in all_results),
            'total_pred': sum(r['total_pred'] for r in all_results),
            'tp_det': sum(r['tp_det'] for r in all_results),
            'tp_e2e': sum(r['tp_e2e'] for r in all_results),
            'recog_exact_matches': sum(r['recog_exact_matches'] for r in all_results),
            'recog_total_matches': sum(r['recog_total_matches'] for r in all_results),
            'recog_edit_sum': sum(r['recog_edit_sum'] for r in all_results),
        }

        # 计算指标
        recog_total = summary['recog_total_matches']
        metrics = {
            'recog_exact_rate': summary['recog_exact_matches'] / recog_total if recog_total > 0 else 0.0,
            'recog_edit_avg': summary['recog_edit_sum'] / recog_total if recog_total > 0 else 0.0,
        }
        
        def calc_f1(tp, n_pred, n_gt):
            p = tp / n_pred if n_pred > 0 else 0.0
            r = tp / n_gt if n_gt > 0 else 0.0
            f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
            return p, r, f

        p_det, r_det, f_det = calc_f1(summary['tp_det'], summary['total_pred'], summary['total_gt'])
        p_e2e, r_e2e, f_e2e = calc_f1(summary['tp_e2e'], summary['total_pred'], summary['total_gt'])

        metrics.update({
            'precision_det': p_det, 'recall_det': r_det, 'f1_det': f_det,
            'precision_e2e': p_e2e, 'recall_e2e': r_e2e, 'f1_e2e': f_e2e,
            **summary
        })
        return metrics
        
    def save_metrics(self, metrics):
        
        output_root = Path(self.output_root) / self.exp_name / self.time_stamp
        config_path = output_root / 'config.json'
        metrics_path = output_root / 'metrics.json'
        output_root.mkdir(parents=True, exist_ok=True)
        
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump({
                'task': self.task,
                'match_method': self.match_method,
                'coords_format': self.coords_format,
                'with_lexicon': self.with_lexicon,
                'lexicon_type': self.lexicon_type,
                'match_dist_thres': self.match_dist_thres
            }, f, indent=4)
            
        with open(metrics_path, 'w', encoding='utf-8') as f:
            json.dump(metrics, f, indent=4)

    def run(self, eval_outputs, datasets='all'):
        data_files = gather_datasets(datasets, self.dataset_root)

        print("<<Bezier Polygon IoU Evaluation Configuration>>")
        print(f"  Task: {self.task}")
        print(f"  Datasets: {datasets}")
        print(f"  Exp Name: {self.exp_name}")
        print(f"  Match Method: polygon_iou")
        print(f"  Coords Format: {self.coords_format}")
        print(f"  With Lexicon: {self.with_lexicon}")
        print(f"  Lexicon Type: {self.lexicon_type}")
        print(f"  IoU Threshold: {self.iou_thres}")
        print(f"  Bezier Num Samples: {self.bezier_num_samples}")
        print(f"  Match Edit Distance Threshold: {self.match_dist_thres}")

        dataset_metrics = defaultdict(list)

        for data_file in data_files:
            data_file = Path(data_file)
            dataset_name = data_file.parent.parent.name
            
            if self.with_lexicon:
                lexicon_paths, pair_paths, is_wordspotting, lexicon_type = get_lexicon_path(self.lexicon_root, self.lexicon_type, dataset_name)
                lexicon_path = lexicon_paths[lexicon_type]
                pair_path = pair_paths[lexicon_type]
                lexicons = read_lexicon(lexicon_path)
                pairs = read_pair(pair_path)
            else:
                lexicons = None; pairs = None; is_wordspotting = False; lexicon_type = 0
                
            print(f"\nEvaluating dataset: {dataset_name}")
            
            eval_items = eval_outputs.get(dataset_name, [])
            if not eval_items:
                print(f"No evaluation items found for dataset: {dataset_name}")
                continue
            
            with open(data_file, 'r', encoding='utf-8') as f:
                gt_items = self.load_gts(data_file, dataset_name, lexicons, pairs, is_wordspotting, lexicon_type)

            # Check for missing predictions
            eval_ids = set(item['id'] for item in eval_items)
            gt_ids = set(gt_items.keys())
            missing_ids = gt_ids - eval_ids
            if missing_ids:
                print(f"[Warning] {len(missing_ids)}/{len(gt_ids)} images have no predictions (will be evaluated with 0 predictions)")
                if len(missing_ids) <= 10:
                    print(f"  Missing image IDs: {sorted(missing_ids)}")
                else:
                    print(f"  First 10 missing image IDs: {sorted(list(missing_ids))[:10]}")

            # --- Modified Logic: Iterate thresholds but accumulate best ---
            all_threshold_results = []

            for score_thres in tqdm(self.score_thres_list, desc=f"  Evaluating thresholds ({dataset_name})", unit="thres", leave=False):
                # print(f"  Processing Score Threshold: {score_thres} ...", end='\r')
                metrics = {
                    'score_thres': score_thres
                }
                metrics.update(self.eval(dataset_name, gt_items, eval_items, score_thres=score_thres, lexicon_type=lexicon_type, lexicons=lexicons, pairs=pairs, is_wordspotting=is_wordspotting))
                all_threshold_results.append(metrics)
            
            # Select best metrics based on task priority
            best_metrics = None
            if not all_threshold_results:
                continue

            if self.task in ['end2end', 'all']:
                # Maximize E2E F1
                best_metrics = max(all_threshold_results, key=lambda x: x['f1_e2e'])
            elif self.task == 'detection':
                # Maximize Detection F1
                best_metrics = max(all_threshold_results, key=lambda x: x['f1_det'])
            elif self.task == 'recognition':
                # Maximize Recognition Exact Rate
                best_metrics = max(all_threshold_results, key=lambda x: x['recog_exact_rate'])
            else:
                # Fallback to last or first if undefined
                best_metrics = all_threshold_results[0]
            
            # Print Final Best Results
            metrics = best_metrics
            print(f'\n[Eval][{dataset_name}] Best result at score_thres: {metrics["score_thres"]}')
            print(f'[Eval][{dataset_name}] GT Beizers: {metrics["total_gt"]}  Pred Beziers: {metrics["total_pred"]}')
            
            if self.task in ['detection', 'all']:
                print(f'[Eval][{dataset_name}] Detection TP: {metrics["tp_det"]}')
                print(f'[Eval][{dataset_name}] Detection Precision: {metrics["precision_det"]:.4f}')
                print(f'[Eval][{dataset_name}] Detection Recall: {metrics["recall_det"]:.4f}')
                print(f'[Eval][{dataset_name}] Detection F1: {metrics["f1_det"]:.4f}')

            if self.task in ['recognition', 'all']:
                print(f'[Eval][{dataset_name}] Recognition exact-match rate: {metrics["recog_exact_rate"]:.4f}')
                print(f'[Eval][{dataset_name}] Recognition avg edit-distance: {metrics["recog_edit_avg"]:.4f}')

            if self.task in ['end2end', 'all']:
                print(f'[Eval][{dataset_name}] E2E TP: {metrics["tp_e2e"]}')
                print(f'[Eval][{dataset_name}] E2E Precision: {metrics["precision_e2e"]:.4f}')
                print(f'[Eval][{dataset_name}] E2E Recall: {metrics["recall_e2e"]:.4f}')
                print(f'[Eval][{dataset_name}] E2E F1: {metrics["f1_e2e"]:.4f}')

            dataset_metrics[dataset_name].append(best_metrics)
                
        self.save_metrics(dataset_metrics)

class SpotSinglePointEvaluator:
    def __init__(self, args):
        self.output_root = args.output_root
        self.exp_name = args.exp_name
        self.time_stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.dataset_root = args.dataset_root
        self.task = args.task
        self.match_method = args.match_method
        self.coords_format = args.coords_format
        self.with_lexicon = args.with_lexicon
        self.lexicon_root = args.lexicon_root
        self.lexicon_type = args.lexicon_type
        self.match_dist_thres = args.match_dist_thres
        self.score_thres_list = args.score_thres_list
        self.num_workers = getattr(args, 'num_workers', 16)  # Default to 16 workers
        self.debug = getattr(args, 'debug', False)  # Debug mode flag

        if self.lexicon_type == 0:
            self.with_lexicon = False # disable for global lexicon type 0

        # Disable multiprocessing in debug mode
        if self.debug:
            self.num_workers = 1
            
        
    def load_gts(self, path, dataset_name, lexicons=None, pairs=None, is_wordspotting=False, lexicon_type=None):
        """
        Load ground truth annotations from file.

        Args:
            lexicon_type: Use this parameter instead of self.lexicon_type for consistency
                         If None, falls back to self.lexicon_type
        """
        if lexicon_type is None:
            lexicon_type = self.lexicon_type

        items = []

        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    gt_item = json.loads(line)
                    if self.with_lexicon and lexicon_type != 2:
                        objects = []
                        for obj in gt_item.get("objects", []):
                            rec = obj.get("text", "")
                            if is_wordspotting:
                                if include_in_dictionary(rec) == False:
                                    continue
                                else:
                                    rec = norm_transcription(rec)
                            matched_text, matched_dist = find_match_word(obj.get("text", ""), lexicons, pairs)
                            if matched_dist < self.match_dist_thres or \
                                (('icdar2013' in dataset_name or 'icdar2015' in dataset_name) and lexicon_type == 0):
                                obj["text"] = matched_text
                            objects.append(obj)
                        gt_item["objects"] = objects
                    items.append(gt_item)
                except Exception:
                    import traceback
                    traceback.print_exc()
                    continue
        # Convert to dict for O(1) lookup by id
        return {item['id']: item for item in items}
    
    def match_objects_by_point(self, gt_objects, eval_objects, width, height, method='center', is_wordspotting=False, score_thres=0.85):
        matches = []
        
        gt_coords = []
        
        if len(gt_objects) == 0:
            valid_pred_nums = [eval_object['score'] >= score_thres for eval_object in eval_objects].count(True)
            return [], 0, 0
        elif len(eval_objects) == 0:
            valid_gt_nums = [(not is_need_ignore(gt_object.get("text", ""), is_wordspotting)) for gt_object in gt_objects].count(True)
            return [], valid_gt_nums, 0
        
        # ------ Extract GT reference points ------
        for gt in gt_objects:
            
            bezier = gt["bezier_pts"]

            tl = (bezier[0], bezier[1])
            tr = (bezier[6], bezier[7])
            bl = (bezier[8], bezier[9])
            br = (bezier[14], bezier[15])
            
            center = get_bezier_point(bezier, t=0.5)
            

            if method == "center":
                gt_coords.append(center)
            elif method == "tl":
                gt_coords.append(tl)
            elif method == "tr":
                gt_coords.append(tr)
            elif method == "bl":
                gt_coords.append(bl)
            elif method == "br":
                gt_coords.append(br)
            else:
                raise ValueError(f"Invalid matching method: {method}")

        # If no objects, return early
        if len(gt_coords) == 0:
            return [], 0, 0
    
        dist_array = np.zeros((len(gt_coords), len(eval_objects)), dtype=np.float32)
        for j, eval_object in enumerate(eval_objects):
            px, py = eval_object.get("position", (None, None))
            if px is None or py is None:
                continue
            if self.coords_format == 'relative':
                px, py = position_relative_to_absolute((px, py), width, height)
            
            for i, (gx, gy) in enumerate(gt_coords):
                dist = (px - gx) ** 2 + (py - gy) ** 2
                dist_array[i, j] = dist
                
        self.filter_dist_array(dist_array, gt_objects, eval_objects, is_wordspotting, score_thres)

        # Build list of all possible (GT, Pred) matches with their distances
        all_matches = []
        for i in range(len(gt_objects)):
            for j in range(len(eval_objects)):
                dist = dist_array[i, j]
                if dist != inf:  # Valid match
                    all_matches.append((i, j, dist))

        # Sort by distance (ascending) and perform greedy one-to-one matching
        all_matches.sort(key=lambda x: x[2])
        matched_gt_indices = set()
        matched_pred_indices = set()
        matches = []

        for gt_idx, pred_idx, dist in all_matches:
            if gt_idx not in matched_gt_indices and pred_idx not in matched_pred_indices:
                matches.append((gt_objects[gt_idx], eval_objects[pred_idx]))
                matched_gt_indices.add(gt_idx)
                matched_pred_indices.add(pred_idx)

        # Valid GTs: Count all GTs that are not ignored (not just those with matches)
        valid_gt_nums = [(not is_need_ignore(gt_object.get("text", ""), is_wordspotting))
                         for gt_object in gt_objects].count(True)
        # Valid predictions: Count predictions with score >= threshold (before filtering)
        valid_pred_nums = [eval_object['score'] >= score_thres and (not is_need_ignore(eval_object.get("content", ""), is_wordspotting)) for eval_object in eval_objects].count(True)

        return matches, valid_gt_nums, valid_pred_nums 
    
    def filter_dist_array(self, dist_array, gt_objects, eval_objects, is_wordspotting, score_thres):
        for j, eval_object in enumerate(eval_objects):
            for i, gt_object in enumerate(gt_objects):
                pred_score = eval_object.get("score", 0.0)
                gt_text = gt_object.get("text", "")
                pred_text = eval_object.get("content", "")
                ignore = is_need_ignore(gt_text, is_wordspotting) or is_need_ignore(pred_text, is_wordspotting)
                if ignore:
                    dist_array[i, j] = inf
                    continue
                if pred_score < score_thres:
                    dist_array[i, j] = inf
                    continue

        # filtered_matches = []
        # for gt_obj, eval_obj in matches:
        #     pred_score = eval_obj.get("score", 0.0)
        #     gt_text = gt_obj.get("text", "")
        #     ignore = is_need_ignore(gt_text, is_wordspotting)
        #     if ignore:
        #         valid_pred_nums -= 1
        #         valid_gt_nums -= 1
        #         continue
        #     if pred_score < score_thres:
        #         valid_pred_nums -= 1
        #         continue
        #     filtered_matches.append((gt_obj, eval_obj))
        # return filtered_matches, valid_gt_nums, valid_pred_nums

    def _process_single_image(self, item_id, gt_item, eval_items_dict, score_thres, dataset_name, lexicon_type, lexicons, pairs, is_wordspotting):
        """Process a single image and return its evaluation metrics."""
        eval_item = eval_items_dict.get(item_id)
        img_w, img_h = gt_item.get('size', (None, None))
        gt_objects = gt_item.get('objects', [])
        eval_objects = eval_item.get('objects', []) if eval_item else []

        # Initialize result counters for this image
        result = {
            'total_gt': 0,
            'total_pred': 0,
            'tp_det': 0,
            'tp_e2e': 0,
            'recog_exact_matches': 0,
            'recog_total_matches': 0,
            'recog_edit_sum': 0.0
        }

        matched, num_gts, num_preds = self.match_objects_by_point(
            gt_objects, eval_objects, img_w, img_h,
            method=self.match_method, is_wordspotting=is_wordspotting, score_thres=score_thres
        )

        if not matched:
            result['total_gt'] = num_gts
            result['total_pred'] = num_preds
            return result

        result['total_gt'] = num_gts
        result['total_pred'] = num_preds
        result['tp_det'] = len(matched)

        for gt_obj, eval_obj in matched:
            pred_text = eval_obj.get('content') or ''
            gt_text = gt_obj.get('text') or ''

            if self.with_lexicon:
                if lexicon_type == 2:
                    lexicon = lexicons[item_id - 1]
                    pair = pairs[item_id - 1]
                else:
                    lexicon = lexicons
                    pair = pairs

                match_word, match_dist = find_match_word(pred_text, lexicon, pair)
                if match_dist < self.match_dist_thres or \
                    (('icdar2013' in dataset_name or 'icdar2015' in dataset_name) and lexicon_type == 0):
                        pred_text = match_word

            result['recog_total_matches'] += 1
            if normalize_text(pred_text) == normalize_text(gt_text):
                result['recog_exact_matches'] += 1
                result['tp_e2e'] += 1

            edv = edit_distance(pred_text, gt_text)
            maxlen = max(1, max(len(pred_text), len(gt_text)))
            result['recog_edit_sum'] += (edv / maxlen)

        return result


    def eval(self, dataset_name, gt_items_dict, eval_items, score_thres, lexicon_type, lexicons, pairs, is_wordspotting):
        total_gt = 0
        total_pred = 0
        tp_det = 0
        tp_e2e = 0
        recog_exact_matches = 0
        recog_total_matches = 0
        recog_edit_sum = 0.0

        # Convert eval_items to dict for O(1) lookup
        eval_items_dict = {item['id']: item for item in eval_items}

        # Prepare arguments for processing
        tasks = [
            (self, item_id, gt_item, eval_items_dict, score_thres,
             dataset_name, lexicon_type, lexicons, pairs, is_wordspotting)
            for item_id, gt_item in gt_items_dict.items()
        ]

        # Process tasks: use for loop in debug mode, multiprocessing otherwise
        all_results = []

        if self.debug:
            # Debug mode: simple for loop without multiprocessing
            for task in tqdm(tasks, desc=f"  Processing {dataset_name}", unit="img", leave=False):
                result = self._process_single_image(
                    task[1], task[2], task[3], task[4],
                    task[5], task[6], task[7], task[8], task[9]
                )
                all_results.append(result)
        else:
            # Normal mode: use ProcessPoolExecutor for parallel processing
            with ProcessPoolExecutor(max_workers=self.num_workers) as executor:
                # Submit all tasks
                future_to_item = {
                    executor.submit(_process_single_image_wrapper, task): task[1]  # task[1] is item_id
                    for task in tasks
                }

                # Collect results as they complete with progress bar
                for future in tqdm(as_completed(future_to_item), total=len(future_to_item),
                                   desc=f"  Processing {dataset_name}", unit="img", leave=False):
                    try:
                        result = future.result()
                        all_results.append(result)
                    except Exception as e:
                        item_id = future_to_item[future]
                        print(f"[Error] Failed to process image {item_id}: {e}")

        # Aggregate results from all processes
        for result in all_results:
            total_gt += result['total_gt']
            total_pred += result['total_pred']
            tp_det += result['tp_det']
            tp_e2e += result['tp_e2e']
            recog_exact_matches += result['recog_exact_matches']
            recog_total_matches += result['recog_total_matches']
            recog_edit_sum += result['recog_edit_sum']

        recog_exact_rate = recog_exact_matches / recog_total_matches if recog_total_matches > 0 else 0.0
        recog_edit_avg = recog_edit_sum / recog_total_matches if recog_total_matches > 0 else 0.0

        # Detection metrics
        precision_det = tp_det / total_pred if total_pred > 0 else 0.0
        recall_det = tp_det / total_gt if total_gt > 0 else 0.0
        f1_det = 2 * precision_det * recall_det / (precision_det + recall_det) if (precision_det + recall_det) > 0 else 0.0

        # E2E metrics
        precision_e2e = tp_e2e / total_pred if total_pred > 0 else 0.0
        recall_e2e = tp_e2e / total_gt if total_gt > 0 else 0.0
        f1_e2e = 2 * precision_e2e * recall_e2e / (precision_e2e + recall_e2e) if (precision_e2e + recall_e2e) > 0 else 0.0

        return {
            'total_gt': total_gt,
            'total_pred': total_pred,
            'tp_det': tp_det,
            'tp_e2e': tp_e2e,
            'precision_det': precision_det,
            'recall_det': recall_det,
            'f1_det': f1_det,
            'recog_exact_rate': recog_exact_rate,
            'recog_edit_avg': recog_edit_avg,
            'precision_e2e': precision_e2e,
            'recall_e2e': recall_e2e,
            'f1_e2e': f1_e2e
        }
        
    def save_metrics(self, metrics):
        
        output_root = Path(self.output_root) / self.exp_name / self.time_stamp
        config_path = output_root / 'config.json'
        metrics_path = output_root / 'metrics.json'
        output_root.mkdir(parents=True, exist_ok=True)
        
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump({
                'task': self.task,
                'match_method': self.match_method,
                'coords_format': self.coords_format,
                'with_lexicon': self.with_lexicon,
                'lexicon_type': self.lexicon_type,
                'match_dist_thres': self.match_dist_thres
            }, f, indent=4)
            
        with open(metrics_path, 'w', encoding='utf-8') as f:
            json.dump(metrics, f, indent=4)

    def run(self, eval_outputs, datasets='all'):
        data_files = gather_datasets(datasets, self.dataset_root)
            
        print("<<Point-based Evaluation Configuration>>")
        print(f"  Task: {self.task}")
        print(f"  Datasets: {datasets}")
        print(f"  Exp Name: {self.exp_name}")
        print(f"  Coords Format: {self.coords_format}")
        print(f"  With Lexicon: {self.with_lexicon}")
        print(f"  Lexicon Type: {self.lexicon_type}")
        print(f"  Match Edit Distance Threshold: {self.match_dist_thres}")

        dataset_metrics = defaultdict(list)

        for data_file in data_files:
            data_file = Path(data_file)
            dataset_name = data_file.parent.parent.name
            
            if self.with_lexicon:
                lexicon_paths, pair_paths, is_wordspotting, lexicon_type = get_lexicon_path(self.lexicon_root, self.lexicon_type, dataset_name)
                lexicon_path = lexicon_paths[lexicon_type]
                pair_path = pair_paths[lexicon_type]
                lexicons = read_lexicon(lexicon_path)
                pairs = read_pair(pair_path)
            else:
                lexicons = None; pairs = None; is_wordspotting = False; lexicon_type = 0
                
            print(f"\nEvaluating dataset: {dataset_name}")
            
            eval_items = eval_outputs.get(dataset_name, [])
            if not eval_items:
                print(f"No evaluation items found for dataset: {dataset_name}")
                continue
            
            with open(data_file, 'r', encoding='utf-8') as f:
                gt_items = self.load_gts(data_file, dataset_name, lexicons, pairs, is_wordspotting, lexicon_type)

            # Check for missing predictions
            eval_ids = set(item['id'] for item in eval_items)
            gt_ids = set(gt_items.keys())
            missing_ids = gt_ids - eval_ids
            if missing_ids:
                print(f"[Warning] {len(missing_ids)}/{len(gt_ids)} images have no predictions (will be evaluated with 0 predictions)")
                if len(missing_ids) <= 10:
                    print(f"  Missing image IDs: {sorted(missing_ids)}")
                else:
                    print(f"  First 10 missing image IDs: {sorted(list(missing_ids))[:10]}")

            # --- Modified Logic: Iterate thresholds but accumulate best ---
            all_threshold_results = []

            for score_thres in tqdm(self.score_thres_list, desc=f"  Evaluating thresholds ({dataset_name})", unit="thres", leave=False):
                # print(f"  Processing Score Threshold: {score_thres} ...", end='\r')
                metrics = {
                    'score_thres': score_thres
                }
                metrics.update(self.eval(dataset_name, gt_items, eval_items, score_thres=score_thres, lexicon_type=lexicon_type, lexicons=lexicons, pairs=pairs, is_wordspotting=is_wordspotting))
                all_threshold_results.append(metrics)
            
            # Select best metrics based on task priority
            best_metrics = None
            if not all_threshold_results:
                continue

            if self.task in ['end2end', 'all']:
                # Maximize E2E F1
                best_metrics = max(all_threshold_results, key=lambda x: x['f1_e2e'])
            elif self.task == 'detection':
                # Maximize Detection F1
                best_metrics = max(all_threshold_results, key=lambda x: x['f1_det'])
            elif self.task == 'recognition':
                # Maximize Recognition Exact Rate
                best_metrics = max(all_threshold_results, key=lambda x: x['recog_exact_rate'])
            else:
                # Fallback to last or first if undefined
                best_metrics = all_threshold_results[0]
            
            # Print Final Best Results
            metrics = best_metrics
            print(f'\n[Eval][{dataset_name}] Best result at score_thres: {metrics["score_thres"]}')
            print(f'[Eval][{dataset_name}] GT Points: {metrics["total_gt"]}  Pred Points: {metrics["total_pred"]}')
            
            if self.task in ['detection', 'all']:
                print(f'[Eval][{dataset_name}] Detection TP: {metrics["tp_det"]}')
                print(f'[Eval][{dataset_name}] Detection Precision: {metrics["precision_det"]:.4f}')
                print(f'[Eval][{dataset_name}] Detection Recall: {metrics["recall_det"]:.4f}')
                print(f'[Eval][{dataset_name}] Detection F1: {metrics["f1_det"]:.4f}')

            if self.task in ['recognition', 'all']:
                print(f'[Eval][{dataset_name}] Recognition exact-match rate: {metrics["recog_exact_rate"]:.4f}')
                print(f'[Eval][{dataset_name}] Recognition avg edit-distance: {metrics["recog_edit_avg"]:.4f}')

            if self.task in ['end2end', 'all']:
                print(f'[Eval][{dataset_name}] E2E TP: {metrics["tp_e2e"]}')
                print(f'[Eval][{dataset_name}] E2E Precision: {metrics["precision_e2e"]:.4f}')
                print(f'[Eval][{dataset_name}] E2E Recall: {metrics["recall_e2e"]:.4f}')
                print(f'[Eval][{dataset_name}] E2E F1: {metrics["f1_e2e"]:.4f}')

            dataset_metrics[dataset_name].append(best_metrics)
                
        self.save_metrics(dataset_metrics)


class SpotBoundingBoxEvaluator:
    def __init__(self, args):
        self.output_root = args.output_root
        self.exp_name = args.exp_name
        self.time_stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.dataset_root = args.dataset_root
        self.task = args.task
        self.coords_format = args.coords_format
        self.bbox_type = args.bbox_type
        self.with_lexicon = args.with_lexicon
        self.lexicon_root = args.lexicon_root
        self.lexicon_type = args.lexicon_type
        self.match_dist_thres = args.match_dist_thres
        self.iou_thres = args.iou_thres
        self.score_thres_list = args.score_thres_list
        self.num_workers = getattr(args, 'num_workers', 16)  # Default to 16 workers
        self.debug = getattr(args, 'debug', False)  # Debug mode flag

        # Disable multiprocessing in debug mode
        if self.debug:
            self.num_workers = 1
        
    def load_gts(self, path, dataset_name, lexicons=None, pairs=None, is_wordspotting=False, lexicon_type=None):
        """
        Load ground truth annotations from file.

        Args:
            lexicon_type: Use this parameter instead of self.lexicon_type for consistency
                         If None, falls back to self.lexicon_type
        """
        if lexicon_type is None:
            lexicon_type = self.lexicon_type

        items = []

        total_gt = 0
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue

                gt_item = json.loads(line)
                if self.with_lexicon and lexicon_type != 2:
                    objects = []
                    for obj in gt_item.get("objects", []):
                        rec = obj.get("text", "")
                        if is_wordspotting:
                            if include_in_dictionary(rec) == False:
                                continue
                            else:
                                rec = norm_transcription(rec)
                        matched_text, matched_dist = find_match_word(obj.get("text", ""), lexicons, pairs)
                        if matched_dist < self.match_dist_thres or \
                            (('icdar2013' in dataset_name or 'icdar2015' in dataset_name) and lexicon_type == 0):
                            obj["text"] = matched_text
                        objects.append(obj)
                        total_gt += 1
                    gt_item["objects"] = objects
                items.append(gt_item)

        # Convert to dict for O(1) lookup by id
        return {item['id']: item for item in items}
    
    def match_objects_by_iou(self, gt_objects, eval_objects, width, height, is_wordspotting=False, score_thres=0.85):
        matches = []
        
        gt_bboxes = []
        if len(gt_objects) == 0:
            valid_pred_nums = [eval_object['score'] >= score_thres and (not is_need_ignore(eval_object.get("content", ""), is_wordspotting)) for eval_object in eval_objects].count(True)
            return [], 0, 0
        elif len(eval_objects) == 0:
            valid_gt_nums = [(not is_need_ignore(gt_object.get("text", ""), is_wordspotting)) for gt_object in gt_objects].count(True)
            return [], valid_gt_nums, 0
        
        # ------ Extract GT reference points ------
        for gt in gt_objects:
            
            gt_bbox = gt["bbox"]
            gt_bboxes.append(gt_bbox)

    
        iou_array = np.zeros((len(gt_bboxes), len(eval_objects)), dtype=np.float32)
        for j, eval_object in enumerate(eval_objects):
            
            eval_bbox = eval_object.get("position", eval_object.get("bbox", (None, None, None, None)))
            for coord in eval_bbox:
                if coord is None:
                    iou_array[:, j] = - np.inf
            
            if self.bbox_type == 'cxcywh':
                eval_bbox = cxcywh_to_x1y1x2y2(eval_bbox)
            elif self.bbox_type == 'xywh':
                eval_bbox = xywh_to_x1y1x2y2(eval_bbox)
            elif self.bbox_type == 'xyxy':
                pass
            else:
                raise ValueError(f"Invalid bbox format: {self.bbox_type}")
            
            
            if self.coords_format == 'relative':
                eval_bbox = bbox_relative_to_absolute(eval_bbox, width, height)
            
            
            for i, gt_bbox in enumerate(gt_bboxes):
                iou = iou_xyxy(eval_bbox, gt_bbox)
                iou_array[i, j] = iou
                
        self.filter_iou_array(iou_array, gt_objects, eval_objects, is_wordspotting, score_thres)

        # Build list of all possible (GT, Pred) matches with their IoUs
        all_matches = []
        for i in range(len(gt_objects)):
            for j in range(len(eval_objects)):
                iou = iou_array[i, j]
                if iou >= self.iou_thres:  # Valid match
                    all_matches.append((i, j, iou))

        # Sort by IoU (descending) and perform greedy one-to-one matching
        all_matches.sort(key=lambda x: x[2], reverse=True)
        matched_gt_indices = set()
        matched_pred_indices = set()
        matches = []

        for gt_idx, pred_idx, iou in all_matches:
            if gt_idx not in matched_gt_indices and pred_idx not in matched_pred_indices:
                matches.append((gt_objects[gt_idx], eval_objects[pred_idx], float(iou)))
                matched_gt_indices.add(gt_idx)
                matched_pred_indices.add(pred_idx)

        # Valid GTs: Count all GTs that are not ignored (not just those with matches)
        valid_gt_nums = [(not is_need_ignore(gt_object.get("text", ""), is_wordspotting)) for gt_object in gt_objects].count(True)
        # Valid predictions: Count predictions with score >= threshold (before filtering)
        valid_pred_nums = [eval_object['score'] >= score_thres and (not is_need_ignore(eval_object.get("content", ""), is_wordspotting)) for eval_object in eval_objects].count(True)

        return matches, valid_gt_nums, valid_pred_nums
    
    def filter_iou_array(self, iou_array, gt_objects, eval_objects, is_wordspotting, score_thres):
        for j, eval_object in enumerate(eval_objects):
            for i, gt_object in enumerate(gt_objects):
                pred_score = eval_object.get("score", 0.0)
                gt_text = gt_object.get("text", "")
                pred_text = eval_object.get("content", "")
                ignore = is_need_ignore(gt_text, is_wordspotting) or is_need_ignore(pred_text, is_wordspotting)
                if ignore:
                    iou_array[i, j] = - np.inf
                    continue
                if pred_score < score_thres:
                    iou_array[i, j] = - np.inf
                    continue

    def _process_single_image(self, item_id, gt_item, eval_items_dict, score_thres, dataset_name, lexicon_type, lexicons, pairs, is_wordspotting):
        """Process a single image and return its evaluation metrics."""
        eval_item = eval_items_dict.get(item_id)
        img_w, img_h = gt_item.get('size', (None, None))
        gt_objects = gt_item.get('objects', [])
        eval_objects = eval_item.get('objects', []) if eval_item else []

        # Initialize result counters for this image
        result = {
            'total_gt': 0,
            'total_pred': 0,
            'tp_det': 0,
            'iou_det': 0.0,
            'tp_e2e': 0,
            'recog_exact_matches': 0,
            'recog_total_matches': 0,
            'recog_edit_sum': 0.0
        }

        matched, num_gts, num_preds = self.match_objects_by_iou(
            gt_objects, eval_objects, img_w, img_h,
            is_wordspotting=is_wordspotting, score_thres=score_thres
        )

        result['total_gt'] = num_gts
        result['total_pred'] = num_preds

        if not matched:
            return result

        result['tp_det'] = len(matched)

        for gt_obj, eval_obj, iou in matched:
            result['iou_det'] += iou
            pred_text = eval_obj.get('content') or ''
            gt_text = gt_obj.get('text') or ''

            if self.with_lexicon:
                if lexicon_type == 2:
                    lexicon = lexicons[item_id - 1]
                    pair = pairs[item_id - 1]
                else:
                    lexicon = lexicons
                    pair = pairs

                match_word, match_dist = find_match_word(pred_text, lexicon, pair)
                if match_dist < self.match_dist_thres or \
                    (('icdar2013' in dataset_name or 'icdar2015' in dataset_name) and lexicon_type == 0):
                        pred_text = match_word

            result['recog_total_matches'] += 1
            if normalize_text(pred_text) == normalize_text(gt_text):
                result['recog_exact_matches'] += 1
                result['tp_e2e'] += 1

            edv = edit_distance(pred_text, gt_text)
            maxlen = max(1, max(len(pred_text), len(gt_text)))
            result['recog_edit_sum'] += (edv / maxlen)

        return result        

    def eval(self, dataset_name, gt_items_dict, eval_items, score_thres, lexicon_type, lexicons, pairs, is_wordspotting):
        total_gt = 0
        total_pred = 0
        tp_det = 0
        iou_det = 0.0
        tp_e2e = 0
        recog_exact_matches = 0
        recog_total_matches = 0
        recog_edit_sum = 0.0

        # Convert eval_items to dict for O(1) lookup
        eval_items_dict = {item['id']: item for item in eval_items}

        # Prepare arguments for processing
        tasks = [
            (self, item_id, gt_item, eval_items_dict, score_thres,
             dataset_name, lexicon_type, lexicons, pairs, is_wordspotting)
            for item_id, gt_item in gt_items_dict.items()
        ]

        # Process tasks: use for loop in debug mode, multiprocessing otherwise
        all_results = []

        if self.debug:
            # Debug mode: simple for loop without multiprocessing
            for task in tqdm(tasks, desc=f"  Processing {dataset_name}", unit="img", leave=False):
                result = self._process_single_image(
                    task[1], task[2], task[3], task[4],
                    task[5], task[6], task[7], task[8], task[9]
                )
                all_results.append(result)
        else:
            # Normal mode: use ProcessPoolExecutor for parallel processing
            with ProcessPoolExecutor(max_workers=self.num_workers) as executor:
                # Submit all tasks
                future_to_item = {
                    executor.submit(_process_single_image_wrapper, task): task[1]  # task[1] is item_id
                    for task in tasks
                }

                # Collect results as they complete with progress bar
                for future in tqdm(as_completed(future_to_item), total=len(future_to_item),
                                   desc=f"  Processing {dataset_name}", unit="img", leave=False):
                    try:
                        result = future.result()
                        all_results.append(result)
                    except Exception as e:
                        item_id = future_to_item[future]
                        print(f"[Error] Failed to process image {item_id}: {e}")

        # Aggregate results from all processes
        for result in all_results:
            total_gt += result['total_gt']
            total_pred += result['total_pred']
            tp_det += result['tp_det']
            iou_det += result['iou_det']
            tp_e2e += result['tp_e2e']
            recog_exact_matches += result['recog_exact_matches']
            recog_total_matches += result['recog_total_matches']
            recog_edit_sum += result['recog_edit_sum']

        recog_exact_rate = recog_exact_matches / recog_total_matches if recog_total_matches > 0 else 0.0
        recog_edit_avg = recog_edit_sum / recog_total_matches if recog_total_matches > 0 else 0.0

        # Detection metrics
        precision_det = tp_det / total_pred if total_pred > 0 else 0.0
        recall_det = tp_det / total_gt if total_gt > 0 else 0.0
        f1_det = 2 * precision_det * recall_det / (precision_det + recall_det) if (precision_det + recall_det) > 0 else 0.0
        iou_det = iou_det / tp_det if tp_det > 0 else 0.0

        # E2E metrics
        precision_e2e = tp_e2e / total_pred if total_pred > 0 else 0.0
        recall_e2e = tp_e2e / total_gt if total_gt > 0 else 0.0
        f1_e2e = 2 * precision_e2e * recall_e2e / (precision_e2e + recall_e2e) if (precision_e2e + recall_e2e) > 0 else 0.0

        return {
            'total_gt': total_gt,
            'total_pred': total_pred,
            'tp_det': tp_det,
            'tp_e2e': tp_e2e,
            'precision_det': precision_det,
            'recall_det': recall_det,
            'f1_det': f1_det,
            'iou_det': iou_det,
            'recog_exact_rate': recog_exact_rate,
            'recog_edit_avg': recog_edit_avg,
            'precision_e2e': precision_e2e,
            'recall_e2e': recall_e2e,
            'f1_e2e': f1_e2e
        }
        
    def save_metrics(self, metrics):
        
        output_root = Path(self.output_root) / self.exp_name / self.time_stamp
        config_path = output_root / 'config.json'
        metrics_path = output_root / 'metrics.json'
        output_root.mkdir(parents=True, exist_ok=True)
        
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump({
                'task': self.task,
                'bbox_type': self.bbox_type,
                'coords_format': self.coords_format,
                'with_lexicon': self.with_lexicon,
                'lexicon_type': self.lexicon_type,
                'match_dist_thres': self.match_dist_thres,
                'iou_thres': self.iou_thres,
            }, f, indent=4)
            
        with open(metrics_path, 'w', encoding='utf-8') as f:
            json.dump(metrics, f, indent=4)

    def run(self, eval_outputs, datasets='all'):
        data_files= gather_datasets(datasets, self.dataset_root)
            
        print("<<BoundingBox Evaluation Configuration>>")
        print(f"  Task: {self.task}")
        print(f"  Datasets: {datasets}")
        print(f"  Exp Name: {self.exp_name}")
        print(f"  Coords Format: {self.coords_format}")
        print(f"  BBox Type: {self.bbox_type}")
        print(f"  With Lexicon: {self.with_lexicon}")
        print(f"  Lexicon Type: {self.lexicon_type}")
        print(f"  Match Distance Threshold: {self.match_dist_thres}")

        dataset_metrics = defaultdict(list)

        for data_file in data_files:
            data_file = Path(data_file)
            dataset_name = data_file.parent.parent.name
            
            if self.with_lexicon:
                lexicon_paths, pair_paths, is_wordspotting, lexicon_type = get_lexicon_path(self.lexicon_root, self.lexicon_type, dataset_name)
                lexicon_path = lexicon_paths[lexicon_type]
                pair_path = pair_paths[lexicon_type]
                lexicons = read_lexicon(lexicon_path)
                pairs = read_pair(pair_path)
            else:
                lexicons = None; pairs = None; is_wordspotting = False; lexicon_type = 0
            
            print(f"\nEvaluating dataset: {dataset_name}")
            
            eval_items = eval_outputs.get(dataset_name, [])
            if not eval_items:
                print(f"No evaluation items found for dataset: {dataset_name}")
                continue
            
            with open(data_file, 'r', encoding='utf-8') as f:
                gt_items = self.load_gts(data_file, dataset_name, lexicons, pairs, is_wordspotting, lexicon_type)

            # Check for missing predictions
            eval_ids = set(item['id'] for item in eval_items)
            gt_ids = set(gt_items.keys())
            missing_ids = gt_ids - eval_ids
            if missing_ids:
                print(f"[Warning] {len(missing_ids)}/{len(gt_ids)} images have no predictions (will be evaluated with 0 predictions)")
                if len(missing_ids) <= 10:
                    print(f"  Missing image IDs: {sorted(missing_ids)}")
                else:
                    print(f"  First 10 missing image IDs: {sorted(list(missing_ids))[:10]}")

            # --- Modified Logic: Iterate thresholds but accumulate best ---
            all_threshold_results = []

            for score_thres in tqdm(self.score_thres_list, desc=f"  Evaluating thresholds ({dataset_name})", unit="thres", leave=False):
                # print(f"  Processing Score Threshold: {score_thres} ...", end='\r')
                metrics = {
                    'score_thres': score_thres
                }
                metrics.update(self.eval(dataset_name, gt_items, eval_items, score_thres=score_thres, lexicon_type=lexicon_type, lexicons=lexicons, pairs=pairs, is_wordspotting=is_wordspotting))
                all_threshold_results.append(metrics)

            # Select best metrics based on task priority
            best_metrics = None
            if not all_threshold_results:
                continue

            if self.task in ['end2end', 'all']:
                best_metrics = max(all_threshold_results, key=lambda x: x['f1_e2e'])
            elif self.task == 'detection':
                best_metrics = max(all_threshold_results, key=lambda x: x['f1_det'])
            elif self.task == 'recognition':
                best_metrics = max(all_threshold_results, key=lambda x: x['recog_exact_rate'])
            else:
                best_metrics = all_threshold_results[0]
            
            metrics = best_metrics
            print(f'\n[Eval][{dataset_name}] Best result at score_thres: {metrics["score_thres"]}')
            print(f'[Eval][{dataset_name}] GT boxes: {metrics["total_gt"]}  Pred boxes: {metrics["total_pred"]}')
            
            if self.task in ['detection', 'all']:
                print(f'[Eval][{dataset_name}] Detection TP: {metrics["tp_det"]}')
                print(f'[Eval][{dataset_name}] Detection Precision: {metrics["precision_det"]:.4f}')
                print(f'[Eval][{dataset_name}] Detection Recall: {metrics["recall_det"]:.4f}')
                print(f'[Eval][{dataset_name}] Detection F1: {metrics["f1_det"]:.4f}')
                print(f'[Eval][{dataset_name}] Detection IoU: {metrics["iou_det"]:.4f}')

            if self.task in ['recognition', 'all']:
                print(f'[Eval][{dataset_name}] Recognition exact-match rate: {metrics["recog_exact_rate"]:.4f}')
                print(f'[Eval][{dataset_name}] Recognition avg edit-distance: {metrics["recog_edit_avg"]:.4f}')

            if self.task in ['end2end', 'all']:
                print(f'[Eval][{dataset_name}] E2E TP: {metrics["tp_e2e"]}')
                print(f'[Eval][{dataset_name}] E2E Precision: {metrics["precision_e2e"]:.4f}')
                print(f'[Eval][{dataset_name}] E2E Recall: {metrics["recall_e2e"]:.4f}')
                print(f'[Eval][{dataset_name}] E2E F1: {metrics["f1_e2e"]:.4f}')

            dataset_metrics[dataset_name].append(best_metrics)
                
        self.save_metrics(dataset_metrics)

def main():
    
    parser = argparse.ArgumentParser(description='Evaluate text spotting: detection + recognition + end-to-end')
    parser.add_argument('--debug', action='store_true', help='Enable debug mode with verbose output')
    parser.add_argument('--mode', type=str, default='bbox', choices=['point', 'bbox', 'bezier', 'patch'], help='Evaluation mode: point, bbox, bezier, or patch-based')
    parser.add_argument('--output_root', type=str, default='eval/output', help='Root directory for output results')
    parser.add_argument('--exp_name', type=str, default='default', help='Experiment name for output directory')
    parser.add_argument('--dataset_root', type=str, default='data/SPaTS/spot', help='Root directory of datasets')
    parser.add_argument('--datasets', type=str, default='all', help='Datasets to evaluate, colon-separated or "all"')
    parser.add_argument('--eval_path', type=str, default='padt_pro_3b')
    parser.add_argument('--task', type=str, default='all', choices=['detection', 'recognition', 'end2end', 'all'], help='Evaluation task')
    parser.add_argument('--coords_format', type=str, default='relative', choices=['relative', 'absolute'], help='Output format for coords')
    parser.add_argument('--bbox_type', type=str, default='cxcywh', choices=['cxcywh', 'xywh', 'xyxy'], help='Bounding box format method')
    parser.add_argument('--match_method', type=str, default='center', choices=['center', 'top_left', 'top_right', 'bottom_left', 'bottom_right'], help='Method to determine position')
    parser.add_argument('--with_lexicon', action='store_true', help='Whether to use lexicon-based recognition evaluation')
    parser.add_argument('--lexicon_type', type=int, default=0, choices=[0, 1, 2], help='Type of lexicon to use (0: none, 1: weak, 2: strong)')
    parser.add_argument('--lexicon_root', type=str, help='Path to lexicon data root', default='./eval/data/textspotting/gt')
    parser.add_argument('--match_dist_thres', type=float, default=0.4, help='Edit Distance threshold for lexicon matching')
    parser.add_argument('--iou_thres', type=float, default=0.6, help='IoU threshold for bounding box matching')
    parser.add_argument('--score_thres_list', type=float, nargs='+', default=[0.5, 0.8, 0.9, 0.95, 0.99], help='List of score thresholds to evaluate')
    parser.add_argument('--num_workers', type=int, default=16, help='Number of workers for multi-threaded evaluation')

    args = parser.parse_args()

    with open(args.eval_path, 'r', encoding='utf-8') as f:
        eval_outputs:dict = json.load(f)

    # evaluator = SinglePointEvaluator(args)
    if args.mode == 'point':
        evaluator = SpotSinglePointEvaluator(args)
    elif args.mode == 'bbox':
        evaluator = SpotBoundingBoxEvaluator(args)
    elif args.mode == 'bezier':
        evaluator = SpotBezierEvaluator(args)
    elif args.mode == 'patch':
        evaluator = SpotPatchEvaluator(args)
    else:
        raise ValueError(f"Invalid evaluation mode: {args.mode}")
    
    
    evaluator.run(eval_outputs, args.datasets)

if __name__ == '__main__':
    main()