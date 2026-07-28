# Copyright 2025 SPaTS Team. All rights reserved.
#
# Utility functions for reward computation
from math import inf
import numpy as np
import re
from typing import Optional

def extract_bracket_label(content: str) -> Optional[str]:
    """Extract label from ["label"] format."""
    pattern = r'\["([^"]+)"\]'
    match = re.search(pattern, content)
    if match:
        return match.group(1)
    return None

def extract_vt_id(token: str) -> Optional[int]:
    """
    Extract integer id from a token like '<|VT_201|>'.

    Returns:
        int if valid
        None if format is invalid
    """
    match = re.fullmatch(r"<\|VT_(\d+)\|>", token)
    if match:
        return int(match.group(1))
    return None

def extract_first_number(content: str) -> Optional[int]:
    """提取字符串中的第一个数字"""
    match = re.search(r'\d+', content)
    if match:
        return int(match.group())
    return None

def normalize_text(t):
    if t is None:
        return ''
    s = str(t).strip()
    # basic normalization: lower + collapse spaces
    s = ' '.join(s.lower().split())
    return s


def edit_distance(a, b):
    # simple Levenshtein
    a = a or ''
    b = b or ''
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

def position_relative_to_absolute(position, width, height):
    """Convert relative position to absolute coordinates."""
    x, y = position
    x = x * width
    y = y * height
    return (int(x), int(y))


def bbox_relative_to_absolute(bbox, width, height):
    """Convert relative bbox to absolute coordinates."""
    x1, y1, x2, y2 = bbox
    x1 = x1 * width
    y1 = y1 * height
    x2 = x2 * width
    y2 = y2 * height
    return (int(x1), int(y1), int(x2), int(y2))

def bbox_absolute_to_relative(bbox, width, height):
    """Convert absolute bbox to relative coordinates."""
    x1, y1, x2, y2 = bbox
    x1 = x1 / width
    y1 = y1 / height
    x2 = x2 / width
    y2 = y2 / height
    return [x1, y1, x2, y2]

def point_absolute_to_relative(point, width, height):
    """Convert absolute point to relative coordinates."""
    x, y = point
    x = x / width
    y = y / height
    return [x, y]

def beziers_absolute_to_relative(bezier, width, height):
    """Convert absolute bezier points to relative coordinates."""
    relative_bezier = []
    for i in range(0, len(bezier), 2):
        x, y = bezier[i], bezier[i + 1]
        x_rel = x / width
        y_rel = y / height
        relative_bezier.extend([x_rel, y_rel])
    return relative_bezier


def cxcywh_to_xyxy(cxcywh):
    """Convert center-width-height format to x1y1x2y2."""
    cx, cy, w, h = cxcywh
    x1 = cx - w / 2
    y1 = cy - h / 2
    x2 = cx + w / 2
    y2 = cy + h / 2
    return (x1, y1, x2, y2)


def xywh_to_xyxy(xywh):
    """Convert xywh format to x1y1x2y2."""
    x, y, w, h = xywh
    x1 = x
    y1 = y
    x2 = x + w
    y2 = y + h
    return (x1, y1, x2, y2)


def iou_xyxy(boxA, boxB):
    """Calculate IoU between two relative boxes in x1y1x2y2 format."""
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


def bezier_point(points, t):
    """
    Compute a point on a cubic Bézier curve.

    Args:
        points: list of 4 control points [(x0,y0), (x1,y1), (x2,y2), (x3,y3)]
        t: parameter in [0,1]

    Returns:
        (x, y) coordinates of the point on the curve
    """
    P0, P1, P2, P3 = map(np.array, points)

    # Cubic Bezier formula
    B = ((1 - t)**3) * P0 \
        + 3 * ((1 - t)**2) * t * P1 \
        + 3 * (1 - t) * (t**2) * P2 \
        + (t**3) * P3

    return (B[0], B[1])


def get_bezier_point(bezier, t=0.5):
    """Get the midpoint of a bezier curve defined by top and bottom curves."""
    top = [(bezier[0], bezier[1]), (bezier[2], bezier[3]), (bezier[4], bezier[5]), (bezier[6], bezier[7])]
    bottom = [(bezier[8], bezier[9]), (bezier[10], bezier[11]), (bezier[12], bezier[13]), (bezier[14], bezier[15])]
    middle = ((bezier_point(top, t)[0] + bezier_point(bottom, t)[0]) / 2,
              (bezier_point(top, t)[1] + bezier_point(bottom, t)[1]) / 2)
    return middle


def is_need_ignore(text, is_wordspotting):
    """Determine if a text should be ignored based on word spotting mode."""
    if is_wordspotting:
        return text.lower() == "###" or text.strip() == ""
    return text.lower() == "###"


def filter_dist_array(dist_array, gt_objects, eval_objects, is_wordspotting, score_thres):
    """Filter distance array by setting ignored or low-score entries to infinity."""
    for j, eval_object in enumerate(eval_objects):
        for i, gt_object in enumerate(gt_objects):
            pred_score = eval_object.get("score", 0.0)
            gt_text = gt_object.get("text", "")
            ignore = is_need_ignore(gt_text, is_wordspotting)
            if ignore:
                dist_array[i, j] = inf
                continue
            if pred_score < score_thres:
                dist_array[i, j] = inf
                continue


def match_objects_by_point(gt_objects, eval_objects, width, height, method='middle',
                            is_wordspotting=False, score_thres=0.85,
                            coords_format='relative'):
    """
    Match ground truth objects with evaluated objects by point coordinates.

    Args:
        gt_objects: List of ground truth objects with bezier_pts
        eval_objects: List of evaluated objects with position scores
        width, height: Image dimensions
        method: Point matching method ('middle', 'tl', 'tr', 'bl', 'br')
        is_wordspotting: Whether to use word spotting mode
        score_thres: Score threshold for valid predictions
        coords_format: Coordinate format ('relative' or 'absolute')

    Returns:
        Tuple of (matched_pairs, valid_gt_count, valid_pred_count)
    """
    matches = []
    gt_coords = []

    if len(gt_objects) == 0:
        valid_pred_nums = [eval_object['score'] >= score_thres for eval_object in eval_objects].count(True)
        return [], 0, valid_pred_nums
    elif len(eval_objects) == 0:
        valid_gt_nums = [(not is_need_ignore(gt_object.get("text", ""), is_wordspotting))
                         for gt_object in gt_objects].count(True)
        return [], valid_gt_nums, 0

    # Extract GT reference points
    for gt in gt_objects:
        bezier = gt["bezier_pts"]

        tl = (bezier[0], bezier[1])
        tr = (bezier[6], bezier[7])
        bl = (bezier[8], bezier[9])
        br = (bezier[14], bezier[15])

        middle = get_bezier_point(bezier, t=0.5)

        if method == "middle":
            gt_coords.append(middle)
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

    if len(gt_coords) == 0:
        return [], 0, 0

    dist_array = np.zeros((len(gt_coords), len(eval_objects)), dtype=np.float32)
    for j, eval_object in enumerate(eval_objects):
        px, py = eval_object.get("position", (None, None))
        if px is None or py is None:
            continue
        if coords_format == 'relative':
            px, py = position_relative_to_absolute((px, py), width, height)

        for i, (gx, gy) in enumerate(gt_coords):
            dist = (px - gx) ** 2 + (py - gy) ** 2
            dist_array[i, j] = dist

    filter_dist_array(dist_array, gt_objects, eval_objects, is_wordspotting, score_thres)

    matches = []
    for i in range(len(gt_objects)):
        min_dist_index = np.argmin(dist_array[i, :])
        min_dist = dist_array[i, min_dist_index]
        if min_dist == inf:
            continue
        else:
            matches.append((gt_objects[i], eval_objects[min_dist_index]))

    valid_gt_nums = [True if np.min(dist_array[i, :]) != inf else False
                    for i in range(len(gt_objects))].count(True)
    valid_pred_nums = [True if np.min(dist_array[:, j]) != inf else False
                      for j in range(len(eval_objects))].count(True)

    return matches, valid_gt_nums, valid_pred_nums


def filter_iou_array(iou_array, gt_objects, eval_objects, is_wordspotting, score_thres):
    """Filter IoU array by setting ignored or low-score entries to negative infinity."""
    for j, eval_object in enumerate(eval_objects):
        for i, gt_object in enumerate(gt_objects):
            pred_score = eval_object.get("score", 0.0)
            gt_text = gt_object.get("text", "")
            ignore = is_need_ignore(gt_text, is_wordspotting)
            if ignore:
                iou_array[i, j] = -np.inf
                continue
            if pred_score < score_thres:
                iou_array[i, j] = -np.inf
                continue


def match_objects_by_iou(gt_objects, eval_objects, width, height,
                        is_wordspotting=False, score_thres=0.75,
                        coords_format='relative', bbox_type='cxcywh', iou_thres=0.5):
    """
    Match ground truth objects with evaluated objects by IoU.

    Args:
        gt_objects: List of ground truth objects with bbox
        eval_objects: List of evaluated objects with position and score
        width, height: Image dimensions
        is_wordspotting: Whether to use word spotting mode
        score_thres: Score threshold for valid predictions
        coords_format: Coordinate format ('relative' or 'absolute')
        bbox_type: Bounding box format ('cxcywh', 'xywh', 'xyxy')
        iou_thres: IoU threshold for valid matches

    Returns:
        Tuple of (matched_pairs_with_iou, valid_gt_count, valid_pred_count)
    """
    matches = []
    gt_bboxes = []

    if len(gt_objects) == 0:
        valid_pred_nums = [eval_object['score'] >= score_thres for eval_object in eval_objects].count(True)
        return [], 0, valid_pred_nums
    elif len(eval_objects) == 0:
        valid_gt_nums = [(not is_need_ignore(gt_object.get("text", ""), is_wordspotting))
                         for gt_object in gt_objects].count(True)
        return [], valid_gt_nums, 0

    # Extract GT bboxes
    for gt in gt_objects:
        gt_bbox = gt["bbox"]
        gt_bboxes.append(gt_bbox)

    iou_array = np.zeros((len(gt_bboxes), len(eval_objects)), dtype=np.float32)
    for j, eval_object in enumerate(eval_objects):
        eval_bbox = eval_object['position']['box']
        

        if bbox_type == 'cxcywh':
            eval_bbox = cxcywh_to_x1y1x2y2(eval_bbox)
        elif bbox_type == 'xywh':
            eval_bbox = xywh_to_x1y1x2y2(eval_bbox)
        elif bbox_type == 'xyxy':
            pass
        else:
            raise ValueError(f"Invalid bbox format: {bbox_type}")

        if coords_format == 'relative':
            eval_bbox = bbox_relative_to_absolute(eval_bbox, width, height)
        for coord in eval_bbox:
            if coord is None:
                continue

        for i, gt_bbox in enumerate(gt_bboxes):
            iou = iou_xyxy(eval_bbox, gt_bbox)
            iou_array[i, j] = iou

    filter_iou_array(iou_array, gt_objects, eval_objects, is_wordspotting, score_thres)

    matches = []
    for i in range(len(gt_objects)):
        max_iou_index = np.argmax(iou_array[i, :])
        max_iou = iou_array[i, max_iou_index]
        if max_iou < 0.0:
            continue
        elif max_iou < iou_thres:
            continue
        else:
            gt_vts = gt_objects[i].get('patches', [])
            eval_vt = extract_vt_id(eval_objects[max_iou_index].get('vt', ''))
            if eval_vt is not None and eval_vt in gt_vts:
                matches.append((gt_objects[i], eval_objects[max_iou_index], float(max_iou)))

    valid_gt_nums = [True if np.max(iou_array[i, :]) >= 0 else False
                    for i in range(len(gt_objects))].count(True)
    valid_pred_nums = [True if np.max(iou_array[:, j]) >= 0 else False
                      for j in range(len(eval_objects))].count(True)

    return matches, valid_gt_nums, valid_pred_nums

def match_objects_by_patch(gt_objects, eval_objects, width, height,
                        is_wordspotting=False, score_thres=0.75):
    """Match GT and evaluated objects by patch IDs."""
    matches = []
    for gt in gt_objects:
        gt_vts = gt.get('patches', [])
        for eval_object in eval_objects:
            eval_vt = extract_vt_id(eval_object.get('vt', ''))
            if eval_vt is not None and eval_vt in gt_vts:
                matches.append((gt, eval_object))
                break
    return matches  

