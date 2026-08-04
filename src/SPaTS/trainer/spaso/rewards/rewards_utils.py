# Copyright 2025 SPaTS Team. All rights reserved.
#
# Utility functions for SPaSO reward computation

import re
from typing import Optional


def extract_bracket_label(content: str) -> Optional[str]:
    """Extract label from ["label"] format."""
    match = re.search(r'\["([^"]+)"\]', content)
    return match.group(1) if match else None


def extract_vt_id(token: str) -> Optional[int]:
    """Extract integer id from a token like '<|VRT_201|>'."""
    if token is None:
        return None
    match = re.fullmatch(r"<\|VRT_(\d+)\|>", token)
    return int(match.group(1)) if match else None


def extract_first_number(content: str) -> Optional[int]:
    """Extract the first integer in a string."""
    match = re.search(r"\d+", content)
    return int(match.group()) if match else None


def edit_distance(a, b):
    """Levenshtein distance."""
    a = a or ""
    b = b or ""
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


def bbox_absolute_to_relative(bbox, width, height):
    x1, y1, x2, y2 = bbox
    return [x1 / width, y1 / height, x2 / width, y2 / height]


def point_absolute_to_relative(point, width, height):
    x, y = point
    return [x / width, y / height]


def beziers_absolute_to_relative(bezier, width, height):
    relative_bezier = []
    for i in range(0, len(bezier), 2):
        relative_bezier.extend([bezier[i] / width, bezier[i + 1] / height])
    return relative_bezier


def cxcywh_to_xyxy(cxcywh):
    cx, cy, w, h = cxcywh
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def iou_xyxy(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    interArea = max(0, xB - xA) * max(0, yB - yA)
    boxAArea = max(0, boxA[2] - boxA[0]) * max(0, boxA[3] - boxA[1])
    boxBArea = max(0, boxB[2] - boxB[0]) * max(0, boxB[3] - boxB[1])
    union = boxAArea + boxBArea - interArea
    return 0.0 if union <= 0 else interArea / union
