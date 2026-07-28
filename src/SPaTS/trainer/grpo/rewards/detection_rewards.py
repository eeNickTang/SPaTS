# Copyright 2025 SPaTS Team. All rights reserved.
#
# Reward functions for detection (det) task
# Task: Given text content, detect and output VT (Visual Region Token) location

import re
import json
import numpy as np


def det_format_reward(completions: list[list[dict[str, str]]], **kwargs) -> list[float]:
    """
    Reward function that checks if the detection output follows the expected VT format.

    Expected format: Should contain VT tokens like <|Obj_N|> where N is a valid patch index.
    Should be wrapped in \\boxed{} tags.

    Args:
        completions: List of completions to evaluate
        **kwargs: Additional keyword arguments (unused but required for compatibility)

    Returns:
        List of rewards (1.0 for correct format, 0.0 otherwise)
    """
    rewards = []

    # Pattern to match VT tokens
    obj_pattern = r'<\|Obj_\d+\|>'
    # Pattern to match boxed content
    boxed_pattern = r'\\boxed\{([^}]*)\}'

    for completion in completions:
        content = completion[0]["content"]
        boxed_match = re.search(boxed_pattern, content)

        if boxed_match:
            boxed_content = boxed_match.group(1)
            # Check if VT tokens are present
            if re.search(obj_pattern, boxed_content):
                rewards.append(1.0)
            else:
                rewards.append(0.0)
        else:
            rewards.append(0.0)

    return rewards


def parse_vt_to_patches(completion_content: str) -> set:
    """
    Parse VT tokens from completion and extract patch indices.

    Args:
        completion_content: The completion text content

    Returns:
        Set of patch indices (integers)
    """
    obj_pattern = r'<\|Obj_(\d+)\|>'
    matches = re.findall(obj_pattern, completion_content)
    return set(int(match) for match in matches)


def det_iou_reward(completions: list[list[dict[str, str]]], **kwargs) -> list[float]:
    """
    Reward function based on IoU (Intersection over Union) between predicted and ground truth regions.

    This requires that the data includes ground truth patch information.

    Args:
        completions: List of completions to evaluate
        **kwargs: Must contain 'gt_patches' key with list of ground truth patch sets

    Returns:
        List of rewards (float between 0.0 and 1.0 based on IoU)
    """
    gt_patches_list = kwargs.get("gt_patches", None)
    if gt_patches_list is None:
        raise ValueError("gt_patches must be provided for det_iou_reward")

    rewards = []

    for completion, gt_patches in zip(completions, gt_patches_list):
        content = completion[0]["content"]

        # Extract boxed content
        boxed_pattern = r'\\boxed\{([^}]*)\}'
        boxed_match = re.search(boxed_pattern, content)

        if boxed_match:
            boxed_content = boxed_match.group(1)
            pred_patches = parse_vt_to_patches(boxed_content)

            # Compute IoU
            gt_set = set(gt_patches) if not isinstance(gt_patches, set) else gt_patches

            intersection = len(pred_patches & gt_set)
            union = len(pred_patches | gt_set)

            if union == 0:
                rewards.append(1.0)  # Both empty
            else:
                iou = intersection / union
                rewards.append(iou)
        else:
            rewards.append(0.0)

    return rewards


def det_precision_reward(completions: list[list[dict[str, str]]], **kwargs) -> list[float]:
    """
    Reward function based on precision (how many predicted patches are correct).

    Precision = |predicted ∩ ground_truth| / |predicted|

    Args:
        completions: List of completions to evaluate
        **kwargs: Must contain 'gt_patches' key with list of ground truth patch sets

    Returns:
        List of rewards (float between 0.0 and 1.0)
    """
    gt_patches_list = kwargs.get("gt_patches", None)
    if gt_patches_list is None:
        raise ValueError("gt_patches must be provided for det_precision_reward")

    rewards = []

    for completion, gt_patches in zip(completions, gt_patches_list):
        content = completion[0]["content"]

        boxed_pattern = r'\\boxed\{([^}]*)\}'
        boxed_match = re.search(boxed_pattern, content)

        if boxed_match:
            boxed_content = boxed_match.group(1)
            pred_patches = parse_vt_to_patches(boxed_content)

            gt_set = set(gt_patches) if not isinstance(gt_patches, set) else gt_patches

            if len(pred_patches) == 0:
                rewards.append(0.0)
            else:
                intersection = len(pred_patches & gt_set)
                precision = intersection / len(pred_patches)
                rewards.append(precision)
        else:
            rewards.append(0.0)

    return rewards


def det_recall_reward(completions: list[list[dict[str, str]]], **kwargs) -> list[float]:
    """
    Reward function based on recall (how many ground truth patches are recovered).

    Recall = |predicted ∩ ground_truth| / |ground_truth|

    Args:
        completions: List of completions to evaluate
        **kwargs: Must contain 'gt_patches' key with list of ground truth patch sets

    Returns:
        List of rewards (float between 0.0 and 1.0)
    """
    gt_patches_list = kwargs.get("gt_patches", None)
    if gt_patches_list is None:
        raise ValueError("gt_patches must be provided for det_recall_reward")

    rewards = []

    for completion, gt_patches in zip(completions, gt_patches_list):
        content = completion[0]["content"]

        boxed_pattern = r'\\boxed\{([^}]*)\}'
        boxed_match = re.search(boxed_pattern, content)

        if boxed_match:
            boxed_content = boxed_match.group(1)
            pred_patches = parse_vt_to_patches(boxed_content)

            gt_set = set(gt_patches) if not isinstance(gt_patches, set) else gt_patches

            if len(gt_set) == 0:
                rewards.append(1.0 if len(pred_patches) == 0 else 0.0)
            else:
                intersection = len(pred_patches & gt_set)
                recall = intersection / len(gt_set)
                rewards.append(recall)
        else:
            rewards.append(0.0)

    return rewards


def det_f1_reward(completions: list[list[dict[str, str]]], **kwargs) -> list[float]:
    """
    Reward function based on F1 score (harmonic mean of precision and recall).

    F1 = 2 * (precision * recall) / (precision + recall)

    Args:
        completions: List of completions to evaluate
        **kwargs: Must contain 'gt_patches' key with list of ground truth patch sets

    Returns:
        List of rewards (float between 0.0 and 1.0)
    """
    gt_patches_list = kwargs.get("gt_patches", None)
    if gt_patches_list is None:
        raise ValueError("gt_patches must be provided for det_f1_reward")

    rewards = []

    for completion, gt_patches in zip(completions, gt_patches_list):
        content = completion[0]["content"]

        boxed_pattern = r'\\boxed\{([^}]*)\}'
        boxed_match = re.search(boxed_pattern, content)

        if boxed_match:
            boxed_content = boxed_match.group(1)
            pred_patches = parse_vt_to_patches(boxed_content)

            gt_set = set(gt_patches) if not isinstance(gt_patches, set) else gt_patches

            intersection = len(pred_patches & gt_set)

            precision = intersection / len(pred_patches) if len(pred_patches) > 0 else 0.0
            recall = intersection / len(gt_set) if len(gt_set) > 0 else 0.0

            if precision + recall == 0:
                rewards.append(0.0)
            else:
                f1 = 2 * (precision * recall) / (precision + recall)
                rewards.append(f1)
        else:
            rewards.append(0.0)

    return rewards


def det_center_distance_reward(completions: list[list[dict[str, str]]], **kwargs) -> list[float]:
    """
    Reward function based on the distance between predicted and ground truth patch centers.

    This assumes patches are arranged in a grid and computes the Euclidean distance
    between centers, then converts to a reward score.

    Args:
        completions: List of completions to evaluate
        **kwargs: Must contain 'gt_patches' key with list of ground truth patch sets
                  Optional 'grid_width' for patch grid width (default: 10)
                  Optional 'max_distance' for normalizing distance (default: 5.0)

    Returns:
        List of rewards (float between 0.0 and 1.0)
    """
    gt_patches_list = kwargs.get("gt_patches", None)
    if gt_patches_list is None:
        raise ValueError("gt_patches must be provided for det_center_distance_reward")

    grid_width = kwargs.get("grid_width", 10)
    max_distance = kwargs.get("max_distance", 5.0)

    rewards = []

    for completion, gt_patches in zip(completions, gt_patches_list):
        content = completion[0]["content"]

        boxed_pattern = r'\\boxed\{([^}]*)\}'
        boxed_match = re.search(boxed_pattern, content)

        if boxed_match:
            boxed_content = boxed_match.group(1)
            pred_patches = parse_vt_to_patches(boxed_content)

            gt_set = set(gt_patches) if not isinstance(gt_patches, set) else gt_patches

            if len(pred_patches) == 0 or len(gt_set) == 0:
                rewards.append(0.0)
                continue

            # Compute centers
            def patch_center(patch_idx):
                row = patch_idx // grid_width
                col = patch_idx % grid_width
                return np.array([row, col], dtype=float)

            # Find best matching pair
            min_distance = float('inf')
            for pred_patch in pred_patches:
                for gt_patch in gt_set:
                    pred_center = patch_center(pred_patch)
                    gt_center = patch_center(gt_patch)
                    distance = np.linalg.norm(pred_center - gt_center)
                    min_distance = min(min_distance, distance)

            # Convert distance to reward (closer = higher reward)
            reward = max(0.0, 1.0 - min_distance / max_distance)
            rewards.append(reward)
        else:
            rewards.append(0.0)

    return rewards
