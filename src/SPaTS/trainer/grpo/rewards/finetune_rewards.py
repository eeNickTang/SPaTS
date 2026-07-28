# Copyright 2025 SPaTS Team. All rights reserved.
#
# post train reward functions for RL training continuation of SFT models
# These rewards align with SFT objectives but use RL optimization

import re
from typing import Optional
from .rewards_utils import match_objects_by_patch, edit_distance, normalize_text, iou_xyxy, cxcywh_to_xyxy, bbox_absolute_to_relative, point_absolute_to_relative, beziers_absolute_to_relative
from .rewards_utils import extract_bracket_label, extract_first_number, extract_vt_id

# ============================================================================
# Format: ["label"] <|VT_x|><content>...</content>, <|VT_y|><content>...</content>
# Example: 'There are 6 ["text"] <|VT_80|><content></content>, ...'
# ============================================================================




def pt_reward(prompts: list[list[dict[str, str]]], completions: list[list[dict[str, str]]], completion_ids: list[list[dict[str, str]]], **kwargs) -> list[Optional[float]]:
    """
    Task-aware reward that auto-routes to rec/det based on task type.

    This is a unified reward function for mixed training scenarios where
    the dataset contains both recognition and detection tasks.

    Args:
        completions: List of completions with format ["label"] <|VT_x|><content>...</content>
        **kwargs: Must contain:
            - 'task': List of task types ('rec' or 'det')
            - 'gt_texts': List of ground truth text lists (for rec tasks)
            - 'gt_patch_ids': List of ground truth VT ID lists (for det tasks)

    Returns:
        List of rewards (float between 0.0 and 1.0, or None if task type is invalid)
    """
    
    format_reward = kwargs.get("pt_format_reward", [0.0] * len(completions))
    metric_reward = kwargs.get("pt_metric_reward", [0.0] * len(completions))
    vt_topk_reward = kwargs.get("pt_vt_topk_reward", [0.0] * len(completions))

    rewards = []
    for fmt_r, met_r, vt_r in zip(format_reward, metric_reward, vt_topk_reward):
        if fmt_r is None or met_r is None or vt_r is None:
            rewards.append(None)
        else:
            # Combine format and metric rewards (weighted average)
            combined_reward = fmt_r * (0.7 * met_r + 0.3 * vt_r)
            rewards.append(combined_reward)
            
            
    # Clean up intermediate rewards
    kwargs.pop("pt_format_reward", None)
    kwargs.pop("pt_metric_reward", None)
    kwargs.pop("pt_vt_topk_reward", None)
    kwargs.pop("matched_list", None)

    return rewards, kwargs


def grounding_format_reward(prompts: list[list[dict[str, str]]], prompt_ids:list[list[dict[str, str]]], completions: list[list[dict[str, str]]], completion_ids: list[list[dict[str, str]]], **kwargs) -> list[float]:
    """
    Format reward for ["label"] <|VT_x|><content>...</content> format.

    Checks if output contains:
    1. Bracket label: ["text"]
    2. At least one VT token: <|VT_x|>
    3. Matching content tags: <content>...</content>
    4. Object count matches the first number in sentence

    Args:
        completions: List of completions to evaluate
        **kwargs: Optional 'expected_label' to check label correctness

    Returns:
        List of rewards (0.0 or 1.0)
    """
    
    valid = kwargs.get("valid", [True] * len(completions))
    rewards = []

    for idx, completion in enumerate(completions):
        try:
            content = completion[0]["content"]

            # Check for bracket label
            label = extract_bracket_label(content)
            if not label:
                rewards.append(0.0)
                valid[idx] = False
                continue

            # Extract first number (expected object count)
            expected_objects_count = extract_first_number(content)

            # Count actual VT objects
            obj_pattern = r'<\|VT_(\d+)\|><content>.*?</content>'
            obj_matches = re.findall(obj_pattern, content)
            num_pred_objects = len(obj_matches)

            # Check object count (if number was declared)
            if expected_objects_count is not None and num_pred_objects == expected_objects_count:
                rewards.append(1.0)
                valid[idx] = True
            else:
                rewards.append(0.0)
                valid[idx] = False
        except Exception as e:
            print(f"Error computing format reward: {e}")
            rewards.append(0.0)
            valid[idx] = False

    kwargs["format_reward"] = rewards  # Store for potential use in other reward functions

    return rewards, kwargs



def patch_generation_reward(prompts: list[list[dict[str, str]]], prompt_ids:list[list[dict[str, str]]], completions: list[list[dict[str, str]]], completion_ids: list[list[dict[str, str]]], **kwargs) -> tuple[list[float], dict]:
    """
    Metric-based reward that evaluates grounded generation by matching predicted objects with ground truth.

    This reward function computes precision, recall, and F1 score based on:
    - Correct VT (Visual Region Token) localization
    - Correct text recognition

    Args:
        prompts: List of input prompts
        completions: List of model completions to evaluate
        completion_ids: List of completion token IDs
        **kwargs: Must contain:
            - 'pt_format_reward': List of format validation rewards (0.0 or 1.0)
            - 'objects': List of ground truth object lists for each sample

    Returns:
        tuple: (rewards, kwargs) where:
            - rewards: List of reward scores (float between 0.0 and 1.0)
            - kwargs: Updated with 'pt_metric_reward' and 'matched_objects' for analysis
    """
    format_reward = kwargs.get("format_reward", [0.0] * len(completions))
    objects = kwargs.get("objects", None)
    groundings = kwargs.get("groundings", None)
    sizes = kwargs.get("size", None)
    gt_types = kwargs.get("gt_type", ["absolute"]*len(prompts))
    match_edit_dists = kwargs.get("match_edit_dist", [0.1]*len(prompts))

    if objects is None or groundings is None:
        return [0.0] * len(completions), kwargs

    rewards = []
    matched_objects_list = []
    ious = []

    for fmt_r, gt_objects, grounding, size, gt_type, match_edit_dist in zip(format_reward, objects, groundings, sizes, gt_types, match_edit_dists):
        matched_objects = []
        
        # Skip if format is invalid
        if fmt_r == 0.0:
            rewards.append(0.0)
            matched_objects_list.append(matched_objects)
            ious.append(0.0)
            continue

        # Extract predicted objects from completion
        pred_groundings = grounding
        
        # Track matched predictions and ground truths
        matched = set()
        matched_gt_indices = set()  # Track which GTs have been matched to prevent reward leakage

        # Match predictions with ground truth
        for pred_idx, pred_grounding in enumerate(pred_groundings):
            pred_vt = extract_vt_id(pred_grounding.get('vt', None))
            pred_text = pred_grounding.get('content', '').strip().upper()

            # Skip if prediction is incomplete
            if pred_vt is None or not pred_text:
                pred_grounding['matched'] = False
                continue

            # Try to match with ground truth objects
            for gt_idx, gt_object in enumerate(gt_objects):
                # Skip if this GT has already been matched (prevent reward leakage)
                if gt_idx in matched_gt_indices:
                    continue

                gt_vts = gt_object.get('patches', [])
                gt_text = gt_object.get('text', '').strip().upper()

                # Check if VT matches and text matches (case-insensitive)
                edit_dist = edit_distance(pred_text, gt_text)
                max_len = max(len(pred_text), len(gt_text))
                text_match = (edit_dist / (max_len + 1e-6)) < match_edit_dist  # Allow some tolerance in text matching

                if pred_vt in gt_vts and text_match:
                    pred_grounding['matched'] = True
                    pred_grounding['matched_gt_idx'] = gt_idx
                    matched.add((gt_idx, pred_idx))
                    matched_gt_indices.add(gt_idx)  # Mark this GT as matched
                    matched_objects.append((gt_object, pred_grounding))
                    break
            else:
                # No match found
                pred_grounding['matched'] = False

        # Calculate metrics
        num_preds = len(pred_groundings)
        num_gts = len(gt_objects)
        num_matched = len(matched)
        
        iou_avg = []
        for gt_idx, pred_idx in matched:
            gt_object = gt_objects[gt_idx]
            pred_grounding = pred_groundings[pred_idx]
            if gt_type == "absolute":
                gt_bbox = bbox_absolute_to_relative(gt_object.get('bbox', []), size[0], size[1])
                gt_point = point_absolute_to_relative(gt_object.get('point', []), size[0], size[1])
                gt_bezier = beziers_absolute_to_relative(gt_object.get('bezier_pts', []), size[0], size[1])
            else:
                gt_bbox = gt_object.get('bbox', [])
                gt_point = gt_object.get('point', [])
                gt_bezier = gt_object.get('bezier_pts', [])
                
            pred_bbox = cxcywh_to_xyxy(pred_grounding['position'].get('bbox', []))
            iou = iou_xyxy(gt_bbox, pred_bbox)
            
            pred_grounding['gt_position'] = {
                'bbox': gt_bbox,
                'point': gt_point,
                'bezier': gt_bezier,
                'score': iou
            }
            
            pred_grounding['iou'] = iou
            iou_avg.append(iou)

        # Compute precision, recall, and F1
        precision = num_matched / num_preds if num_preds > 0 else 0.0
        recall = num_matched / num_gts if num_gts > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        iou_score = sum(iou_avg) / len(iou_avg) if iou_avg else 0.0

        # Use F1 as the base reward, can be adjusted based on task requirements
        rewards.append(f1)
        matched_objects_list.append(matched_objects)
        ious.append(iou_score)

    # Apply format reward scaling
    rewards = [r * fmt_r for r, fmt_r in zip(rewards, format_reward)]

    # Store results for potential use in other reward functions
    kwargs["generation_reward"] = rewards
    kwargs["matched_objects"] = matched_objects_list
    kwargs["ious"] = ious

    return rewards, kwargs

def grounding_detection_reward(prompts: list[list[dict[str, str]]], prompt_ids:list[list[dict[str, str]]], completions: list[list[dict[str, str]]], completion_ids: list[list[dict[str, str]]], **kwargs) -> tuple[list[float], dict]:
    """
    Metric-based reward that evaluates grounded generation by matching predicted objects with ground truth.

    This reward function computes precision, recall, and F1 score based on:
    - Correct VT (Visual Region Token) localization
    - Correct text recognition

    Args:
        prompts: List of input prompts
        completions: List of model completions to evaluate
        completion_ids: List of completion token IDs
        **kwargs: Must contain:
            - 'pt_format_reward': List of format validation rewards (0.0 or 1.0)
            - 'objects': List of ground truth object lists for each sample

    Returns:
        tuple: (rewards, kwargs) where:
            - rewards: List of reward scores (float between 0.0 and 1.0)
            - kwargs: Updated with 'pt_metric_reward' and 'matched_objects' for analysis
    """
    ious = kwargs.get("ious", None)
    format_reward = kwargs.get("format_reward", [0.0] * len(completions))

    # Apply format reward scaling
    rewards = [iou * fmt_r for iou, fmt_r in zip(ious, format_reward)]

    return rewards, kwargs

def patch_dominance_reward(prompts: list[list[dict[str, str]]], completions: list[list[dict[str, str]]], completion_ids: list[list[dict[str, str]]], **kwargs) -> list[float]:
    """
    Reward based on whether the top-k predicted VT tokens match the ground truth.

    This reward focuses on the correctness of the most confident predictions.

    Args:
        completions: List of completions to evaluate
        **kwargs: Must contain:
            - 'gt_patch_ids': List of ground truth VT ID lists
            - 'k': Number of top predictions to consider

    Returns:
        List of rewards (float between 0.0 and 1.0)
    """
    try:
        rewards = []
        matched_objects = kwargs.get("matched_objects", [])
        for matched in matched_objects:
            reward = []
            for g_o, p_o in matched:
                gt_vts = g_o.get('patches', [])
                pred_vts_rank = p_o.get('vt_rank', [])
                k = min(10, len(gt_vts))  # 取前k个预测
                pred_topk_vts = pred_vts_rank[:k]
                for vt in pred_topk_vts:
                    if vt in gt_vts:
                        reward.append(1.0)  # Top-k中有一个对了就给奖励
                    else:
                        reward.append(0.0)  # Top-k中没有对的
            rewards.append(sum(reward) / (len(reward) + 1e-6))
            
    except Exception as e:
        print(f"Error computing VT top-k reward: {e}")
        rewards = [0.0] * len(completions)
        
    format_reward = kwargs.get("format_reward", [0.0] * len(completions))
    rewards = [r * fmt_r for r, fmt_r in zip(rewards, format_reward)]
        
    kwargs["dominance_reward"] = rewards  # Store for potential use in other reward functions
    return rewards, kwargs