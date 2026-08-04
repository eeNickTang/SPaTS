# Copyright 2025 SPaTS Team. All rights reserved.
#
# SPaSO rewards (paper Eqs. 8–9):
#   r_gen = HM(F1, IoU_avg)
#   r_dom = mean_t |{g in G_t : g in TopK(p_t, k)}| / |G_t|   (matched steps; k=min(10,|G_t|))

import re

from .rewards_utils import (
    edit_distance,
    iou_xyxy,
    cxcywh_to_xyxy,
    bbox_absolute_to_relative,
    point_absolute_to_relative,
    beziers_absolute_to_relative,
    extract_bracket_label,
    extract_first_number,
    extract_vt_id,
)

# Expected completion: There are N ["text"] <|VRT_x|><content>...</content>, ...


def _is_format_valid(content: str) -> bool:
    if not extract_bracket_label(content):
        return False
    expected = extract_first_number(content)
    obj_matches = re.findall(r"<\|VRT_(\d+)\|><content>.*?</content>", content)
    return expected is not None and len(obj_matches) == expected


def _harmonic_mean(a: float, b: float) -> float:
    if a + b <= 0:
        return 0.0
    return 2.0 * a * b / (a + b)


def grounding_format_reward(
    prompts: list[list[dict[str, str]]],
    prompt_ids: list[list[dict[str, str]]],
    completions: list[list[dict[str, str]]],
    completion_ids: list[list[dict[str, str]]],
    **kwargs,
) -> tuple[list[float], dict]:
    """Format gate for SPaSO completions (not a paper reward; enables gen/dom)."""
    valid = kwargs.get("valid", [True] * len(completions))
    rewards = []

    for idx, completion in enumerate(completions):
        try:
            content = completion[0]["content"]
            ok = _is_format_valid(content)
            rewards.append(1.0 if ok else 0.0)
            valid[idx] = ok
        except Exception as e:
            print(f"Error computing format reward: {e}")
            rewards.append(0.0)
            valid[idx] = False

    kwargs["valid"] = valid
    kwargs["format_reward"] = rewards
    return rewards, kwargs


def patch_generation_reward(
    prompts: list[list[dict[str, str]]],
    prompt_ids: list[list[dict[str, str]]],
    completions: list[list[dict[str, str]]],
    completion_ids: list[list[dict[str, str]]],
    **kwargs,
) -> tuple[list[float], dict]:
    """
    Patch Generation Reward (Eq. 8).

    TP: selected patch in GT patch set and text within edit-distance threshold.
    r_gen = HM(F1, IoU_avg).
    """
    n = len(completions)
    format_reward = kwargs.get("format_reward", [0.0] * n)
    objects = kwargs.get("objects", None)
    groundings = kwargs.get("groundings", None)
    sizes = kwargs.get("size", None)
    gt_types = kwargs.get("gt_type", ["absolute"] * n)
    match_edit_dists = kwargs.get("match_edit_dist", [0.1] * n)

    if objects is None or groundings is None:
        return [0.0] * len(completions), kwargs

    rewards = []
    matched_objects_list = []
    ious = []

    for fmt_r, gt_objects, pred_groundings, size, gt_type, match_edit_dist in zip(
        format_reward, objects, groundings, sizes, gt_types, match_edit_dists
    ):
        matched_objects = []
        matched = set()
        matched_gt_indices = set()
        iou_avg = []

        if fmt_r == 0.0:
            rewards.append(0.0)
            matched_objects_list.append(matched_objects)
            ious.append(0.0)
            continue

        for pred_idx, pred_grounding in enumerate(pred_groundings):
            pred_vt = extract_vt_id(pred_grounding.get("vt", None))
            pred_text = pred_grounding.get("content", "").strip().upper()

            if pred_vt is None or not pred_text:
                pred_grounding["matched"] = False
                continue

            for gt_idx, gt_object in enumerate(gt_objects):
                if gt_idx in matched_gt_indices:
                    continue

                gt_vts = gt_object.get("patches", [])
                gt_text = gt_object.get("text", "").strip().upper()
                max_len = max(len(pred_text), len(gt_text))
                text_match = (edit_distance(pred_text, gt_text) / (max_len + 1e-6)) < match_edit_dist

                if pred_vt in gt_vts and text_match:
                    pred_grounding["matched"] = True
                    pred_grounding["matched_gt_idx"] = gt_idx
                    matched.add((gt_idx, pred_idx))
                    matched_gt_indices.add(gt_idx)
                    matched_objects.append((gt_object, pred_grounding))
                    break
            else:
                pred_grounding["matched"] = False

        for gt_idx, pred_idx in matched:
            gt_object = gt_objects[gt_idx]
            pred_grounding = pred_groundings[pred_idx]
            if gt_type == "absolute":
                gt_bbox = bbox_absolute_to_relative(gt_object.get("bbox", []), size[0], size[1])
                gt_point = point_absolute_to_relative(gt_object.get("point", []), size[0], size[1])
                gt_bezier = beziers_absolute_to_relative(gt_object.get("bezier_pts", []), size[0], size[1])
            else:
                gt_bbox = gt_object.get("bbox", [])
                gt_point = gt_object.get("point", [])
                gt_bezier = gt_object.get("bezier_pts", [])

            pred_bbox = cxcywh_to_xyxy(pred_grounding["position"].get("bbox", []))
            iou = iou_xyxy(gt_bbox, pred_bbox)

            pred_grounding["gt_position"] = {
                "bbox": gt_bbox,
                "point": gt_point,
                "bezier": gt_bezier,
                "score": iou,
            }
            pred_grounding["iou"] = iou
            pred_grounding["matched_iou"] = iou
            iou_avg.append(iou)

        num_preds = len(pred_groundings)
        num_gts = len(gt_objects)
        num_matched = len(matched)
        precision = num_matched / num_preds if num_preds > 0 else 0.0
        recall = num_matched / num_gts if num_gts > 0 else 0.0
        f1 = _harmonic_mean(precision, recall)
        iou_score = sum(iou_avg) / len(iou_avg) if iou_avg else 0.0
        r_gen = _harmonic_mean(f1, iou_score)

        rewards.append(r_gen * fmt_r)
        matched_objects_list.append(matched_objects)
        ious.append(iou_score)

    kwargs["generation_reward"] = rewards
    kwargs["matched_objects"] = matched_objects_list
    kwargs["ious"] = ious
    return rewards, kwargs


def patch_dominance_reward(
    prompts: list[list[dict[str, str]]],
    completions: list[list[dict[str, str]]],
    completion_ids: list[list[dict[str, str]]],
    **kwargs,
) -> tuple[list[float], dict]:
    """
    Patch Dominance Reward (Eq. 9).

    For each matched visual-token step with ranking p_t and GT patch set G_t:
      k = min(dominance_topk, |G_t|)
      score_t = |{g in G_t : g in TopK(p_t, k)}| / |G_t|
    r_dom = mean over matched steps.
    """
    format_reward = kwargs.get("format_reward", [0.0] * len(completions))
    matched_objects_list = kwargs.get("matched_objects", [])
    topk = int(kwargs.get("dominance_topk", 10))

    rewards = []
    try:
        for matched in matched_objects_list:
            step_scores = []
            for gt_object, pred_grounding in matched:
                gt_vts = gt_object.get("patches", [])
                if not gt_vts:
                    step_scores.append(0.0)
                    continue
                k = min(topk, len(gt_vts))
                rank = pred_grounding.get("vt_rank", []) or []
                topk_set = set(rank[:k])
                coverage = sum(1.0 for g in gt_vts if g in topk_set) / len(gt_vts)
                step_scores.append(coverage)
            rewards.append(sum(step_scores) / len(step_scores) if step_scores else 0.0)
    except Exception as e:
        print(f"Error computing patch dominance reward: {e}")
        rewards = [0.0] * len(completions)

    if len(rewards) < len(completions):
        rewards.extend([0.0] * (len(completions) - len(rewards)))

    rewards = [r * fmt_r for r, fmt_r in zip(rewards, format_reward)]
    kwargs["dominance_reward"] = rewards
    return rewards, kwargs
