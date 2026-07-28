# Copyright 2025 SPaTS Team. All rights reserved.
#
# Reward functions for recognition (rec) task
# Task: Given VT location, recognize the text content

import re
import json
from rapidfuzz import fuzz, distance


def rec_format_reward(completions: list[list[dict[str, str]]], **kwargs) -> list[float]:
    """
    Reward function that checks if the recognition output follows the expected format.

    Expected format: The answer should be wrapped in \\boxed{} tags.
    Example: \\boxed{HELLO WORLD}

    Args:
        completions: List of completions to evaluate
        **kwargs: Additional keyword arguments (unused but required for compatibility)

    Returns:
        List of rewards (1.0 for correct format, 0.0 otherwise)
    """
    rewards = []
    pattern = r'\\boxed\{([^}]*)\}'

    for completion in completions:
        content = completion[0]["content"]
        if re.search(pattern, content):
            rewards.append(1.0)
        else:
            rewards.append(0.0)

    return rewards


def rec_exact_match_reward(completions: list[list[dict[str, str]]], **kwargs) -> list[float]:
    """
    Reward function that checks if the recognized text exactly matches the ground truth.

    This performs exact string matching (case-insensitive) after extracting from \\boxed{}.

    Args:
        completions: List of completions to evaluate
        **kwargs: Must contain 'gt_text' key with list of ground truth texts

    Returns:
        List of rewards (1.0 for exact match, 0.0 otherwise)
    """
    gt_texts = kwargs.get("gt_text", None)
    if gt_texts is None:
        raise ValueError("gt_text must be provided for rec_exact_match_reward")

    rewards = []
    pattern = r'\\boxed\{([^}]*)\}'

    for completion, gt_text in zip(completions, gt_texts):
        content = completion[0]["content"]
        match = re.search(pattern, content)

        if match:
            predicted_text = match.group(1).strip()
            # Case-insensitive exact match
            if predicted_text.lower() == gt_text.lower():
                rewards.append(1.0)
            else:
                rewards.append(0.0)
        else:
            rewards.append(0.0)

    return rewards


def rec_fuzzy_match_reward(completions: list[list[dict[str, str]]], **kwargs) -> list[float]:
    """
    Reward function that computes fuzzy matching score between predicted and ground truth text.

    Uses Levenshtein distance ratio to compute similarity score between 0.0 and 1.0.

    Args:
        completions: List of completions to evaluate
        **kwargs: Must contain 'gt_text' key with list of ground truth texts
                  Optional 'threshold' for minimum similarity (default: 0.0)

    Returns:
        List of rewards (float between 0.0 and 1.0)
    """
    gt_texts = kwargs.get("gt_text", None)
    if gt_texts is None:
        raise ValueError("gt_text must be provided for rec_fuzzy_match_reward")

    threshold = kwargs.get("threshold", 0.0)
    rewards = []
    pattern = r'\\boxed\{([^}]*)\}'

    for completion, gt_text in zip(completions, gt_texts):
        content = completion[0]["content"]
        match = re.search(pattern, content)

        if match:
            predicted_text = match.group(1).strip()
            # Compute Levenshtein distance ratio
            similarity = fuzz.ratio(predicted_text.lower(), gt_text.lower()) / 100.0
            rewards.append(max(0.0, similarity))
        else:
            rewards.append(0.0)

    return rewards


def rec_character_accuracy_reward(completions: list[list[dict[str, str]]], **kwargs) -> list[float]:
    """
    Reward function based on character-level accuracy.

    Computes the proportion of correctly recognized characters at the right positions.

    Args:
        completions: List of completions to evaluate
        **kwargs: Must contain 'gt_text' key with list of ground truth texts

    Returns:
        List of rewards (float between 0.0 and 1.0)
    """
    gt_texts = kwargs.get("gt_text", None)
    if gt_texts is None:
        raise ValueError("gt_text must be provided for rec_character_accuracy_reward")

    rewards = []
    pattern = r'\\boxed\{([^}]*)\}'

    for completion, gt_text in zip(completions, gt_texts):
        content = completion[0]["content"]
        match = re.search(pattern, content)

        if match:
            predicted_text = match.group(1).strip()
            gt_lower = gt_text.lower()
            pred_lower = predicted_text.lower()

            # Character-level accuracy using SequenceMatcher
            max_len = max(len(gt_lower), len(pred_lower))
            if max_len == 0:
                rewards.append(1.0)
            else:
                # Use edit distance to compute accuracy
                edit_dist = distance.Levenshtein.normalized_similarity(gt_lower, pred_lower)
                rewards.append(edit_dist)
        else:
            rewards.append(0.0)

    return rewards


def rec_word_level_reward(completions: list[list[dict[str, str]]], **kwargs) -> list[float]:
    """
    Reward function that evaluates recognition at word level.

    Splits text into words and computes word-level accuracy.

    Args:
        completions: List of completions to evaluate
        **kwargs: Must contain 'gt_text' key with list of ground truth texts

    Returns:
        List of rewards (float between 0.0 and 1.0)
    """
    gt_texts = kwargs.get("gt_text", None)
    if gt_texts is None:
        raise ValueError("gt_text must be provided for rec_word_level_reward")

    rewards = []
    pattern = r'\\boxed\{([^}]*)\}'

    for completion, gt_text in zip(completions, gt_texts):
        content = completion[0]["content"]
        match = re.search(pattern, content)

        if match:
            predicted_text = match.group(1).strip()
            gt_words = set(gt_text.lower().split())
            pred_words = set(predicted_text.lower().split())

            if len(gt_words) == 0:
                rewards.append(1.0 if len(pred_words) == 0 else 0.0)
            else:
                # Compute word-level F1 score
                intersection = gt_words & pred_words
                precision = len(intersection) / len(pred_words) if len(pred_words) > 0 else 0.0
                recall = len(intersection) / len(gt_words) if len(gt_words) > 0 else 0.0

                if precision + recall == 0:
                    rewards.append(0.0)
                else:
                    f1 = 2 * (precision * recall) / (precision + recall)
                    rewards.append(f1)
        else:
            rewards.append(0.0)

    return rewards
