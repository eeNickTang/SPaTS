# Copyright 2025 SPaTS Team. All rights reserved.
#
# Reward functions for SPaTS GRPO training

from .recognition_rewards import (
    rec_exact_match_reward,
    rec_fuzzy_match_reward,
    rec_format_reward,
    rec_character_accuracy_reward,
    rec_word_level_reward,
)

from .detection_rewards import (
    det_iou_reward,
    det_format_reward,
    det_precision_reward,
    det_recall_reward,
    det_f1_reward,
    det_center_distance_reward,
)

from .finetune_rewards import (
    grounding_format_reward,
    patch_generation_reward,
    grounding_detection_reward,
    patch_dominance_reward,
)

__all__ = [
    # Recognition rewards
    "rec_exact_match_reward",
    "rec_fuzzy_match_reward",
    "rec_format_reward",
    "rec_character_accuracy_reward",
    "rec_word_level_reward",
    # Detection rewards
    "det_iou_reward",
    "det_format_reward",
    "det_precision_reward",
    "det_recall_reward",
    "det_f1_reward",
    "det_center_distance_reward",
    # Finetune rewards (for RL continuation of SFT)
    "grounding_format_reward",
    "patch_generation_reward",
    "grounding_detection_reward",
    "patch_dominance_reward"
]
