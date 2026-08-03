# Copyright 2025 SPaTS Team. All rights reserved.
#
# SPaSO reward functions (paper Eqs. 8–9)

from .finetune_rewards import (
    grounding_format_reward,
    patch_generation_reward,
    patch_dominance_reward,
)

__all__ = [
    "grounding_format_reward",
    "patch_generation_reward",
    "patch_dominance_reward",
]
