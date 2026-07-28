# SPaTS GRPO Reward Functions

This directory contains reward functions for training SPaTS models using Group Relative Policy Optimization (GRPO).

## Overview

SPaTS supports two main tasks:
- **rec (Recognition)**: Given VT location, recognize text content
- **det (Detection)**: Given text content, detect VT location

## Available Reward Functions

### Recognition Task Rewards (`recognition_rewards.py`)

| Function | Description | Returns |
|----------|-------------|---------|
| `rec_format_reward` | Checks if output is wrapped in `\boxed{}` | 0.0 or 1.0 |
| `rec_exact_match_reward` | Exact string match (case-insensitive) | 0.0 or 1.0 |
| `rec_fuzzy_match_reward` | Levenshtein similarity ratio | 0.0 to 1.0 |
| `rec_character_accuracy_reward` | Character-level accuracy | 0.0 to 1.0 |
| `rec_word_level_reward` | Word-level F1 score | 0.0 to 1.0 |

**Required kwargs**:
- `gt_text`: List of ground truth text strings

### Detection Task Rewards (`detection_rewards.py`)

| Function | Description | Returns |
|----------|-------------|---------|
| `det_format_reward` | Checks for VT tokens in `\boxed{}` | 0.0 or 1.0 |
| `det_iou_reward` | Intersection over Union of patches | 0.0 to 1.0 |
| `det_precision_reward` | Precision of predicted patches | 0.0 to 1.0 |
| `det_recall_reward` | Recall of ground truth patches | 0.0 to 1.0 |
| `det_f1_reward` | F1 score (harmonic mean of precision/recall) | 0.0 to 1.0 |
| `det_center_distance_reward` | Distance-based reward | 0.0 to 1.0 |

**Required kwargs**:
- `gt_patches`: List of ground truth patch sets (list or set of integers)

**Optional kwargs for `det_center_distance_reward`**:
- `grid_width`: Width of patch grid (default: 10)
- `max_distance`: Maximum distance for normalization (default: 5.0)

### Task-Aware Rewards (`task_aware_rewards.py`)

| Function | Description | Returns |
|----------|-------------|---------|
| `task_aware_reward` | Auto-routes to rec/det reward based on task | 0.0 to 1.0 or None |
| `multi_task_reward` | Combines format + task-specific reward | 0.0 to 1.0 |
| `length_penalty_reward` | Penalizes too short/long outputs | 0.0 to 1.0 |
| `binary_correctness_reward` | Binary (0/1) correctness | 0.0 or 1.0 |

**Required kwargs**:
- `task`: List of task types ("rec" or "det")
- `gt_text`: List of ground truth texts (for rec tasks)
- `gt_patches`: List of ground truth patch sets (for det tasks)

### Format Rewards (`format_rewards.py`)

| Function | Description | Returns |
|----------|-------------|---------|
| `think_format_reward` | Checks for `<think>` tags | 0.0 or 1.0 |

## Usage Examples

### Basic Recognition Task

```python
from SPaTS.trainer.grpo.rewards import rec_exact_match_reward, rec_format_reward

reward_funcs = [
    rec_format_reward,          # Reward for correct format
    rec_exact_match_reward,     # Reward for exact text match
]

# Make sure your dataset has 'gt_text' column
# trainer = SPaSOTrainer(reward_funcs=reward_funcs, ...)
```

### Basic Detection Task

```python
from SPaTS.trainer.grpo.rewards import det_format_reward, det_f1_reward

reward_funcs = [
    det_format_reward,          # Reward for VT format
    det_f1_reward,              # Reward for patch detection F1
]

# Make sure your dataset has 'gt_patches' column
# trainer = SPaSOTrainer(reward_funcs=reward_funcs, ...)
```

### Mixed Task (task = "mix")

```python
from SPaTS.trainer.grpo.rewards import (
    multi_task_reward,
    think_format_reward,
    length_penalty_reward
)

reward_funcs = [
    think_format_reward,        # Reward for thinking format
    multi_task_reward,          # Auto task-aware reward
    length_penalty_reward,      # Encourage appropriate length
]

# Make sure your dataset has 'task', 'gt_text', and 'gt_patches' columns
# trainer = SPaSOTrainer(reward_funcs=reward_funcs, ...)
```

### Custom Reward Weights

You can assign different weights to different reward functions:

```python
trainer = SPaSOTrainer(
    reward_funcs=[
        rec_format_reward,
        rec_fuzzy_match_reward,
    ],
    reward_weights=[0.2, 0.8],  # 20% format, 80% accuracy
    ...
)
```

## Data Format Requirements

Your dataset should include the following columns based on your task:

### For Recognition (`rec`):
```json
{
  "image": "path/to/image.jpg",
  "prompt": {...},
  "gt_text": "HELLO WORLD"
}
```

### For Detection (`det`):
```json
{
  "image": "path/to/image.jpg",
  "prompt": {...},
  "gt_patches": [1, 2, 3, 4, 5, 23, 24, ...]
}
```

### For Mixed (`mix`):
```json
{
  "image": "path/to/image.jpg",
  "prompt": {
    "rec": {...},
    "det": {...}
  },
  "task": "rec",  // or "det"
  "gt_text": "HELLO WORLD",  // for rec tasks
  "gt_patches": [1, 2, 3, ...]  // for det tasks
}
```

## Expected Output Format

The model should output answers wrapped in LaTeX-style boxed notation:

### Recognition Output:
```
The text in the specified region is \boxed{HELLO WORLD}
```

### Detection Output:
```
The location is \boxed{<|Obj_1|><|Obj_2|><|Obj_3|>}
```

## Tips for Choosing Reward Functions

1. **Start Simple**: Begin with format + basic accuracy rewards
2. **Use Fuzzy Matching for OCR**: Text recognition often has minor errors
3. **Combine Multiple Metrics**: Use both precision and recall for detection
4. **Weight Appropriately**: Format rewards ensure structure, accuracy rewards ensure correctness
5. **Monitor Training**: Use wandb/logging to see which rewards are being optimized

## Example Training Command

```bash
accelerate launch \
    --config_file configs/deepspeed_zero3.yaml \
    src/SPaTS/spaso_train.py \
    --model_name_or_path Qwen/Qwen2.5-VL-3B-Instruct \
    --task rec \
    --stage rl \
    --reward_funcs rec_format_reward rec_fuzzy_match_reward \
    --reward_weights 0.2 0.8 \
    --output_dir ./outputs/grpo-rec
```
