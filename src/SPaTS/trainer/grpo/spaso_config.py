# Copyright 2025 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from dataclasses import dataclass, field
from trl import GRPOConfig, ScriptArguments, ModelConfig
from typing import Optional
import warnings


@dataclass
class SPaSOConfig(GRPOConfig):
    """
    Configuration class for SPaSOTrainer.
    Inherits from GRPOConfig and adds specific parameters for SPaTS models.
    """

    # SPaTS specific arguments
    enable_visual_loss: bool = field(
        default=True,
        metadata={"help": "Whether to enable SFT loss for SPaTS models."},
    )
    use_reward_masks: bool = field(
        default=False,
        metadata={"help": "Whether to use reward masks to focus on specific tokens during RL training."},
    )
    visual_loss_weight: float = field(
        default=0.2,
        metadata={"help": "Weight for SFT loss compared to text generation loss."},
    )
    # Inherits all standard GRPO arguments like:
    # - num_generations
    # - max_completion_length
    # - beta (KL coef)
    # - loss_type
    # - vllm integration settings
    # ...
    
@dataclass
class SPaTSScriptArguments(ScriptArguments):
    wandb_project: str = field(
        default="SPaTS",
        metadata={"help": "Weights & Biases project name."},
    )
    wandb_group: str = field(
        default="SPaSO",
        metadata={"help": "Weights & Biases run group."},
    )
    dataset_root: str = field(
        default="data/SPaTS",
        metadata={"help": "The root folder containing processed datasets."},
    )
    stage: str = field(
        default="pt",
        metadata={"help": "Training stage: 'pt' (post-train) or 'rl' (reinforce)."},
    )
    task: str = field(
        default="spot",
        metadata={"help": "The task type: if stage is 'pt', 'spot' for spotting, 'kie' for key information extraction, 'mix' for mixed tasks, else if stage is 'rl', 'rec' for recognition, 'det' for detection."},
    )
    datasets: str = field(
        default="all",
        metadata={"help": "The name of the dataset to use (via the datasets library), separated by ':'."},
    )
    gt_type: str = field(
        default="relative",
        metadata={"help": "The type of bboxes' gt references in annotations. Options: 'absolute', 'relative'."},
    )   
    max_pixels: Optional[int] = field(
        default=451584,
        metadata={"help": "Maximum number of pixels for the image (for QwenVL)"},
    )
    min_pixels: Optional[int] = field(
        default=3136,
        metadata={"help": "Minimum number of pixels for the image (for QwenVL)"},
    )
    max_anyres_num: Optional[int] = field(
        default=12,
        metadata={"help": "Maximum number of anyres blocks for the image (for InternVL)"},
    )
    val_split_ratio: float = field(
        default=0.0,
        metadata={"help": "Ratio of validation split, default 0.0"},
    )
    random_select_patch: bool = field(
        default=True,
        metadata={
            "help": "Whether to randomly select patches during training."
        },
    )
    random_select_patch_num: int = field(
        default=5,
        metadata={
            "help": "Number of patches to randomly select if random_select_patch is True."
        },
    )


@dataclass
class SPaTSModelConfig(ModelConfig):
    model_name_or_path: Optional[str] = field(
        default=None,
        metadata={"help": "Model checkpoint for weights initialization."},
    )
    
    model_revision: str = field(
        default="main",
        metadata={"help": "Specific model version to use. It can be a branch name, a tag name, or a commit id."},
    )
    
    dtype: Optional[str] = field(
        default=None,
        metadata={
            "help": "Override the default `torch.dtype` and load the model under this dtype.",
            "choices": ["auto", "bfloat16", "float16", "float32"],
        },
    )
    
    trust_remote_code: bool = field(
        default=False,
        metadata={
            "help": "Whether to allow for custom models defined on the Hub in their own modeling files. This option "
            "should only be set to `True` for repositories you trust and in which you have read the code, as it will "
            "execute code present on the Hub on your local machine."
        },
    )
    
    attn_implementation: Optional[str] = field(
        default=None,
        metadata={
            "help": "Which attention implementation to use. You can run `--attn_implementation=flash_attention_2`, in "
            "which case you must install this manually by running `pip install flash-attn --no-build-isolation`."
        },
    )
    # Deprecated params
    torch_dtype: Optional[str] = field(
        default=None,
        metadata={
            "help": "Override the default `torch.dtype` and load the model under this dtype.",
            "choices": ["auto", "bfloat16", "float16", "float32"],
        },
    )
    
    freeze_vision_modules: bool = field(
        default=False,
        metadata={
            "help": "Whether to freeze vision modules during finetuning.",
        },
    )
    

    def __post_init__(self):
        if self.torch_dtype and not self.dtype:
            warnings.warn(
                "`torch_dtype` is deprecated and will be removed in version 0.27.0, please use `dtype` instead.",
                DeprecationWarning,
            )
            self.dtype = self.torch_dtype
