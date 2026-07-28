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
from typing import Optional
import warnings

from transformers import TrainingArguments


@dataclass
class SPaTSSFTConfig(TrainingArguments):
    # Parameters that control the model and reference model
    model_init_kwargs: Optional[dict] = field(
        default=None,
        metadata={
            "help": "Keyword arguments for `transformers.AutoModelForCausalLM.from_pretrained`, used when the `model` "
            "argument of the `GRPOTrainer` is provided as a string."
        },
    )
    remove_unused_columns: Optional[bool] = field(
        default=False,
        metadata={
            "help": "Whether to only keep the column 'prompt' in the dataset. If you use a custom reward function "
            "that requires any column other than 'prompts' and 'completions', you should keep this to `False`."
        },
    )
    gradient_checkpointing: bool = field(
        default=True,
        metadata={
            "help": "If True, use gradient checkpointing to save memory at the expense of slower backward pass."
        },
    )
    # Parameters that control the training
    learning_rate: float = field(
        default=1e-6,
        metadata={
            "help": "Initial learning rate for `AdamW` optimizer. The default value replaces that of "
            "`transformers.TrainingArguments`."
        },
    )
    use_bbox_loss: bool = field(
        default=True,
        metadata={
            "help": "Whether to use bbox loss during training."
        },
    )
    use_score_loss: bool = field(
        default=True,
        metadata={
            "help": "Whether to use score loss during training."
        },
    )
    use_bezier_loss: bool = field(
        default=True,
        metadata={
            "help": "Whether to use bezier loss during training."
        },
    )
    use_point_loss: bool = field(
        default=True,
        metadata={
            "help": "Whether to use point loss during training."
        },
    )
    decoder_warmup_steps: int = field(
        default=800,
        metadata={
            "help": "Number of steps for the warmup in the lr scheduler."
        },
    )
    freeze_scale_after_warmup: bool = field(
        default=True,
        metadata={
            "help": "Whether to freeze the scale parameters of L2NormLayer after warmup. Only applicable if `use_l2norm` is True."
        },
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
    use_sft_vp_mask: bool = field(
        default=True
    )


@dataclass
class SPaTSScriptArguments(object):
    wandb_project: str = field(
        default="SPaTS",
        metadata={"help": "Weights & Biases project name."},
    )
    wandb_group: str = field(
        default="SFT",
        metadata={"help": "Weights & Biases run group."},
    )
    full_logging: bool = field(
        default=False,
        metadata={"help": "If True, enables full logging."},
    )
    dataset_root: str = field(
        default="data/SPaTS",
        metadata={"help": "The root folder containing processed datasets."},
    )
    task: str = field(
        default="spot",
        metadata={"help": "The training task, options: 'spot', 'kie'."},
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


@dataclass
class SPaTSModelConfig(object):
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
    use_geometry_interaction: bool = field(
        default=True,
        metadata={
            "help": "Whether to use the Geometric Interaction Module in the decoder.",
        },
    )
    use_visual_prototype_projection: bool = field(
        default=True,
        metadata={
            "help": "Whether to use visual prototype projection in the decoder.",
        },
    )
    use_minivp: bool = field(
        default=True,
        metadata={
            "help": "Whether to fuse visual prototype features and text features for each object into a single representation for decoding.",
        },
    )
    use_norm_before_scale: bool = field(
        default=True,
        metadata={
            "help": "Whether to use L2 normalization in the decoder.",
        },
    )
    norm_type: Optional[str] = field(
        default="l2norm",
        metadata={
            "help": "The type of normalization to use in the decoder. Options: 'l2norm', 'rmsnorm'. Only applicable if `use_norm_before_scale` is True."
        },
    )
    

    def __post_init__(self):
        if self.torch_dtype and not self.dtype:
            warnings.warn(
                "`torch_dtype` is deprecated and will be removed in version 0.27.0, please use `dtype` instead.",
                DeprecationWarning,
            )
            self.dtype = self.torch_dtype