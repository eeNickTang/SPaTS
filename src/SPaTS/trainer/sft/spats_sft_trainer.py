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
import re
import torch
import PIL.Image
import numpy as np
from packaging import version
from collections import defaultdict
from datasets import Dataset, IterableDataset
from typing import Optional, Union, Sized

import deepspeed
import transformers
from transformers import (
    AutoProcessor,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    Trainer,
    TrainerCallback,
)
from torch.utils.data import Sampler
import torch.nn.functional as F
from torchvision.ops.boxes import box_area
from accelerate.utils import is_peft_model, set_seed


from SPaTS.trainer.sft import SPaTSSFTConfig, SPaTSScriptArguments, SPaTSModelConfig
from SPaTS.models import SPaTSForConditionalGeneration, VisonTextProcessingClass, parse_visual_tokens_into_completion



class FreezeDEACallback(TrainerCallback):
    """
    Callback to freeze DirectionalEmbeddingAlignment's linear layer weights after warmup.
    """
    def __init__(self, warmup_steps=150):
        """
        Args:
            warmup_steps: Maximum steps for warmup
        """
        self.warmup_steps = warmup_steps
        self._has_frozen = False

    def on_step_end(self, args, state, control, **kwargs):
        """Called at the end of each training step."""
        _ = args, control, kwargs  # Unused
        if self._has_frozen:
            return

        # Check if warmup is over
        is_warmup_over = (state.global_step >= self.warmup_steps)

        if is_warmup_over:
            model = kwargs.get('model')
            if model is not None:
                self._freeze_scale(model)
                self._has_frozen = True

    def _freeze_scale(self, model):
        """Freeze DirectionalEmbeddingAlignment's linear layer weights."""
        frozen_count = 0
        for name, param in model.named_parameters():
            if 'dea.scale' in name:
                param.requires_grad = False
                frozen_count += 1


class RepeatRandomSampler(Sampler):
    """
    Sampler that repeats the indices of a dataset in a structured manner.

    Args:
        data_source (`Sized`):
            Dataset to sample from.
        mini_repeat_count (`int`):
            Number of times to repeat each index per batch.
        batch_size (`int`, *optional*, defaults to `1`):
            Number of unique indices per batch.
        repeat_count (`int`, *optional*, defaults to `1`):
            Number of times to repeat the full sampling process.
        seed (`int` or `None`, *optional*, defaults to `None`):
            Random seed for reproducibility.
    """

    def __init__(
        self,
        data_source: Sized,
        mini_repeat_count: int,
        batch_size: int = 1,
        repeat_count: int = 1,
        seed: Optional[int] = None,
        num_processes: int = 1,
        gradient_accumulation_steps: int = 1
    ):
        self.data_source = data_source
        self.mini_repeat_count = mini_repeat_count
        self.batch_size = batch_size
        self.repeat_count = repeat_count
        self.num_samples = len(data_source)
        self.seed = seed
        self.num_processes = num_processes
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.generator = torch.Generator()
        if seed is not None:
            self.generator.manual_seed(seed)

    def __iter__(self):
        indexes = torch.randperm(self.num_samples, generator=self.generator).tolist()
        indexes = [indexes[i : i + self.batch_size] for i in range(0, len(indexes) // self.batch_size * self.batch_size, self.batch_size)]
        for chunk in indexes:
            for _ in range(self.repeat_count):
                for accumultaion_step_idx in range(self.gradient_accumulation_steps):
                    accumulation_chunk = chunk[accumultaion_step_idx::self.gradient_accumulation_steps]
                    chunk_idx = torch.arange(0, len(accumulation_chunk), dtype=torch.long)[:, None].repeat_interleave(self.mini_repeat_count, -1).view(-1)
                    for index in chunk_idx:
                        yield accumulation_chunk[index]

    def __len__(self) -> int:
        return self.num_samples * self.mini_repeat_count * self.repeat_count


class SPaTSSFTTrainer(Trainer):

    def __init__(
        self,
        model: Union[str, PreTrainedModel],
        script_args: SPaTSScriptArguments = None,
        training_args: SPaTSSFTConfig = None,
        model_args: SPaTSModelConfig = None,
        train_dataset: Optional[Union[Dataset, IterableDataset]] = None,
        eval_dataset: Optional[Union[Dataset, IterableDataset, dict[str, Union[Dataset, IterableDataset]]]] = None,
        callbacks: Optional[list[TrainerCallback]] = None,
        optimizers: tuple[Optional[torch.optim.Optimizer], Optional[torch.optim.lr_scheduler.LambdaLR]] = (None, None),
        **kwargs
    ):
        # Args
        _ = kwargs  # Unused
        assert script_args is not None and training_args is not None and model_args is not None
        self.script_args = script_args
        args = training_args
        self.model_args = model_args

        # Models
        # Trained model
        model_init_kwargs = args.model_init_kwargs or {}
        # Remember to modify it in the invernvl
        model_init_kwargs["attn_implementation"] = model_args.attn_implementation
        if model_init_kwargs.get("torch_dtype") is None:
            model_init_kwargs["torch_dtype"] = 'bfloat16'
        
        assert isinstance(model, str), "model must be a string in the current implementation"
        model_id = model
        torch_dtype = model_init_kwargs.get("torch_dtype")
        if isinstance(torch_dtype, torch.dtype) or torch_dtype == "auto" or torch_dtype is None:
            pass  # torch_dtype is already a torch.dtype or "auto" or None
        elif isinstance(torch_dtype, str):  # it's a str, but not "auto"
            torch_dtype = getattr(torch, torch_dtype)
        else:
            raise ValueError(
                "Invalid `torch_dtype` passed to `GRPOConfig`. Expected either 'auto' or a string representing "
                f"a `torch.dtype` (e.g., 'float32'), but got {torch_dtype}."
            )
        # Update model_init_kwargs with the converted dtype
        model_init_kwargs["torch_dtype"] = torch_dtype
        # Disable caching if gradient checkpointing is enabled (not supported)
        model_init_kwargs["use_cache"] = (
            False if args.gradient_checkpointing else model_init_kwargs.get("use_cache")
        )
        
        self.dtype = torch_dtype if isinstance(torch_dtype, torch.dtype) else None

        model_cls = SPaTSForConditionalGeneration
        model_config, model_init_kwargs = model_cls.config_class.from_pretrained(model_id, return_unused_kwargs=True, **model_init_kwargs)
        model_config.update({
            # ped config
            "ped": {
                "name": "PatchEnhancedDecoder",
                "attn_implementation": "flash_attention_2",
                "hidden_size": model_config.vision_config.hidden_size,
                "intermediate_size": model_config.vision_config.intermediate_size,
                "llm_hidden_state": model_config.text_config.hidden_size,
                "num_heads": model_config.vision_config.num_heads,
                "spatial_merge_size": model_config.vision_config.spatial_merge_size,
                "patch_size": model_config.vision_config.patch_size,
                "use_geometry_interaction": model_args.use_geometry_interaction
            },
            "use_visual_prototype_projection": model_args.use_visual_prototype_projection,
            "dea":{
                "use_norm_before_scale": model_args.use_norm_before_scale,
                "norm_type": model_args.norm_type if model_args.use_norm_before_scale else None
            }
        })
        
        use_cache = model_init_kwargs.pop("use_cache", None)
        torch_dtype = model_init_kwargs.get("dtype")
        model_config.text_config.use_cache = use_cache
        model_config.vision_config.torch_dtype = torch_dtype
        # Set torch_dtype in config so decoder can use it during initialization
        model_config.dtype = torch_dtype
        model = model_cls.from_pretrained(model_id, config=model_config, **model_init_kwargs).to(torch_dtype)
        self.model_patch_size = model.config.vision_config.patch_size

        # Freeze vision modules
        if model_args.freeze_vision_modules:
            print("Freezing vision modules...")
            for n, p in model.named_parameters():
                if any(keyword in n for keyword in ['visual']):
                    p.requires_grad = False
        
        # Enable gradient checkpointing if requested
        if args.gradient_checkpointing:
            model = self._enable_gradient_checkpointing(model, args)

        # Processing class
        processing_class = AutoProcessor.from_pretrained(model_id, trust_remote_code=model_init_kwargs.get("trust_remote_code", None))
        for component, processing_keyword in [('image_processor', 'max_pixels'), ('image_processor', 'min_pixels')]:
            processing_component = getattr(processing_class, component, processing_class)
            setattr(processing_component, processing_keyword, getattr(script_args, processing_keyword))
        if getattr(processing_class, "tokenizer",  None) is not None:
            pad_token_id = processing_class.tokenizer.pad_token_id
            processing_class.pad_token_id = pad_token_id
            processing_class.eos_token_id = processing_class.tokenizer.eos_token_id
        else:
            assert isinstance(processing_class, PreTrainedTokenizerBase), "processing_class must be an instance of PreTrainedTokenizerBase if it has no tokenizer attribute"
            pad_token_id = processing_class.pad_token_id
        processing_class = VisonTextProcessingClass(processing_class)
        
        # Data collator
        def data_collator(features):
            return features

        # Initialize the metrics
        self._metrics = defaultdict(list)

        # Add FreezeL2NormCallback if using l2norm
        if model_args.use_norm_before_scale and args.freeze_scale_after_warmup:
            callbacks = callbacks or []
            freeze_l2norm_callback = FreezeDEACallback(
                warmup_steps=args.decoder_warmup_steps
            )
            callbacks.append(freeze_l2norm_callback)
            

        super().__init__(
            model=model,
            args=args,
            data_collator=data_collator,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processing_class,
            callbacks=callbacks,
            optimizers=optimizers,
        )

        # align processing_class.tokenizer.vocab_size with self.model.model.language_model.embed_tokens vocab_size 
        with deepspeed.zero.GatheredParameters([model.model.language_model.embed_tokens.weight], enabled=True):
            # model.model.embed_tokens.shape
            self.model_embed_token_size = model.model.language_model.embed_tokens.weight.shape[0]
        processing_class.prepare(self.model_embed_token_size)

        set_seed(args.seed, device_specific=True)


    def _enable_gradient_checkpointing(self, model: SPaTSForConditionalGeneration, args) -> PreTrainedModel:
        """Enables gradient checkpointing for the model."""
        # Ensure use_cache is disabled
        model.config.use_cache = False

        gradient_checkpointing_kwargs = args.gradient_checkpointing_kwargs or {}
        if "use_reentrant" not in gradient_checkpointing_kwargs:
            gradient_checkpointing_kwargs["use_reentrant"] = False

        # Enable gradient checkpointing on the base model for PEFT
        if is_peft_model(model):
            model.base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=gradient_checkpointing_kwargs)
        # Enable gradient checkpointing for non-PEFT models
        else:
            if getattr(model, "language_model", None) is not None:
                # For InternVL; these operations are copied from the original training script of InternVL
                model.language_model.config.use_cache = False
                model.visual.gradient_checkpointing = True
                model.language_model._set_gradient_checkpointing()
                model.visual._set_gradient_checkpointing()
                # This line is necessary, otherwise the `model.gradient_checkpointing_enable()` will be executed during the training process, leading to an error since InternVL does not support this operation.
                args.gradient_checkpointing = False
            else:
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=gradient_checkpointing_kwargs)


        gradient_checkpointing_kwargs = args.gradient_checkpointing_kwargs or {}
        use_reentrant = (
            "use_reentrant" not in gradient_checkpointing_kwargs or gradient_checkpointing_kwargs["use_reentrant"]
        )

        # CRITICAL: Enable input require grads for DeepSpeed ZeRO3 + bfloat16
        # Without this, the decoder inputs (feats) won't have gradients, causing
        # bezier, bbox, and point predictions to have no gradients
        # This is needed for both reentrant and non-reentrant modes in DeepSpeed
        if use_reentrant:
            model.enable_input_require_grads()

        return model

    def _prepare_inputs(self, inputs):
        # Simple pass-through, just like original
        return inputs

    @staticmethod
    def box_cxcywh_to_xyxy(x):
        x_c, y_c, w, h = x.unbind(-1)
        b = [(x_c - 0.5 * w), (y_c - 0.5 * h),
            (x_c + 0.5 * w), (y_c + 0.5 * h)]
        return torch.stack(b, dim=-1)
    
    @staticmethod
    def box_xyxy_to_cxcywh(x):
        x0, y0, x1, y1 = x.unbind(-1)
        b = [(x0 + x1) / 2, (y0 + y1) / 2,
            (x1 - x0), (y1 - y0)]
        return torch.stack(b, dim=-1)
    
    @staticmethod
    def box_iou(boxes1, boxes2):
        area1 = box_area(boxes1)
        area2 = box_area(boxes2)

        lt = torch.max(boxes1[:, None, :2], boxes2[:, :2])  # [N,M,2]
        rb = torch.min(boxes1[:, None, 2:], boxes2[:, 2:])  # [N,M,2]

        wh = (rb - lt).clamp(min=0)  # [N,M,2]
        inter = wh[:, :, 0] * wh[:, :, 1]  # [N,M]

        union = area1[:, None] + area2 - inter
        
        # Safe division
        union = torch.clamp(union, min=1e-6)

        iou = inter / union
        return iou, union

    def generalized_box_iou(self, boxes1, boxes2):
        """
        Generalized IoU from https://giou.stanford.edu/

        The boxes should be in [x0, y0, x1, y1] format

        Returns a [N, M] pairwise matrix, where N = len(boxes1)
        and M = len(boxes2)
        """
        # degenerate boxes gives inf / nan results
        # so do an early check
        # assert (boxes1[:, 2:] >= boxes1[:, :2]).all(), f"boxes1 is degenerate with shape {boxes1.shape} and values {boxes1}"
        # assert (boxes2[:, 2:] >= boxes2[:, :2]).all(), f"boxes2 is degenerate with shape {boxes2.shape} and values {boxes2}"
        
        # Enforce minimum width/height for stability to prevent division by zero in gradients
        eps = 1e-6
        
        # Helper to ensure x2 > x1 + eps, y2 > y1 + eps without changing center too much
        def validate_boxes(boxes):
            w = (boxes[:, 2] - boxes[:, 0]).clamp(min=eps)
            h = (boxes[:, 3] - boxes[:, 1]).clamp(min=eps)
            
            # Reconstruct with valid wh, keeping center/p1 roughly same
            new_boxes = torch.stack([
                boxes[:, 0],
                boxes[:, 1],
                boxes[:, 0] + w,
                boxes[:, 1] + h
            ], dim=1)
            return new_boxes

        boxes1 = validate_boxes(boxes1)
        boxes2 = validate_boxes(boxes2)

        iou, union = self.box_iou(boxes1, boxes2)

        lt = torch.min(boxes1[:, None, :2], boxes2[:, :2])
        rb = torch.max(boxes1[:, None, 2:], boxes2[:, 2:])

        wh = (rb - lt).clamp(min=eps)  # [N,M,2]
        area = wh[:, :, 0] * wh[:, :, 1]  # Already clamped components, no need to add eps here again
        
        # Safety for division
        safe_area = torch.clamp(area, min=eps)

        return iou - (area - union) / safe_area, iou
    
    def bezier_sample_loss(self, pred_beziers, gt_beziers, num_samples=20):
        """
        计算 bezier 曲线的采样损失和几何 IoU 损失

        Args:
            pred_beziers: [Batch, 8, 2]
                        预测的控制点。前4个点是上曲线，后4个点是下曲线。
            gt_beziers:   [Batch, 8, 2]
                        真值控制点。
            num_samples:  int
                        每条曲线上采样的点数，默认 20。

        Returns:
            bezier_loss: Scalar Tensor
            curve_giou: Scalar Tensor (用于监控)
        """
        device = pred_beziers.device
        batch_size = pred_beziers.shape[0]
        dtype = pred_beziers.dtype

        # Cast to float32 for numerical stability
        pred_beziers = pred_beziers.float()
        gt_beziers = gt_beziers.float()
        calc_dtype = torch.float32

        # 1. 形状标准化 -> [Batch * 2, 4, 2]
        pred_curves = pred_beziers.view(-1, 4, 2)
        gt_curves = gt_beziers.view(-1, 4, 2)

        # 2. 生成伯恩斯坦基矩阵 (Bernstein Matrix)
        t = torch.linspace(0, 1, num_samples, device=device, dtype=calc_dtype)
        c0 = (1 - t) ** 3
        c1 = 3 * (1 - t) ** 2 * t
        c2 = 3 * (1 - t) * t ** 2
        c3 = t ** 3
        bernstein = torch.stack([c0, c1, c2, c3], dim=1)  # [num_samples, 4]

        # 3. 采样点
        pred_sampled = torch.einsum('ni, bix -> bnx', bernstein, pred_curves)  # [Batch*2, num_samples, 2]
        gt_sampled = torch.einsum('ni, bix -> bnx', bernstein, gt_curves)      # [Batch*2, num_samples, 2]

        # 4. L1 采样损失 (原有的)
        dist_loss = F.l1_loss(pred_sampled, gt_sampled, reduction='none')
        curve_loss = dist_loss.mean(dim=[1, 2])  # [Batch*2]
        curve_loss = curve_loss.view(batch_size, 2)
        sample_loss = curve_loss.sum(dim=1)  # [Batch]
        l1_loss = sample_loss.mean()

        # 5. 曲线 GIoU 损失
        # 计算采样点的包围盒
        # pred_sampled: [Batch*2, N, 2] -> min/max gives [Batch*2, 2]
        pred_boxes = torch.stack([
            pred_sampled.min(dim=1)[0],  # [Batch*2, 2] min coords
            pred_sampled.max(dim=1)[0]   # [Batch*2, 2] max coords
        ], dim=1)  # [Batch*2, 2, 2] -> [x1, y1, x2, y2]

        gt_boxes = torch.stack([
            gt_sampled.min(dim=1)[0],
            gt_sampled.max(dim=1)[0]
        ], dim=1)

        # 展平为 [Batch*2, 4]
        pred_boxes = pred_boxes.reshape(-1, 4)
        gt_boxes = gt_boxes.reshape(-1, 4)

        # 计算 GIoU
        giou, iou = self.generalized_box_iou(pred_boxes, gt_boxes)
        curve_giou = torch.diag(giou).mean()  # 取对角线并平均
        curve_iou = torch.diag(iou).mean()  # 监控 IoU

        # 6. 组合损失
        # L1 loss 确保点对点准确，GIoU loss 确保整体几何位置准确
        bezier_loss = l1_loss

        return bezier_loss.to(dtype), curve_giou.to(dtype), curve_iou.to(dtype)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        _ = num_items_in_batch  # Unused
        if return_outputs:
            raise ValueError("The SPaTSTrainer does not support returning outputs")

        prompt_text = [self.processing_class.apply_chat_template(i['prompt'], tokenize=False, add_generation_prompt=True) for i in inputs]
        
        images = []
        completions = []
        solutions = []
        for idx, x in enumerate(inputs):
            # input_images
            assert len(x['image_path']) == 1, "current support only an image per sample"

            for img in x['image_path']:
                image = PIL.Image.open(img)
                try:
                    w, h = image.size
                    if w < 2*self.model_patch_size or h < 2*self.model_patch_size:
                        if w < h:
                            new_w = 2*self.model_patch_size
                            new_h = int(h * (2*self.model_patch_size / w))
                        else:
                            new_h = 2*self.model_patch_size
                            new_w = int(w * (2*self.model_patch_size / h))
                    image = image.resize((new_w, new_h), PIL.Image.Resampling.LANCZOS)
                except:
                    pass
                images.append(image)
            
            # completion
            im_w, im_h = image.size
            patch_w = round(im_w / (2*self.model_patch_size))
            _ = round(im_h / (2*self.model_patch_size))  # patch_h not used

            solution = x['solution']
            completion = solution['text']
            pattern = r'(<\|Obj_(\d+)\|>)'
            obj_in_completion = re.findall(pattern, completion)
            obj_strs = [i[0] for i in obj_in_completion]
            objs = [solution['objects'][int(i[1])] for i in obj_in_completion]
            pattern_without_matching = r'<\|Obj_\d+\|>'
            completion_parts = re.split(pattern_without_matching, completion)
            
            completion_with_vt = completion_parts[0]
            new_objs = []
            for obj_str, completion_part, obj in zip(obj_strs, completion_parts[1:], objs):
                obj_ = obj.copy()
                
                selected_patches = np.array(obj_['patches'])
                if self.args.random_select_patch_num < 0:
                    pick_patch = selected_patches.copy()
                elif self.args.random_select_patch is False:
                    selected_patches_x, selected_patches_y = selected_patches % patch_w, selected_patches // patch_w
                    
                    left_patches_m = selected_patches_x == selected_patches_x.min()
                    right_patches_m = selected_patches_x == selected_patches_x.max()
                    top_patches_m = selected_patches_y == selected_patches_y.min()
                    bottom_patches_m = selected_patches_y == selected_patches_y.max()
                    centre_patches_m = (left_patches_m + right_patches_m + top_patches_m + bottom_patches_m) == 0                        
                    
                    left_patches, right_patches, top_patches, bottom_patches, centre_patches = \
                        selected_patches[left_patches_m], \
                        selected_patches[right_patches_m], \
                        selected_patches[top_patches_m], \
                        selected_patches[bottom_patches_m], \
                        selected_patches[centre_patches_m]
                    if centre_patches_m.sum() == 0:
                        centre_patches = selected_patches
                        
                    pick_patch = np.array([np.random.choice(centre_patches), np.random.choice(left_patches), np.random.choice(top_patches), np.random.choice(right_patches), np.random.choice(bottom_patches)])
                else:
                    if selected_patches.shape[0] < self.args.random_select_patch_num:
                        pick_patch = np.random.choice(selected_patches, self.args.random_select_patch_num, replace=True)
                    else:
                        pick_patch = np.random.choice(selected_patches, self.args.random_select_patch_num, replace=False)
            
                obj_['picked'] = pick_patch
                obj_['size'] = (im_w, im_h)
                new_objs.append(obj_)
                completion_with_vt += self.processing_class.pid2vt(pick_patch) + completion_part

            solutions.append({
                'text': solution['text'],
                'objects': new_objs,
                
            })
            completions.append(completion_with_vt + self.processing_class.tokenizer.eos_token)

        # tokenizing
        prompt_inputs = self.processing_class(
            text=prompt_text,
            images=images,
            return_tensors='pt',
            padding=True,
            padding_side='left',
            add_special_tokens=False
        )
        prompt_inputs = super()._prepare_inputs(prompt_inputs)
        prompt_ids, prompt_mask = prompt_inputs["input_ids"], prompt_inputs["attention_mask"]
        batch_size = prompt_ids.size(0)
        prompt_length = prompt_ids.size(1)
        multimodal_inputs = {
            'image_grid_thw': prompt_inputs['image_grid_thw'],
            'pixel_values': prompt_inputs['pixel_values']
        }
        # Clean up to save memory
        del images, prompt_inputs, prompt_text

        completion_inputs = self.processing_class(
            text=completions,
            return_tensors='pt',
            padding=True,
            padding_side='right',
            add_special_tokens=False
        )
        completion_inputs = super()._prepare_inputs(completion_inputs)
        
        completion_ids, completion_mask = completion_inputs["input_ids"], completion_inputs["attention_mask"]
        # Clean up to save memory
        del completion_inputs, completions

        # prepare for Robust Per-token Cross-Entropy Loss.
        has_objects_mask = []
        loss_masks = []
        gt_bboxes = []
        gt_points = []
        gt_beziers = []
        vision_patch_nums = torch.nn.functional.pad((multimodal_inputs['image_grid_thw'].cumprod(-1)[:, -1] // (self.model.config.vision_config.spatial_merge_size ** 2)).cumsum(-1), (1, 0), 'constant', 0)
        all_vision_patch_nums = vision_patch_nums[-1]
        for sol, vpn in zip(solutions, vision_patch_nums[:-1]):
            batch_has_obj : bool = len(sol['objects']) != 0
            has_objects_mask.append(batch_has_obj)
            for obj in sol['objects']:
                this_object_loss_mask = torch.zeros((obj['picked'].shape[0], all_vision_patch_nums), device=self.accelerator.device, dtype=torch.bool)
                this_object_loss_mask[:, vpn.item() + np.array(obj['patches'])] = True
                this_object_loss_mask[np.arange(obj['picked'].shape[0]), vpn.item() + obj['picked']] = False
                loss_masks.append(this_object_loss_mask)
                # obj['bbox']: x1, y1, x2, y2. Value in [0, 1].
                if self.script_args.gt_type == "absolute":
                    im_w, im_h = obj['size']
                    abs_bbox = [
                        obj['bbox'][0] / im_w,
                        obj['bbox'][1] / im_h,
                        obj['bbox'][2] / im_w,
                        obj['bbox'][3] / im_h,
                    ]
                    gt_bboxes.append(abs_bbox)

                    if 'point' in obj:
                        gt_points.append([obj['point'][0] / im_w, obj['point'][1] / im_h])
                    if 'bezier_pts' in obj:
                        gt_bez = np.array(obj['bezier_pts'], dtype=np.float32)
                        gt_bez[0::2] /= im_w
                        gt_bez[1::2] /= im_h
                        gt_beziers.append(gt_bez.tolist())
                else:
                    gt_bboxes.append(obj['bbox'])
                    if 'point' in obj:
                        gt_points.append(obj['point'])
                    if 'bezier_pts' in obj:
                        gt_beziers.append(obj['bezier_pts'])
                
        assert len(has_objects_mask) == batch_size
        
        if sum(has_objects_mask) > 0:
            loss_masks = torch.cat(loss_masks, dim=0)
            loss_masks = torch.nn.functional.pad(loss_masks, (self.model_embed_token_size, 0), 'constant', False)
            gt_bboxes = torch.Tensor(gt_bboxes).to(self.accelerator.device).to(self.dtype)
            if len(gt_bboxes.shape) == 1:
                gt_bboxes = gt_bboxes.unsqueeze(dim=-1).repeat_interleave(4, dim=-1)

            if len(gt_points) > 0:
                gt_points = torch.Tensor(gt_points).to(self.accelerator.device).to(self.dtype)
            if len(gt_beziers) > 0:
                gt_beziers = torch.Tensor(gt_beziers).to(self.accelerator.device).to(self.dtype)


        # Concatenate for full sequence
        input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)

        input_ids = self.processing_class.assign_to_global_vt_id(input_ids, multimodal_inputs['image_grid_thw'])

        # Get the current policy's log probabilities
        model_output = model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True, **multimodal_inputs)

        logits = model_output.logits[:, prompt_length-1:-1, :]  # (B, L, V)
        input_ids = input_ids[:, prompt_length:]  # (B, L-1), exclude the first input ID since we don't have logits for it
        if self.args.use_sft_vp_mask:
            if sum(has_objects_mask) > 0:
                visual_patch_mask = input_ids >= self.model_embed_token_size
                logits[visual_patch_mask] = logits[visual_patch_mask].masked_fill(loss_masks, float("-inf"))
            else:
                # when there is no object, we do not apply any vp mask
                pass
        
        # decode to bbox
        last_hidden_state = model_output.hidden_states[-1] # [B, Seq, D]
        
        # 准备输入给 parse_visual_tokens_into_completion
        # 目标形状: [Seq_len, Layers=1, BS, 1, D]
        hidden_states = last_hidden_state[:, prompt_length-1:-1, :] # [B, Seq, D]
        hidden_states = hidden_states.permute(1, 0, 2) # [Seq, B, D]
        hidden_states = hidden_states.unsqueeze(1).unsqueeze(-2).contiguous()
        completions, text_feats, _, _, _, vt_feats, _ = parse_visual_tokens_into_completion(self.processing_class, completion_ids, hidden_states, torch.tensor([False] * batch_size), model_output.past_image_embeds, multimodal_inputs['image_grid_thw']) # hidden_states: [N, Layers, BS, D]
        
        del last_hidden_state, hidden_states
        
        low_res_image_embeds = model_output.past_image_embeds
        high_res_image_embeds = model_output.past_high_res_image_embeds
        visual_pe = model_output.past_visual_pe
        
        # warm up stage: using visual prototype rather than hidden features to feed into decoder.
        decoded_list = model(text_feats, vt_feats, low_res_image_embeds, high_res_image_embeds, multimodal_inputs['image_grid_thw'], visual_pe, is_main=False)
        
        # rm dummy entries
        decoded_list.rm_dummy(has_objects_mask, device=self.accelerator.device)
        
        del model_output

        # token loss
        logit_log_probs = logits.log_softmax(dim=-1)
        token_log_prob = torch.gather(logit_log_probs, dim=-1, index=input_ids.unsqueeze(-1)).squeeze(-1)
        per_token_loss = -token_log_prob
        sft_loss = ((per_token_loss * completion_mask).sum(dim=-1) / (completion_mask.sum(dim=-1) + 1e-4)).to(logits.dtype)
        self._metrics['sft_loss'].append(self.accelerator.gather_for_metrics(sft_loss).mean().item())
        

        if self.args.use_bezier_loss:
            if sum(has_objects_mask) > 0:
                pred_beziers = decoded_list['pred_beziers']

                # ===== DEBUG: 检查预测值的分布 =====
                if self.state.global_step < 150 and self.script_args.full_logging:
                    pred_mean = pred_beziers.mean().item()
                    pred_std = pred_beziers.std().item()
                    pred_min = pred_beziers.min().item()
                    pred_max = pred_beziers.max().item()
                    gt_mean = gt_beziers.mean().item()
                    gt_std = gt_beziers.std().item()

                    self._metrics['bezier_pred_mean'].append(pred_mean)
                    self._metrics['bezier_pred_std'].append(pred_std)
                    self._metrics['bezier_pred_max'].append(pred_max)
                    self._metrics['bezier_pred_min'].append(pred_min)
                    self._metrics['bezier_pred_range'].append(pred_max - pred_min)
                    self._metrics['bezier_gt_mean'].append(gt_mean)
                    self._metrics['bezier_gt_std'].append(gt_std)
                # ===== DEBUG END =====

                pred_beziers = pred_beziers.view(-1, 16)
                bezier_l1_loss = torch.nn.functional.l1_loss(pred_beziers, gt_beziers, reduction='mean')
                bezier_sample_l1_loss, curve_giou, curve_iou = self.bezier_sample_loss(
                        pred_beziers,
                        gt_beziers,
                        num_samples=20
                    )
                bezier_loss = bezier_l1_loss + bezier_sample_l1_loss
            else:
                bezier_l1_loss = decoded_list['pred_beziers'].sum() * 0.0 
                bezier_sample_l1_loss = decoded_list['pred_beziers'].sum() * 0.0
                bezier_loss = decoded_list['pred_beziers'].sum() * 0.0
                curve_giou = decoded_list['pred_beziers'].sum() * 0.0 + 1.0
                curve_iou = decoded_list['pred_beziers'].sum() * 0.0 + 1.0

            self._metrics['bezier_l1_loss'].append(self.accelerator.gather_for_metrics(bezier_l1_loss).mean().item())
            self._metrics['bezier_sample_l1_loss'].append(self.accelerator.gather_for_metrics(bezier_sample_l1_loss).mean().item())
            self._metrics['bezier_loss'].append(self.accelerator.gather_for_metrics(bezier_loss).mean().item())
            self._metrics['curve_giou'].append(self.accelerator.gather_for_metrics(curve_giou).mean().item())
            self._metrics['curve_iou'].append(self.accelerator.gather_for_metrics(curve_iou).mean().item())
        else:
            bezier_loss = 0.
        
        if self.args.use_point_loss:
            if sum(has_objects_mask) > 0:
                pred_points = decoded_list['pred_points']
                point_loss = torch.nn.functional.l1_loss(pred_points, gt_points, reduction='mean')
                # ===== DEBUG: 检查预测值的分布 =====
                if self.state.global_step < 150 and self.script_args.full_logging:
                    pred_mean = pred_points.mean().item()
                    pred_std = pred_points.std().item()
                    pred_min = pred_points.min().item()
                    pred_max = pred_points.max().item()
                    gt_mean = gt_points.mean().item()
                    gt_std = gt_points.std().item()

                    self._metrics['point_pred_mean'].append(pred_mean)
                    self._metrics['point_pred_std'].append(pred_std)
                    self._metrics['point_pred_max'].append(pred_max)
                    self._metrics['point_pred_min'].append(pred_min)
                    self._metrics['point_pred_range'].append(pred_max - pred_min)
                    self._metrics['point_gt_mean'].append(gt_mean)
                    self._metrics['point_gt_std'].append(gt_std)
                # ===== DEBUG END =====
            else:
                point_loss = decoded_list['pred_points'].sum() * 0.0
            
            self._metrics['point_loss'].append(self.accelerator.gather_for_metrics(point_loss).mean().item())
        else:
            point_loss = 0.
            
        
        if self.args.use_bbox_loss:
            if sum(has_objects_mask) > 0:
                # bbox loss
                pred_bboxes = decoded_list['pred_boxes']  # num_bbox, 4 [cx, cy, w, h]
                # gt_bboxes # num_bbox, 4 [x1, y1, x2, y2]
                num_bboxes = gt_bboxes.shape[0]
                giou, iou = self.generalized_box_iou(self.box_cxcywh_to_xyxy(pred_bboxes), gt_bboxes)
                giou = torch.diag(giou).to(pred_bboxes.dtype)
                bbox_loss = 1. - giou.sum() / (num_bboxes + 1e-4)
                bbox_l1_loss = torch.nn.functional.l1_loss(pred_bboxes, self.box_xyxy_to_cxcywh(gt_bboxes), reduction='none').sum() / (num_bboxes + 1e-4)
                bbox_loss += bbox_l1_loss
                iou_loss = torch.diag(iou).sum() / (num_bboxes + 1e-4)
                giou_loss = giou.sum() / (num_bboxes + 1e-4)
                # ===== DEBUG: 检查预测值的分布 =====
                if self.state.global_step < 150 and self.script_args.full_logging:
                    pred_mean = pred_bboxes.mean().item()
                    pred_std = pred_bboxes.std().item()
                    pred_min = pred_bboxes.min().item()
                    pred_max = pred_bboxes.max().item()
                    gt_mean = gt_bboxes.mean().item()
                    gt_std = gt_bboxes.std().item()

                    self._metrics['bbox_pred_mean'].append(pred_mean)
                    self._metrics['bbox_pred_std'].append(pred_std)
                    self._metrics['bbox_pred_max'].append(pred_max)
                    self._metrics['bbox_pred_min'].append(pred_min)
                    self._metrics['bbox_pred_range'].append(pred_max - pred_min)
                    self._metrics['bbox_gt_mean'].append(gt_mean)
                    self._metrics['bbox_gt_std'].append(gt_std)
                # ===== DEBUG END =====
            else:
                # dummy bbox_loss
                bbox_loss = decoded_list['pred_boxes'].sum() * 0.0
                bbox_l1_loss = decoded_list['pred_boxes'].sum() * 0.0
                iou_loss = decoded_list['pred_boxes'].sum() * 0.0 + 1.0
                giou_loss = decoded_list['pred_boxes'].sum() * 0.0 + 1.0
                
            
            self._metrics['bbox_loss'].append(self.accelerator.gather_for_metrics(bbox_loss).mean().item())
            self._metrics['bbox_l1_loss'].append(self.accelerator.gather_for_metrics(bbox_l1_loss).mean().item())
            self._metrics['iou'].append(self.accelerator.gather_for_metrics(iou_loss).mean().item())
            self._metrics['giou'].append(self.accelerator.gather_for_metrics(giou_loss).mean().item())
        else:
            bbox_loss = 0.

            
        if self.args.use_bbox_loss and self.args.use_score_loss:
            if sum(has_objects_mask) > 0:
                # score loss
                pred_scores = decoded_list['pred_scores'].sigmoid() * 2. - 1.  # [-1, 1]
                score_loss = torch.nn.functional.mse_loss(pred_scores, giou.unsqueeze(1).detach(), reduction='sum') / (num_bboxes + 1e-4)
            else:
                # dummy score_loss
                score_loss = decoded_list['pred_scores'].sum() * 0.0
                
            self._metrics['score_loss'].append(self.accelerator.gather_for_metrics(score_loss).mean().item())
        else:
            score_loss = 0.
            
        loss = sft_loss.mean() + bbox_loss + score_loss + point_loss + bezier_loss
        # loss = point_loss + bezier_loss

        if sft_loss.mean().item() > 50.0:
            print("Warning: large SFT loss detected:", sft_loss.mean().item())

        torch.cuda.empty_cache()
        return loss

    def log(self, logs: dict[str, float], start_time: Optional[float] = None) -> None:
        metrics = {key: sum(val) / len(val) for key, val in self._metrics.items()}  # average the metrics
        logs = {**logs, **metrics}
        if version.parse(transformers.__version__) >= version.parse("4.47.0.dev0"):
            super().log(logs, start_time)
        else:  # transformers<=4.46
            super().log(logs)
        self._metrics.clear()

    
    def _get_train_sampler(self, train_dataset) -> Sampler:
        effective_batch_size = (
            self.args.per_device_train_batch_size
            * self.accelerator.num_processes
            * self.args.gradient_accumulation_steps
        )
        
        return RepeatRandomSampler(
            data_source=train_dataset,
            mini_repeat_count=1,
            batch_size=effective_batch_size,
            repeat_count=1,
            seed=self.args.seed,
            num_processes=self.accelerator.num_processes,
            gradient_accumulation_steps=self.args.gradient_accumulation_steps
        )

    def _get_eval_sampler(self, eval_dataset) -> Sampler:
        """Returns a sampler for evaluation."""
        return RepeatRandomSampler(
            data_source=eval_dataset,
            mini_repeat_count=1,
            seed=self.args.seed,
            num_processes=self.accelerator.num_processes,
            gradient_accumulation_steps=self.args.gradient_accumulation_steps
        )
