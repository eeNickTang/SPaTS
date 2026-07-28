import os
import inspect
import warnings
import deepspeed
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn import CrossEntropyLoss


from dataclasses import dataclass
from transformers.cache_utils import Cache
from typing import Optional, Union, Callable, List, Tuple, Dict
from transformers.modeling_outputs import ModelOutput
from transformers.generation.streamers import BaseStreamer
from transformers.generation.logits_process import LogitsProcessorList
from transformers.generation.configuration_utils import GenerationConfig
from transformers.generation.stopping_criteria import StoppingCriteriaList
from transformers.generation.utils import is_deepspeed_zero3_enabled, is_fsdp_managed_module
from transformers.generation.utils import GenerateNonBeamOutput, GenerateDecoderOnlyOutput, GenerateEncoderDecoderOutput, GenerateOutput
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLForConditionalGeneration, Qwen3VLCausalLMOutputWithPast

from .ped import PatchEnhancedDecoder

try:
    from transformers.generation.utils import is_torchdynamo_compiling
except ImportError:
    # Define a fallback function if it doesn't exist in your transformers version
    def is_torchdynamo_compiling():
        return False



@dataclass
class CustomGenerateEncoderDecoderOutput(GenerateEncoderDecoderOutput):
    past_image_embeds: Optional[torch.FloatTensor] = None,
    past_logit_mask: Optional[torch.BoolTensor] = None,
    past_high_res_image_embeds: Optional[torch.FloatTensor] = None,
    past_visual_pe: Optional[torch.FloatTensor] = None,

@dataclass
class SPaTSGenerateDecoderOnlyOutput(GenerateDecoderOnlyOutput):
    past_image_embeds: Optional[torch.FloatTensor] = None
    past_logit_mask: Optional[torch.BoolTensor] = None
    past_high_res_image_embeds: Optional[torch.FloatTensor] = None
    past_visual_pe: Optional[torch.FloatTensor] = None

@dataclass
class SPaTSForwardMainOutput(Qwen3VLCausalLMOutputWithPast):
    past_image_embeds: Optional[torch.FloatTensor] = None
    past_logit_mask: Optional[torch.BoolTensor] = None
    past_high_res_image_embeds: Optional[torch.FloatTensor] = None
    past_visual_pe: Optional[torch.FloatTensor] = None
    
@dataclass
class SPaTSVisionDecodeOutput(ModelOutput):
    pred_points: Optional[torch.FloatTensor] = None # [N_obj, 1]
    pred_boxes: Optional[torch.FloatTensor] = None # [N_obj, 4]
    pred_beziers: Optional[torch.BoolTensor] = None # [N_obj, 8, 2]
    pred_scores: Optional[Optional[Tuple[torch.IntTensor]]] = None # [N_obj, 1]
    sample_idx: Optional[List[int]] = None
    
    
    def __getitem__(self, key):
        return getattr(self, key)
    
    def rm_dummy(self, has_objects_mask: list[bool], device: Optional[torch.device]=None):
        real_pred_mask = []
        for sample_index, has_object in enumerate(has_objects_mask):
            sample_count = self.sample_idx.count(sample_index)
            if has_object:
                real_pred_mask.extend([True] * sample_count)
            else:
                real_pred_mask.extend([False] * sample_count)
                
        real_pred_mask = torch.tensor(real_pred_mask, device=device, dtype=torch.bool)
            
        if self.pred_boxes is not None:
            self.pred_boxes = self.pred_boxes[real_pred_mask]
        if self.pred_points is not None:
            self.pred_points = self.pred_points[real_pred_mask]
        if self.pred_beziers is not None:
            self.pred_beziers = self.pred_beziers[real_pred_mask]
        if self.pred_scores is not None:
            self.pred_scores = self.pred_scores[real_pred_mask]
        if self.sample_idx is not None:
            self.sample_idx = [s for i, s in enumerate(self.sample_idx) if real_pred_mask[i]]

class ZeroInitLayerNorm(nn.LayerNorm):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
class DirectionalEmbeddingAlignment(nn.Module):
    def __init__(self, hidden_size, dim=-1, eps=1e-6, use_norm_before_scale=True, norm_type='l2norm'):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.use_norm_before_scale = use_norm_before_scale
        self.norm_type = norm_type
        # 线性层：输入是特征维度，输出是 scale
        self.scale = nn.Linear(hidden_size, 1, bias=False)

    def forward(self, x):
        scale = self.scale(x) 
        
        if self.use_norm_before_scale:
            if self.norm_type == 'l2norm':
                norm = x.norm(p=2, dim=self.dim, keepdim=True)
                x = x / (norm + self.eps)
            elif self.norm_type == 'rmsnorm':
                variance = x.pow(2).mean(-1, keepdim=True)
                x_rsqrt = torch.rsqrt(variance + self.eps) # rsqrt 是 1/sqrt
                x = x * x_rsqrt
        else:
            x = x
            
        # scale: (N, 1)，广播到 (N, D)
        return x * scale

class SPaTSForConditionalGeneration(Qwen3VLForConditionalGeneration):
    def __init__(self, config):
        super().__init__(config)
        
        # dynamic embedding
        self.use_visual_prototype_projection = self.config.use_visual_prototype_projection if hasattr(self.config, 'use_visual_prototype_projection') else True
        # ponytail: accept legacy scale_layer key from old checkpoints
        _dea_cfg = getattr(self.config, 'dea', None) or getattr(self.config, 'scale_layer', None) or {}
        self.use_norm_before_scale = _dea_cfg.get('use_norm_before_scale', True) if isinstance(_dea_cfg, dict) else True
        self.scale_norm_type = _dea_cfg.get('norm_type', 'l2norm') if isinstance(_dea_cfg, dict) else 'l2norm'
        self.use_minivp = self.config.use_minivp if hasattr(self.config, 'use_minivp') else True
        if self.use_visual_prototype_projection:
            self.lora_r = 64
            self.vis_norm = ZeroInitLayerNorm(self.config.text_config.hidden_size)
            self.vis_proj = nn.Sequential(
                nn.Linear(self.config.text_config.hidden_size, self.lora_r, bias=False),
                nn.Linear(self.lora_r, self.config.text_config.hidden_size, bias=False),
            )
        
        if '_attn_implementation' in config:
            self.config.ped['attn_implementation'] = config._attn_implementation
        self.config.ped['spatial_merge_size'] = config.vision_config.spatial_merge_size
        self.config.ped['llm_hidden_state'] = self.config.text_config.hidden_size
        self.config.ped['patch_size'] = config.vision_config.patch_size
        # 设置 decode_batch_size，优先使用配置中的值，否则使用默认值
        decode_batch_size = getattr(config, 'decode_batch_size', 10000)
        self.decode_batch_size = decode_batch_size


        # Get target dtype from config instead of self.dtype (which may be float32 from checkpoint)
        target_dtype = getattr(config, 'torch_dtype', None)
        if target_dtype is None:
            target_dtype = torch.bfloat16  # Default to bfloat16

        self.ped = PatchEnhancedDecoder(self.config.ped, target_dtype)
        # 将 decode_batch_size 传递给 decoder
        if hasattr(self.ped, 'set_decode_batch_size'):
            self.ped.set_decode_batch_size(self.decode_batch_size)

        self.dea = DirectionalEmbeddingAlignment(hidden_size=self.config.text_config.hidden_size, dim=-1, use_norm_before_scale=self.use_norm_before_scale, norm_type=self.scale_norm_type)

        # Convert entire model to target dtype
        self.config.architectures = ["SPaTSForConditionalGeneration"]
        self = self.to(target_dtype)

    def _init_weights(self, module):
        super()._init_weights(module)

        if isinstance(module, ZeroInitLayerNorm):
            nn.init.zeros_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
                
        if isinstance(module, DirectionalEmbeddingAlignment):
            nn.init.zeros_(module.scale.weight)
            if module.scale.bias is not None:
                nn.init.zeros_(module.scale.bias)

    def forward(self, *args, is_main=True, **kwargs):
        if is_main:
            out = self.forward_main(*args, **kwargs)
        else:
            out = self.vl_decode(*args, **kwargs)
            
        return out


    def forward_main(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        
        past_image_embeds: Optional[torch.FloatTensor] = None,
        past_logit_mask: Optional[torch.BoolTensor] = None,
        past_high_res_image_embeds: Optional[torch.FloatTensor] = None,
        past_visual_pe: Optional[torch.FloatTensor] = None,

        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        pixel_values: Optional[torch.Tensor] = None,
        pixel_values_videos: Optional[torch.FloatTensor] = None,
        image_grid_thw: Optional[torch.LongTensor] = None,
        video_grid_thw: Optional[torch.LongTensor] = None,
        rope_deltas: Optional[torch.LongTensor] = None,
        cache_position: Optional[torch.LongTensor] = None,
    ) -> Union[Tuple, Qwen3VLCausalLMOutputWithPast]:

        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        vocab_size = self.config.text_config.vocab_size

        # Quick reference for common tensor shapes used below:
        # - `input_ids`: (batch, seq_len)  -- token ids including special `image_token_id` positions
        # - `inputs_embeds`: (batch, seq_len, D) -- token embeddings after indexing or projection
        # - `pixel_values`: (N_images, C, H, W) -- raw images passed to visual encoder
        # - `image_embeds`: (N_img_tokens, D_v) -- flattened visual features from visual backbone
        # - `high_res_image_embeds`: (N_high_res_tokens, D_v_high) -- higher-resolution visual features (if produced)
        # - `visual_pe`: tuple(pos_cos, pos_sin) or similar positional embeddings aligned to image tokens
        # - `extended_embed_tokens`: (vocab_size + n_image_prototypes, D) -- LM token table extended by image prototypes
        # - `logits`: (batch, seq_len, V_total) where V_total = vocab_size + n_image_prototypes
        # - `position_ids`: often shaped (3, batch, seq_len) for RoPE-aware modules in this codebase
        # - `past_key_values`: nested tuple used by HF transformer caches; shapes vary per-layer but represent
        #    (batch, num_heads, seq_len_cached, head_dim) per key/value component

        # Build `inputs_embeds` when not directly supplied. Three main branches:
        # 1) `pixel_values` provided -> run visual encoder to get image features
        # 2) `past_image_embeds` provided (cached) -> reuse previous image features
        # 3) neither -> use token embeddings from `input_ids`
        image_mask = None
        video_mask = None
        
        deepstack_feature_lists = None
        visual_pos_masks = None
        if inputs_embeds is None:
            # Branch explanation and shapes:
            # - When `pixel_values` is supplied: we run the visual encoder which returns
            #   `image_embeds` (flattened, N_img_tokens x D_v), `high_res_image_embeds` (N_high_res x D_v_high)
            #   and `visual_pe` (positional embeddings aligned to image token ordering).
            #   `image_prototypes` are then produced (N_img_prototypes, D) and concatenated to the LM's
            #   embedding table to create `extended_embed_tokens` of shape (vocab_size + N_img_prototypes, D).
            #   `input_ids` must index into this extended table; after indexing, `inputs_embeds` has shape
            #   (batch, seq_len, D). Positions corresponding to `image_token_id` are identified by
            #   `(input_ids == self.config.image_token_id)` and replaced with entries from `image_embeds` via
            #   a masked scatter. This ensures the LM receives visual features in the token stream.
            
            
            
            if pixel_values is not None:
                # `pixel_values` expected shape: (N_images, C, H, W) or batched video tensor
                pixel_values = pixel_values.type(self.visual.dtype)
                # `self.visual` returns:
                # - image_embeds: flattened image feature vectors, shape (N_img_tokens, D)
                # - high_res_image_embeds: possibly higher-resolution features (M, D_v)
                # - visual_pe: positional embeddings for image tokens (tuple)
                image_embeds, deepstack_feature_lists, high_res_image_embeds, visual_pe = self.model.get_image_features(pixel_values, image_grid_thw=image_grid_thw)
                image_embeds = torch.cat(image_embeds, dim=0)
                # `image_embeds` shape: (total_image_tokens_across_batch, D_v)
                # `high_res_image_embeds` shape: (total_high_res_tokens, D_v_high) -- used for finer-grain tasks
                # `visual_pe`: tuple(tensor_cos, tensor_sin) each shaped (total_image_tokens_across_batch, D_pe)

                # Use raw image embeddings as prototypes (no extra projection)
                # dynamic embedding
                if self.use_visual_prototype_projection:
                    image_prototypes = self.vis_norm(image_embeds)
                    image_prototypes = image_prototypes + self.vis_proj(image_prototypes)
                else:
                    image_prototypes = image_embeds.clone()
                    
                # scaled prototype vectors
                image_prototypes = self.dea(image_prototypes)

                # `embed_tokens` shape: (vocab_size, D)
                embed_tokens = self.language_model.embed_tokens.weight
                # Concatenate image prototype vectors to token embeddings to form a unified embedding table
                # `extended_embed_tokens` shape: (vocab_size + n_image_prototypes, D)
                extended_embed_tokens = torch.cat([embed_tokens, image_prototypes], dim=0)

                # `logit_mask` controls which logits are valid per-sample.
                # Shape: (batch_size_images, vocab_size + n_image_prototypes)
                logit_mask = extended_embed_tokens.new_zeros((image_grid_thw.shape[0], extended_embed_tokens.shape[0]), dtype=torch.bool)
                logit_mask[:, :vocab_size] = True

                # `patch_nums` computes cumulative numbers of patch-groups per image in the batch.
                # image_grid_thw[:,1]*image_grid_thw[:,2] gives number of patches per image.
                patch_nums = torch.nn.functional.pad((image_grid_thw[:, 1] * image_grid_thw[:, 2] // (self.config.vision_config.spatial_merge_size ** 2)).cumsum(dim=0), (1, 0), value=0).to(torch.long)
                for idx, pn in enumerate(patch_nums[:-1]):
                    logit_mask[idx, vocab_size+pn:vocab_size+patch_nums[idx+1]] = True
                
                # `input_ids` contains indices into `extended_embed_tokens`.
                # After indexing: `inputs_embeds` shape: (batch, seq_len, D)
                assert input_ids.max() < extended_embed_tokens.shape[0]
                inputs_embeds = extended_embed_tokens[input_ids]

                # Count how many image token positions are present in input_ids (total count across batch)
                n_image_tokens = (input_ids == self.config.image_token_id).sum().item()
                # Number of image features extracted from visual backbone
                n_image_features = image_embeds.shape[0]
                if n_image_tokens != n_image_features:
                    raise ValueError(
                        f"Image features and image tokens do not match: tokens: {n_image_tokens}, features {n_image_features}"
                    )
                # `image_mask` selects positions in `inputs_embeds` that correspond to image tokens
                # - shape before expand: (batch, seq_len)
                # - after `.unsqueeze(-1).expand_as(inputs_embeds)`: (batch, seq_len, D)
                image_mask = (
                    (input_ids == self.config.image_token_id)
                    .unsqueeze(-1)
                    .expand_as(inputs_embeds)
                    .to(inputs_embeds.device)
                )
                # Broadcast and insert image_embeds into the selected positions of inputs_embeds
                # `image_embeds` must be reshaped/broadcastable to the selected masked positions; after
                # masked_scatter, `inputs_embeds` holds a mix of token embeddings and image features.
                image_embeds = image_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
                inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)
                
                # After `masked_scatter`, `inputs_embeds` still has shape (batch, seq_len, D)
                # but contains visual feature vectors at positions where `image_token_id` was present.

            elif past_image_embeds is not None:
                image_prototypes = past_image_embeds.detach()
                high_res_image_embeds, visual_pe = past_high_res_image_embeds.detach(), past_visual_pe
                logit_mask = past_logit_mask.detach()
                
                embed_tokens = self.language_model.embed_tokens.weight

                extended_embed_tokens = torch.cat([embed_tokens, image_prototypes], dim=0)
                inputs_embeds = extended_embed_tokens[input_ids]
            else:
                inputs_embeds = self.language_model.embed_tokens(input_ids)
                logit_mask = inputs_embeds.new_ones((input_ids.shape[0], vocab_size), dtype=torch.bool)
                

            if pixel_values_videos is not None:
                # Video branch: similar contract as images but using `video_token_id` positions.
                # `video_embeds` shape: (total_video_tokens, D_v)
                pixel_values_videos = pixel_values_videos.type(self.visual.get_dtype())
                video_embeds = self.visual(pixel_values_videos, grid_thw=video_grid_thw)
                n_video_tokens = (input_ids == self.config.video_token_id).sum().item()
                n_video_features = video_embeds.shape[0]
                if n_video_tokens != n_video_features:
                    raise ValueError(
                        f"Video features and video tokens do not match: tokens: {n_video_tokens}, features {n_video_features}"
                    )
                video_mask = (
                    (input_ids == self.config.video_token_id)
                    .unsqueeze(-1)
                    .expand_as(inputs_embeds)
                    .to(inputs_embeds.device)
                )
                video_embeds = video_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
                inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)

            # Move attention_mask to same device as embeddings if provided
            if attention_mask is not None:
                attention_mask = attention_mask.to(inputs_embeds.device)

        # Compute position ids and RoPE deltas when possible. This code path handles typical 2D seq attention masks.
        # `position_ids` used by decoder: expected shape often (3, batch, seq_len) later in code after `unsqueeze/expand`.
        if position_ids is None and (attention_mask is None or attention_mask.ndim == 2):
            # calculate RoPE index once per generation in the pre-fill stage only
            if (
                (cache_position is not None and cache_position[0] == 0)
                or self.model.rope_deltas is None
                or (past_key_values is None or past_key_values.get_seq_length() == 0)
            ):
                position_ids, rope_deltas = self.model.get_rope_index(
                    input_ids=input_ids, image_grid_thw=image_grid_thw, video_grid_thw=video_grid_thw, attention_mask=attention_mask
                )
                self.model.rope_deltas = rope_deltas
            # then use the prev pre-calculated rope-deltas to get the correct position ids
            else:
                batch_size, seq_length, _ = inputs_embeds.shape
                delta = cache_position[0] + self.model.rope_deltas if cache_position is not None else 0
                # Create base position ids for one sequence and expand to batch
                position_ids = torch.arange(seq_length, device=inputs_embeds.device)
                position_ids = position_ids.view(1, -1).expand(batch_size, -1)
                if cache_position is not None:  # otherwise `deltas` is an int `0`
                    delta = delta.repeat_interleave(batch_size // delta.shape[0], dim=0)
                    delta = delta.to(position_ids.device)
                # After adding delta, expand into shape (3, batch, seq_len) expected by some RoPE-aware modules
                position_ids = position_ids.add(delta)
                position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)

        deepstack_visual_embeds = None
        if image_mask is not None:
            image_mask = image_mask[..., 0]
            visual_pos_masks = image_mask
            deepstack_visual_embeds = deepstack_feature_lists


        # Forward pass through the base LLM model. Expect `outputs[0]` to be hidden states with shape
        # (batch, seq_len, D). Other entries in `outputs` include caches, attentions, etc.
        outputs = self.language_model(
            input_ids=None,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            cache_position=cache_position,
            deepstack_visual_embeds=deepstack_visual_embeds,
            visual_pos_masks=visual_pos_masks,
        )
        # `hidden_states` shape: (batch, seq_len, D)
        last_hidden_states = outputs.last_hidden_state
        # Compute token logits by matrix-multiplying hidden states with embedding/lm weights:
        # - If `image_prototypes` appended, expand weight matrix accordingly to include image prototypes
        
        
        if image_prototypes is not None:
            if self.config.tie_word_embeddings:
                # Equivalent to: logits[b,t,v] = hidden_states[b,t,:] @ extended_embed_tokens.T[:,v]
                logits = last_hidden_states @ extended_embed_tokens.T
            else:
                lm_weight = torch.cat([self.lm_head.weight, image_prototypes], dim=0)
                logits = last_hidden_states @ lm_weight.T
        else:
            # Standard LM head: (batch, seq_len, D) @ (D, V) -> (batch, seq_len, V)
            logits = self.lm_head(last_hidden_states)  # Hidden_State: (B, L, D), lm_head: (V, D)
        
        
        # Apply `logit_mask` to invalidate logits that correspond to out-of-range prototype indices.
        # `logit_mask` shape: (batch_images, vocab_plus_prototypes)
        # Expand to (batch, seq_len, vocab_plus_prototypes) to match `logits` shape before masking.
        logits.masked_fill_((~logit_mask[:, None, :]).expand(-1, logits.shape[1], -1), float("-inf"))

        loss = None
        # Compute cross-entropy loss if `labels` provided. Shapes:
        # - logits: (batch, seq_len, V)
        # - labels: (batch, seq_len)
        if labels is not None:
            # Upcast to float if we need to compute the loss to avoid potential precision issues
            logits = logits.float()
            # Shift so that tokens < n predict n
            # Shift for next-token prediction: predict token t given tokens < t
            # - `shift_logits` shape: (batch, seq_len-1, V)
            # - `shift_labels` shape: (batch, seq_len-1)
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            # Flatten the tokens
            loss_fct = CrossEntropyLoss()
            shift_logits = shift_logits.view(-1, self.config.vocab_size)
            shift_labels = shift_labels.view(-1)
            # Enable model parallelism
            shift_labels = shift_labels.to(shift_logits.device)
            loss = loss_fct(shift_logits, shift_labels)

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output
        
        if logits.isnan().any():
            print("data error: logits has nan values")

        # Package decoder outputs into the standard HF output dataclass. `ret` contains tensors like:
        # - logits: (batch, seq_len, V)
        # - past_key_values: cache structure used for faster decoding
        if past_image_embeds is not None:
            ret = SPaTSForwardMainOutput(
                loss=loss,
                logits=logits,
                past_key_values=outputs.past_key_values,
                hidden_states=outputs.hidden_states,
                attentions=outputs.attentions,
                rope_deltas=self.model.rope_deltas,
                past_high_res_image_embeds=high_res_image_embeds,
                past_image_embeds=past_image_embeds,
                past_logit_mask=past_logit_mask,
                past_visual_pe=past_visual_pe,
            )
        elif image_prototypes is not None:
            ret = SPaTSForwardMainOutput(
                loss=loss,
                logits=logits,
                past_key_values=outputs.past_key_values,
                hidden_states=outputs.hidden_states,
                attentions=outputs.attentions,
                rope_deltas=self.model.rope_deltas,
                past_high_res_image_embeds=high_res_image_embeds.clone(),
                past_image_embeds=image_prototypes.clone(),
                past_logit_mask=logit_mask.clone(),
                past_visual_pe=visual_pe,
            )
        else:
            ret = SPaTSForwardMainOutput(
                loss=loss,
                logits=logits,
                past_key_values=outputs.past_key_values,
                hidden_states=outputs.hidden_states,
                attentions=outputs.attentions,
                rope_deltas=self.model.rope_deltas,
            )
        return ret
    
    def vl_decode(
        self,
        object_text_feats,
        object_vp_feats,
        low_res_image_embeds,
        high_res_image_embeds,
        image_grid_thws,
        visual_pes,
    ):
        # `vl_decode` handles visual-language decoding for object-level proposals.
        # - `object_vp_feats`: list of lists, each inner list contains object visual-prototype features for a sample
        # Flatten per-sample lists into a single list for processing
        cu_object_vp_feat = sum(object_vp_feats, [])
        cu_object_text_feat = sum(object_text_feats, [])
        true_value = True
        if len(cu_object_vp_feat) > 0 and len(cu_object_text_feat) > 0:
            patch_offset = 0
            cu_sample_idx = []
            cu_low_res_feats = []
            cu_high_res_feats = []
            cu_visual_pe = ([], [])
            cu_patch = []
            obj_image_grid_thws = []

            # Iterate samples and gather per-object visual features:
            # - `this_sample_patch_num` is total patches for this sample
            for sample_idx, (object_vp_feat, image_grid_thw) in enumerate(zip(object_vp_feats, image_grid_thws)):
                this_sample_patch_num = image_grid_thw.cumprod(dim=-1)[-1].item()

                # Slicing low/high res features for this sample from concatenated `*_image_embeds`
                # - low_res_image_feats shape: (patches_for_sample/4, D)
                # - high_res_image_feats shape: (patches_for_sample, D_v)
                low_res_image_feats = low_res_image_embeds[patch_offset // 4  : (patch_offset + this_sample_patch_num) // 4]
                high_res_image_feats = high_res_image_embeds[patch_offset : patch_offset + this_sample_patch_num]
                visual_pe = (visual_pes[0][patch_offset : patch_offset + this_sample_patch_num], visual_pes[1][patch_offset : patch_offset + this_sample_patch_num])

                # For each object in this sample, replicate per-sample features so they align per-object
                cu_sample_idx.extend([sample_idx] * len(object_vp_feat))
                cu_low_res_feats.append(low_res_image_feats.unsqueeze(0).repeat_interleave(len(object_vp_feat), dim=0).flatten(0, 1))
                cu_high_res_feats.append(high_res_image_feats.unsqueeze(0).repeat_interleave(len(object_vp_feat), dim=0).flatten(0, 1))
                cu_visual_pe[0].append(visual_pe[0].unsqueeze(0).repeat_interleave(len(object_vp_feat), dim=0).flatten(0, 1))
                cu_visual_pe[1].append(visual_pe[1].unsqueeze(0).repeat_interleave(len(object_vp_feat), dim=0).flatten(0, 1))
                cu_patch.extend([this_sample_patch_num] * len(object_vp_feat))
                patch_offset += this_sample_patch_num
                obj_image_grid_thws.extend([image_grid_thw] * len(object_vp_feat))
            
            # Concatenate per-object tensors into batch-like arrays for decoder input
            # - cu_patch: cumulative patch counts per object (padded)
            # - cu_low_res_feats: (N_objects, D)
            # - cu_high_res_feats: (N_objects, D_v)
            # - cu_visual_pe: tuple of (N_objects, D_pe)
            cu_patch = torch.nn.functional.pad(torch.Tensor(cu_patch).to(self.device).cumsum(dim=0), (1, 0), 'constant', 0).to(torch.int32)
            cu_low_res_feats = torch.cat(cu_low_res_feats, dim=0)
            cu_high_res_feats = torch.cat(cu_high_res_feats, dim=0)
            cu_visual_pe = (torch.cat(cu_visual_pe[0], dim=0), torch.cat(cu_visual_pe[1], dim=0))
            obj_image_grid_thws = torch.stack(obj_image_grid_thws, dim=0)
        else:
            true_value = False
            cu_object_vp_feat = [torch.zeros((1, self.config.text_config.hidden_size)).to(self.device).to(self.dtype)]
            cu_object_text_feat = [torch.zeros((1, self.config.text_config.hidden_size)).to(self.device).to(self.dtype)]
            cu_low_res_feats = torch.zeros((1, self.config.text_config.hidden_size)).to(self.device).to(self.dtype)
            cu_high_res_feats = torch.zeros((1 * (self.config.vision_config.spatial_merge_size ** 2), self.config.vision_config.hidden_size)).to(self.device).to(self.dtype)
            cu_visual_pe = (
                torch.zeros((1 * (self.config.vision_config.spatial_merge_size ** 2), self.config.vision_config.hidden_size // self.config.vision_config.num_heads)).to(self.device).to(self.dtype), 
                torch.zeros((1 * (self.config.vision_config.spatial_merge_size ** 2), self.config.vision_config.hidden_size // self.config.vision_config.num_heads)).to(self.device).to(self.dtype)
            )
            cu_patch = torch.Tensor([0, self.config.vision_config.spatial_merge_size ** 2]).to(self.device).to(torch.int32)
            obj_image_grid_thws = torch.Tensor([[1, 2, 2]]).to(self.device).to(torch.int64)

        # Pass assembled per-object visual features into the visual-language decoder.
        # Expected outputs:
        # - bbox_output: (N_objects, 4)
        # - point_output: (N_objects, 1)
        # - bezier_output: (N_objects, 8, 2)
        # - score_output: (N_objects, 1)
        cu_object_vp_feat = torch.stack(cu_object_vp_feat, dim=0)
        cu_object_text_feat = torch.stack(cu_object_text_feat, dim=0)
        
        # fuse visual prototype features and text features for each object into a single representation for decoding
        # - cu_object_vp_feat shape: (N_objects, N_vrts, D)
        # - cu_object_text_feat shape: (N_objects, N_vrts, D)
        if self.use_minivp:
            cu_object_feat = torch.cat([cu_object_vp_feat, cu_object_text_feat], dim=1)
        else:
            cu_object_feat = cu_object_text_feat

        # 分批处理以避免 Flash Attention 限制
        if self.decode_batch_size > 0 and cu_object_feat.shape[0] > self.decode_batch_size:
            # 分批处理
            point_output, bbox_output, bezier_output, score_output = self.ped.forward_batched(
                cu_object_feat, cu_low_res_feats, cu_high_res_feats, cu_visual_pe, cu_patch, obj_image_grid_thws, self.device
            )
        else:
            # 单批次处理
            point_output, bbox_output, bezier_output, score_output = self.ped(cu_object_feat, cu_low_res_feats, cu_high_res_feats, cu_visual_pe, cu_patch, obj_image_grid_thws, self.device)

        if true_value:
            ret =  SPaTSVisionDecodeOutput(
                pred_points=point_output,
                pred_boxes=bbox_output,
                pred_beziers=bezier_output,
                pred_scores=score_output,
                sample_idx=cu_sample_idx,
            )
        # If no objects were detected, return empty tensors
        else:
            ret =  SPaTSVisionDecodeOutput(
                pred_boxes=torch.zeros((0, 4)).to(self.device).to(self.dtype),
                pred_points=torch.zeros((0, 1)).to(self.device).to(self.dtype),
                pred_beziers=torch.zeros((0, 8, 2)).to(self.device).to(self.dtype),
                pred_scores=torch.zeros((0, 1)).to(self.device).to(self.dtype),
                sample_idx=[],
            )
        
        return ret

    @torch.no_grad()
    def generate(
        self,
        inputs: Optional[torch.Tensor] = None,
        generation_config: Optional[GenerationConfig] = None,
        logits_processor: Optional[LogitsProcessorList] = None,
        stopping_criteria: Optional[StoppingCriteriaList] = None,
        prefix_allowed_tokens_fn: Optional[Callable[[int, torch.Tensor], List[int]]] = None,
        synced_gpus: Optional[bool] = None,
        assistant_model: Optional["PreTrainedModel"] = None,
        streamer: Optional["BaseStreamer"] = None,
        negative_prompt_ids: Optional[torch.Tensor] = None,
        negative_prompt_attention_mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> Union[GenerateOutput, torch.LongTensor]:
        "https://github.com/huggingface/transformers/blob/main/src/transformers/generation/utils.py"

        # 1. Handle `generation_config` and kwargs that might update it, and validate the `.generate()` call
        # self._validate_model_class()
        tokenizer = kwargs.pop("tokenizer", None)  # Pull this out first, we only use it for stopping criteria
        assistant_tokenizer = kwargs.pop("assistant_tokenizer", None)  # only used for assisted generation

        generation_config, model_kwargs = self._prepare_generation_config(generation_config, **kwargs)
        self._validate_model_kwargs(model_kwargs.copy())

        # 2. Set generation parameters if not already defined
        if synced_gpus is None:
            synced_gpus = (is_deepspeed_zero3_enabled() or is_fsdp_managed_module(self)) and dist.get_world_size() > 1

        logits_processor = logits_processor if logits_processor is not None else LogitsProcessorList()
        stopping_criteria = stopping_criteria if stopping_criteria is not None else StoppingCriteriaList()

        accepts_attention_mask = "attention_mask" in set(inspect.signature(self.forward).parameters.keys())
        requires_attention_mask = "encoder_outputs" not in model_kwargs
        kwargs_has_attention_mask = model_kwargs.get("attention_mask", None) is not None

        # 3. Define model inputs
        # `_prepare_model_inputs` returns a canonical `inputs_tensor` for generation.
        # - `inputs_tensor` shape for token inputs: (batch, seq_len)
        inputs_tensor, model_input_name, model_kwargs = self._prepare_model_inputs(
            inputs, generation_config.bos_token_id, model_kwargs
        )
        batch_size = inputs_tensor.shape[0]

        device = inputs_tensor.device
        self._prepare_special_tokens(generation_config, kwargs_has_attention_mask, device=device)

        # decoder-only models must use left-padding for batched generation.
        if not self.config.is_encoder_decoder and not is_torchdynamo_compiling():
            # If `input_ids` was given, check if the last id in any sequence is `pad_token_id`
            # Note: If using, `inputs_embeds` this check does not work, because we want to be more hands-off.
            if (
                generation_config._pad_token_tensor is not None
                and batch_size > 1
                and len(inputs_tensor.shape) == 2
                and torch.sum(inputs_tensor[:, -1] == generation_config._pad_token_tensor) > 0
            ):
                logger.warning(
                    "A decoder-only architecture is being used, but right-padding was detected! For correct "
                    "generation results, please set `padding_side='left'` when initializing the tokenizer."
                )

        # 4. Define other model kwargs
        # decoder-only models with inputs_embeds forwarding must use caching (otherwise we can't detect whether we are
        # generating the first new token or not, and we only want to use the embeddings for the first new token)
        if not self.config.is_encoder_decoder and model_input_name == "inputs_embeds":
            generation_config.use_cache = True

        if not kwargs_has_attention_mask and requires_attention_mask and accepts_attention_mask:
            model_kwargs["attention_mask"] = self._prepare_attention_mask_for_generation(
                inputs_tensor, generation_config, model_kwargs
            )
        elif kwargs_has_attention_mask:
            if model_input_name == "input_ids" and len(model_kwargs["attention_mask"].shape) > 2:
                raise ValueError("`attention_mask` passed to `generate` must be 2D.")

        if self.config.is_encoder_decoder and "encoder_outputs" not in model_kwargs:
            # if model is encoder decoder encoder_outputs are created and added to `model_kwargs`
            model_kwargs = self._prepare_encoder_decoder_kwargs_for_generation(
                inputs_tensor, model_kwargs, model_input_name, generation_config
            )

        # 5. Prepare `input_ids` which will be used for auto-regressive generation
        if self.config.is_encoder_decoder:
            input_ids, model_kwargs = self._prepare_decoder_input_ids_for_generation(
                batch_size=batch_size,
                model_input_name=model_input_name,
                model_kwargs=model_kwargs,
                decoder_start_token_id=generation_config._decoder_start_token_tensor,
                device=inputs_tensor.device,
            )
        else:
            input_ids = inputs_tensor if model_input_name == "input_ids" else model_kwargs.pop("input_ids")

        if generation_config.token_healing:
            input_ids = self.heal_tokens(input_ids, tokenizer)

        # If a streamer is used, push initial ids to it (useful for streaming generation)
        if streamer is not None:
            streamer.put(input_ids.cpu())

        # 6. Prepare `max_length` depending on other stopping criteria.
        input_ids_length = input_ids.shape[-1]
        has_default_max_length = kwargs.get("max_length") is None and generation_config.max_length is not None
        has_default_min_length = kwargs.get("min_length") is None and generation_config.min_length is not None
        generation_config = self._prepare_generated_length(
            generation_config=generation_config,
            has_default_max_length=has_default_max_length,
            has_default_min_length=has_default_min_length,
            model_input_name=model_input_name,
            inputs_tensor=inputs_tensor,
            input_ids_length=input_ids_length,
        )

        # If the model supports `logits_to_keep` in forward(), set it to 1 to avoid computing the whole
        # logit matrix. This can save a lot of memory during the first forward pass. Note that assisted decoding
        # dynamically overrides this value as it can need more than the last token logits
        if self._supports_logits_to_keep() and "logits_to_keep" not in model_kwargs:
            model_kwargs["logits_to_keep"] = 1

        self._validate_generated_length(generation_config, input_ids_length, has_default_max_length)

        # 7. Prepare the cache (past_key_values). This sets up tensors used for fast incremental decoding.
        # - `model_kwargs` may be updated in place with a cache as defined by the parameters in `generation_config`.
        # - different models have a different cache name expected by the model (default = "past_key_values")
        # - `max_length`, prepared above, is used to determine the maximum cache length
        max_cache_length = generation_config.max_length - 1
        if (
            inputs_tensor.shape[1] != input_ids_length
            and model_input_name == "inputs_embeds"
            and not self.config.is_encoder_decoder
        ):
            max_cache_length += inputs_tensor.shape[1]
        self._prepare_cache_for_generation(
            generation_config, model_kwargs, batch_size, max_cache_length, device
        )

        # 8. determine generation mode
        generation_mode = generation_config.get_generation_mode(assistant_model)

        if streamer is not None and (generation_config.num_beams > 1):
            raise ValueError(
                "`streamer` cannot be used with beam search (yet!). Make sure that `num_beams` is set to 1."
            )

        if not is_torchdynamo_compiling() and self.device.type != input_ids.device.type:
            warnings.warn(
                "You are calling .generate() with the `input_ids` being on a device type different"
                f" than your model's device. `input_ids` is on {input_ids.device.type}, whereas the model"
                f" is on {self.device.type}. You may experience unexpected behaviors or slower generation."
                " Please make sure that you have put `input_ids` to the"
                f" correct device by calling for example input_ids = input_ids.to('{self.device.type}') before"
                " running `.generate()`.",
                UserWarning,
            )

        # 9. prepare logits processors and stopping criteria
        prepared_logits_processor = self._get_logits_processor(
            generation_config=generation_config,
            input_ids_seq_length=input_ids_length,
            encoder_input_ids=inputs_tensor,
            prefix_allowed_tokens_fn=prefix_allowed_tokens_fn,
            logits_processor=logits_processor,
            device=inputs_tensor.device,
            model_kwargs=model_kwargs,
            negative_prompt_ids=negative_prompt_ids,
            negative_prompt_attention_mask=negative_prompt_attention_mask,
        )
        prepared_stopping_criteria = self._get_stopping_criteria(
            generation_config=generation_config, stopping_criteria=stopping_criteria, tokenizer=tokenizer
        )

        # Set model_kwargs `use_cache` so we can use it later in forward runs
        model_kwargs["use_cache"] = generation_config.use_cache

        # 10. go into different generation modes
        # 11. expand input_ids with `num_return_sequences` additional sequences per batch
        input_ids, model_kwargs = self._expand_inputs_for_generation(
            input_ids=input_ids,
            expand_size=generation_config.num_return_sequences,
            is_encoder_decoder=self.config.is_encoder_decoder,
            **model_kwargs,
        )

        # 12. run sample (it degenerates to greedy search when `generation_config.do_sample=False`)
        # `_sample_vision_token` performs the step-by-step autoregressive sampling/decoding.
        result = self._sample_vision_token(
            input_ids,
            logits_processor=prepared_logits_processor,
            stopping_criteria=prepared_stopping_criteria,
            generation_config=generation_config,
            synced_gpus=synced_gpus,
            streamer=streamer,
            **model_kwargs,
        )

        # Convert to legacy cache format if requested
        if (
            generation_config.return_legacy_cache is True
            and not is_torchdynamo_compiling()
            and hasattr(result, "past_key_values")
            and getattr(result.past_key_values, "to_legacy_cache") is not None
        ):
            result.past_key_values = result.past_key_values.to_legacy_cache()
        return result

    def _sample_vision_token(
        self,
        input_ids: torch.LongTensor,
        logits_processor: LogitsProcessorList,
        stopping_criteria: StoppingCriteriaList,
        generation_config: GenerationConfig,
        synced_gpus: bool,
        streamer: Optional["BaseStreamer"],
        **model_kwargs,
    ) -> Union[GenerateNonBeamOutput, torch.LongTensor]:
        "https://github.com/huggingface/transformers/blob/main/src/transformers/generation/utils.py"
        # init values
        pad_token_id = generation_config._pad_token_tensor
        output_attentions = generation_config.output_attentions
        output_hidden_states = generation_config.output_hidden_states
        output_scores = generation_config.output_scores
        output_logits = generation_config.output_logits
        return_dict_in_generate = generation_config.return_dict_in_generate
        max_length = generation_config.max_length
        has_eos_stopping_criteria = any(hasattr(criteria, "eos_token_id") for criteria in stopping_criteria)
        do_sample = generation_config.do_sample

        # Notes on `model_kwargs` and cached fields (common keys you may see here):
        # - "encoder_outputs": dict with keys 'last_hidden_state' (B, L_enc, D) and optionally 'attentions'/'hidden_states'
        # - "past_key_values": cache structure holding attention keys/values for each layer used for fast autoregression
        #      Typical shape/structure: tuple(layer_count, 2, batch, num_heads, seq_len_cached, head_dim)
        # - "past_image_embeds": FloatTensor with image prototype vectors concatenated to tokenizer embeddings (N_img_prototypes, D)
        # - "past_logit_mask": BoolTensor mask (batch, V_plus_prototypes) indicating valid logits per-sample
        # - "past_high_res_image_embeds": high-res features (N_img_tokens, D_v) used for reconstruction/verification
        # - "past_visual_pe": tuple of positional embeddings for visual tokens; structure mirrors visual encoder outputs
        # These cached tensors are carried forward between iterations to avoid re-running expensive visual encoders.
        # init attention / hidden states / scores tuples
        scores = () if (return_dict_in_generate and output_scores) else None
        raw_logits = () if (return_dict_in_generate and output_logits) else None
        decoder_attentions = () if (return_dict_in_generate and output_attentions) else None
        cross_attentions = () if (return_dict_in_generate and output_attentions) else None
        decoder_hidden_states = () if (return_dict_in_generate and output_hidden_states) else None

        # if model is an encoder-decoder, retrieve encoder attention weights and hidden states
        if return_dict_in_generate and self.config.is_encoder_decoder:
            encoder_attentions = model_kwargs["encoder_outputs"].get("attentions") if output_attentions else None
            encoder_hidden_states = (
                model_kwargs["encoder_outputs"].get("hidden_states") if output_hidden_states else None
            )

        # keep track of which sequences are already finished
        batch_size, cur_len = input_ids.shape
        this_peer_finished = False
        unfinished_sequences = torch.ones(batch_size, dtype=torch.long, device=input_ids.device)
        model_kwargs = self._get_initial_cache_position(cur_len, self.device, model_kwargs)

        # `model_forward` will hold the callable to use for forward passes; may be replaced by a compiled/optimized version
        model_forward = self.__call__
        if isinstance(model_kwargs.get("past_key_values"), Cache):
            is_compileable = model_kwargs["past_key_values"].is_compileable and self._supports_static_cache
            is_compileable = is_compileable and not self.generation_config.disable_compile
            if is_compileable and (
                self.device.type == "cuda" or generation_config.compile_config._compile_all_devices
            ):
                os.environ["TOKENIZERS_PARALLELISM"] = "0"
                model_forward = self.get_compiled_call(generation_config.compile_config)

        # `is_prefill` indicates whether this is the first full forward (prefill) where inputs_embeds may be used
        is_prefill = True
        while self._has_unfinished_sequences(
            # , cur_len=cur_len, max_length=max_length
            this_peer_finished, synced_gpus, device=input_ids.device
        ): 
            # prepare model inputs (may include past_key_values, past_image_embeds, etc.)
            model_inputs = self.prepare_inputs_for_generation(input_ids, **model_kwargs)
            model_inputs.update({'past_image_embeds': model_kwargs['past_image_embeds']} if 'past_image_embeds' in model_kwargs else {})
            model_inputs.update({'past_logit_mask': model_kwargs['past_logit_mask']} if 'past_logit_mask' in model_kwargs else {})
            model_inputs.update({'past_high_res_image_embeds': model_kwargs['past_high_res_image_embeds']} if 'past_high_res_image_embeds' in model_kwargs else {})
            model_inputs.update({'past_visual_pe': model_kwargs['past_visual_pe']} if 'past_visual_pe' in model_kwargs else {})
            # At this point `model_inputs` will commonly contain:
            # - "input_ids" (batch, cur_seq_len) or "inputs_embeds" (batch, cur_seq_len, D)
            # - "past_key_values": cache used by the transformer (may be a Cache wrapper)
            # - "past_image_embeds" / "past_high_res_image_embeds" / "past_visual_pe": visual tensors when images are used
            # - optional control flags like "output_attentions"/"output_hidden_states"
            # The model should accept these and return a dataclass with fields such as `logits`, `past_key_values`, and
            # optionally `past_image_embeds` etc. Shapes to expect from a forward call:
            # - outputs.logits: (batch, cur_seq_len, V_total) where V_total = vocab_size + n_image_prototypes
            # - outputs.past_key_values: cached tuples enabling incremental decoding
            # - outputs.past_image_embeds: (n_image_prototypes, D) when provided by the model
            
            # prepare variable output controls (note: some models won't accept all output controls)
            model_inputs.update({"output_attentions": output_attentions} if output_attentions else {})
            model_inputs.update({"output_hidden_states": output_hidden_states} if output_hidden_states else {})

            if is_prefill:
                # First iteration: call model normally to populate caches
                outputs = self(**model_inputs, return_dict=True)
                is_prefill = False
            else:
                # Subsequent iterations use `model_forward` which may be a compiled/optimized callable
                outputs = model_forward(**model_inputs, return_dict=True)

            # synced_gpus: don't waste resources running the code we don't need; kwargs must be updated before skipping
            model_kwargs = self._update_model_kwargs_for_generation(
                outputs,
                model_kwargs,
                is_encoder_decoder=self.config.is_encoder_decoder,
            )

            if hasattr(outputs, 'past_image_embeds'):
                model_kwargs['past_image_embeds'] = outputs.past_image_embeds
            if hasattr(outputs, 'past_logit_mask'):
                model_kwargs['past_logit_mask'] = outputs.past_logit_mask
            if hasattr(outputs, 'past_high_res_image_embeds'):
                model_kwargs['past_high_res_image_embeds'] = outputs.past_high_res_image_embeds
            if hasattr(outputs, 'past_visual_pe'):
                model_kwargs['past_visual_pe'] = outputs.past_visual_pe

            if synced_gpus and this_peer_finished:
                continue

            # Clone is needed to avoid keeping a hanging ref to outputs.logits which may be very large for first iteration
            # (the clone itself is always small)
            # `outputs.logits` shape: (batch, seq_len, V); we only need last token logits: (batch, V)
            next_token_logits = outputs.logits[:, -1, :].clone().float()
            next_token_logits = next_token_logits.to(input_ids.device)

            # pre-process distribution (e.g., apply logits processors such as temperature, top-k, etc.)
            next_token_scores = logits_processor(input_ids, next_token_logits)

            # Store scores, attentions and hidden_states when required
            if return_dict_in_generate:
                if output_scores:
                    scores += (next_token_scores,)
                if output_logits:
                    raw_logits += (next_token_logits,)
                if output_attentions:
                    decoder_attentions += (
                        (outputs.decoder_attentions,) if self.config.is_encoder_decoder else (outputs.attentions,)
                    )
                    if self.config.is_encoder_decoder:
                        cross_attentions += (outputs.cross_attentions,)

                if output_hidden_states:
                    decoder_hidden_states += (
                        (outputs.decoder_hidden_states,)
                        if self.config.is_encoder_decoder
                        else (outputs.hidden_states,)
                    )

            # token selection
            if do_sample:
                probs = nn.functional.softmax(next_token_scores, dim=-1)
                next_tokens = torch.multinomial(probs, num_samples=1).squeeze(1)
            else:
                next_tokens = torch.argmax(next_token_scores, dim=-1)

            # finished sentences should have their next token be a padding token
            if has_eos_stopping_criteria:
                next_tokens = next_tokens * unfinished_sequences + pad_token_id * (1 - unfinished_sequences)

            # update generated ids, model inputs, and length for next step
            input_ids = torch.cat([input_ids, next_tokens[:, None]], dim=-1)
            if streamer is not None:
                streamer.put(next_tokens.cpu())

            unfinished_sequences = unfinished_sequences & ~stopping_criteria(input_ids, scores)
            this_peer_finished = unfinished_sequences.max() == 0
            cur_len += 1

            # This is needed to properly delete outputs.logits which may be very large for first iteration
            # Otherwise a reference to outputs is kept which keeps the logits alive in the next iteration
            del outputs

        if streamer is not None:
            streamer.end()
        
        if return_dict_in_generate:
            if self.config.is_encoder_decoder:
                # Return dataclass for encoder-decoder generation. Fields and typical shapes:
                # - sequences: (batch, generated_seq_len)
                # - scores: tuple of tensors each (batch, V) for each generated step (if `output_scores`)
                # - logits: tuple of raw logits per generated step (if `output_logits`)
                # - encoder_attentions / encoder_hidden_states: as produced by encoder (if requested)
                # - decoder_attentions / decoder_hidden_states: tuples of per-step attention/state outputs (if requested)
                # - past_key_values: cached keys/values representing history for fast decoding
                # - past_image_embeds / past_logit_mask / past_high_res_image_embeds / past_visual_pe: visual caches when applicable
                return CustomGenerateEncoderDecoderOutput(
                    sequences=input_ids,
                    scores=scores,
                    logits=raw_logits,
                    encoder_attentions=encoder_attentions,
                    encoder_hidden_states=encoder_hidden_states,
                    decoder_attentions=decoder_attentions,
                    cross_attentions=cross_attentions,
                    decoder_hidden_states=decoder_hidden_states,
                    past_key_values=model_kwargs.get("past_key_values"),
                    
                    past_image_embeds=model_kwargs.get("past_image_embeds"),
                    past_logit_mask=model_kwargs.get("past_logit_mask"),
                    past_high_res_image_embeds=model_kwargs.get("past_high_res_image_embeds"),
                    past_visual_pe=model_kwargs.get("past_visual_pe"),
                )
            else:
                # Return dataclass for decoder-only models. Fields mirror the encoder-decoder output except encoder side fields
                # and may include visual cache fields when generation involved images.
                return SPaTSGenerateDecoderOnlyOutput(
                    sequences=input_ids,
                    scores=scores,
                    logits=raw_logits,
                    attentions=decoder_attentions,
                    hidden_states=decoder_hidden_states,
                    past_key_values=model_kwargs.get("past_key_values"),

                    past_image_embeds=model_kwargs.get("past_image_embeds"),
                    past_logit_mask=model_kwargs.get("past_logit_mask"),
                    past_high_res_image_embeds=model_kwargs.get("past_high_res_image_embeds"),
                    past_visual_pe=model_kwargs.get("past_visual_pe"),
                )
        else:
            return input_ids
