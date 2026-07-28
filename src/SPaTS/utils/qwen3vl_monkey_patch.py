import torch
from typing import Tuple, Optional, List, Union, Any
from torch.nn import CrossEntropyLoss
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------------------------------------------------
# IMPORT SECTION
# 请根据你实际的文件存放位置调整 import
# 如果是本地文件 modular_qwen3_vl.py，可能需要类似 from .modular_qwen3_vl import ...
# ----------------------------------------------------------------------
from transformers import Cache

from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLVisionAttention,
    Qwen3VLModel,
    Qwen3VLModelOutputWithPast,
    Qwen3VLTextModel,
    Qwen3VLVisionModel,
    Qwen3VLTextDecoderLayer,
    apply_rotary_pos_emb_vision,
    is_torchdynamo_compiling,
    Unpack
)
# 获取必要的 Utils
from transformers.modeling_flash_attention_utils import FlashAttentionKwargs


from deepspeed.utils import logger

# ==============================================================================
# 1. Flash Attention Bug Fix
# 确保在进入 Flash Attn 算子前，Rotary Embedding 是 Float32 类型
# ==============================================================================
def qwen3_vision_attn_forward_patched(
    self,
    hidden_states: torch.Tensor,
    cu_seqlens: torch.Tensor,
    rotary_pos_emb: Optional[torch.Tensor] = None,
    position_embeddings: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    **kwargs,
) -> torch.Tensor:
    seq_length = hidden_states.shape[0]
    # Qwen3: qkv projection
    query_states, key_states, value_states = (
        self.qkv(hidden_states).reshape(seq_length, 3, self.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
    )
    
    # --- PATCH START: 强制类型转换 ---
    if position_embeddings is not None:
        cos, sin = position_embeddings
        cos = cos.to(torch.float32)
        sin = sin.to(torch.float32)
        position_embeddings = (cos, sin)
    # --- PATCH END ---

    # Qwen3: Apply Rotary
    # 注意：源码中的 apply_rotary_pos_emb_vision 内部也有 float() 转换，这里是双重保险
    query_states, key_states = apply_rotary_pos_emb_vision(query_states, key_states, cos, sin)

    query_states = query_states.transpose(0, 1).unsqueeze(0)
    key_states = key_states.transpose(0, 1).unsqueeze(0)
    value_states = value_states.transpose(0, 1).unsqueeze(0)

    # ... (后续逻辑保持源码原样，主要是调用 flash_attn_varlen_func 或 eager)
    # 为了简化 patch，我们调用原始类中定义的 attention_interface
    # 如果源码依赖 self.config._attn_implementation，我们需要重新获取 interface
    
    # 简单的做法：直接复制源码的后半部分
    from transformers.models.qwen3_vl.modular_qwen3_vl import ALL_ATTENTION_FUNCTIONS, eager_attention_forward
    attention_interface = eager_attention_forward
    if self.config._attn_implementation != "eager":
        attention_interface = ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]

    if self.config._attn_implementation == "flash_attention_2":
        max_seqlen = (cu_seqlens[1:] - cu_seqlens[:-1]).max()
        attn_output, _ = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask=None,
            scaling=self.scaling,
            dropout=0.0 if not self.training else self.attention_dropout,
            cu_seq_lens_q=cu_seqlens,
            cu_seq_lens_k=cu_seqlens,
            max_length_q=max_seqlen,
            max_length_k=max_seqlen,
            is_causal=False,
            **kwargs,
        )
    else:
        # SDPA or Eager
        lengths = cu_seqlens[1:] - cu_seqlens[:-1]
        splits = [
            torch.split(tensor, lengths.tolist(), dim=2) for tensor in (query_states, key_states, value_states)
        ]
        attn_outputs = [
            attention_interface(
                self, q, k, v, attention_mask=None, scaling=self.scaling,
                dropout=0.0 if not self.training else self.attention_dropout, is_causal=False, **kwargs
            )[0]
            for q, k, v in zip(*splits)
        ]
        attn_output = torch.cat(attn_outputs, dim=1)

    attn_output = attn_output.reshape(seq_length, -1).contiguous()
    attn_output = self.proj(attn_output)
    return attn_output

def qwen3_text_decoder_layer_forward_patched(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        use_cache: Optional[bool] = False,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs,
    ) -> torch.Tensor:
    
    residual = hidden_states
    hidden_states = self.input_layernorm(hidden_states)
    # Self Attention
    hidden_states, attention = self.self_attn(
        hidden_states=hidden_states,
        attention_mask=attention_mask,
        position_ids=position_ids,
        past_key_values=past_key_values,
        use_cache=use_cache,
        cache_position=cache_position,
        position_embeddings=position_embeddings,
        **kwargs,
    )
    hidden_states = residual + hidden_states

    # Fully Connected
    residual = hidden_states
    hidden_states = self.post_attention_layernorm(hidden_states)
    hidden_states = self.mlp(hidden_states)
    hidden_states = residual + hidden_states
    return hidden_states, attention


# ==============================================================================
# 2. DeepSpeed Zero3 Hang Fix (Process Pending)
# 修复部分 GPU 无图片数据导致 Visual Encoder 参数不同步的问题
# ==============================================================================
def qwen3_model_forward_patched(
    self,
    input_ids: torch.LongTensor = None,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_values: Optional[Any] = None, # Type hint simplified
    inputs_embeds: Optional[torch.FloatTensor] = None,
    pixel_values: Optional[torch.Tensor] = None,
    pixel_values_videos: Optional[torch.FloatTensor] = None,
    image_grid_thw: Optional[torch.LongTensor] = None,
    video_grid_thw: Optional[torch.LongTensor] = None,
    cache_position: Optional[torch.LongTensor] = None,
    **kwargs: Unpack[FlashAttentionKwargs],
) -> Union[tuple, Qwen3VLModelOutputWithPast]:

    if (input_ids is None) ^ (inputs_embeds is not None):
        raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

    if inputs_embeds is None:
        inputs_embeds = self.get_input_embeddings()(input_ids)

    image_mask = None
    video_mask = None

    # --- PATCH START: DeepSpeed Zero3 Synchronization ---
    # 检查全局是否有图像
    has_images_global = False
    if pixel_values is not None:
        has_images_local = torch.tensor(1, device=inputs_embeds.device)
    else:
        has_images_local = torch.tensor(0, device=inputs_embeds.device)
    torch.distributed.all_reduce(has_images_local, op=torch.distributed.ReduceOp.MAX)
    has_images_global = has_images_local.item() > 0

    if has_images_global:
        if pixel_values is not None:
            # 正常处理
            image_embeds, deepstack_image_embeds = self.get_image_features(pixel_values, image_grid_thw)
            image_embeds = torch.cat(image_embeds, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
            image_mask, _ = self.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, image_features=image_embeds
            )
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)
        else:
            # 当前 GPU 无图像，但全局有 -> 运行 Dummy Visual Forward 以同步参数
            with torch.no_grad():
                # 构造最小 Dummy 输入
                # 假设 Qwen3 视觉输入通道符合 patch_size * patch_size * temporal * channels
                # 这里的 1536 是基于 16x16 patch, 2 temporal frames, 3 channels 的常见值
                dummy_dim = 1536
                dummy_pixel_values = torch.zeros((1, dummy_dim), device=inputs_embeds.device, dtype=self.visual.dtype)
                # 构造最小 grid: 1帧, 16高, 16宽 (假设 patch size 16)
                dummy_grid_thw = torch.tensor([[1, 1, 1]], device=inputs_embeds.device, dtype=torch.long)

                # 临时禁用梯度检查点以避免警告
                original_gc = self.visual.gradient_checkpointing
                self.visual.gradient_checkpointing = False
                try:
                    # 执行 visual forward，但不使用结果
                    self.visual(dummy_pixel_values, grid_thw=dummy_grid_thw)
                finally:
                    self.visual.gradient_checkpointing = original_gc

    # 检查全局是否有视频 (同理)
    has_videos_global = False
    if pixel_values_videos is not None:
        has_videos_local = torch.tensor(1, device=inputs_embeds.device)
    else:
        has_videos_local = torch.tensor(0, device=inputs_embeds.device)
    torch.distributed.all_reduce(has_videos_local, op=torch.distributed.ReduceOp.MAX)
    has_videos_global = has_videos_local.item() > 0

    if has_videos_global:
        if pixel_values_videos is not None:
            video_embeds, deepstack_video_embeds = self.get_video_features(pixel_values_videos, video_grid_thw)
            video_embeds = torch.cat(video_embeds, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
            _, video_mask = self.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, video_features=video_embeds
            )
            inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)
        else:
            # Dummy Forward for Video
            with torch.no_grad():
                dummy_dim = 1176
                dummy_pixel_values = torch.zeros((1, dummy_dim), device=inputs_embeds.device, dtype=self.visual.dtype)
                dummy_grid_thw = torch.tensor([[1, 14, 14]], device=inputs_embeds.device, dtype=torch.long)

                # 临时禁用梯度检查点以避免警告
                original_gc = self.visual.gradient_checkpointing
                self.visual.gradient_checkpointing = False
                try:
                    self.visual(dummy_pixel_values, grid_thw=dummy_grid_thw)
                finally:
                    self.visual.gradient_checkpointing = original_gc
    # --- PATCH END ---

    # 下面是源码中原本的 DeepStack 和 Mask 合并逻辑，保持原样
    visual_pos_masks = None
    deepstack_visual_embeds = None
    if image_mask is not None and video_mask is not None:
        image_mask = image_mask[..., 0]
        video_mask = video_mask[..., 0]
        visual_pos_masks = image_mask | video_mask
        deepstack_visual_embeds = []
        image_mask_joint = image_mask[visual_pos_masks]
        video_mask_joint = video_mask[visual_pos_masks]
        for img_embed, vid_embed in zip(deepstack_image_embeds, deepstack_video_embeds):
            embed_joint = img_embed.new_zeros(visual_pos_masks.sum(), img_embed.shape[-1]).to(img_embed.device)
            embed_joint[image_mask_joint, :] = img_embed
            embed_joint[video_mask_joint, :] = vid_embed
            deepstack_visual_embeds.append(embed_joint)
    elif image_mask is not None:
        image_mask = image_mask[..., 0]
        visual_pos_masks = image_mask
        deepstack_visual_embeds = deepstack_image_embeds
    elif video_mask is not None:
        video_mask = video_mask[..., 0]
        visual_pos_masks = video_mask
        deepstack_visual_embeds = deepstack_video_embeds

    if position_ids is None:
        # ... (省略原本冗长的 position_id 计算逻辑，直接调用源码中的逻辑)
        # 为了 Patch 的完整性，这里必须复制源码中的 position_id 计算部分
        # ⚠️ 注意：此处代码较长，必须确保和源码一致
        attention_mask_tensor = (
            attention_mask if not isinstance(attention_mask, dict) else attention_mask["full_attention"]
        )
        if attention_mask_tensor is not None and attention_mask_tensor.ndim == 4:
            attention_mask_tensor = torch.diagonal(attention_mask_tensor[:, 0], dim1=1, dim2=2)
            if attention_mask_tensor.dtype.is_floating_point:
                attention_mask_tensor = attention_mask_tensor / torch.finfo(attention_mask_tensor.dtype).min
                attention_mask_tensor = (1.0 - attention_mask_tensor).int()

        prefill_compiled_stage = is_torchdynamo_compiling() and (
            (input_ids is not None and input_ids.shape[1] != 1)
            or (inputs_embeds is not None and inputs_embeds.shape[1] != 1)
        )
        prefill_noncompiled_stage = not is_torchdynamo_compiling() and (
            (cache_position is not None and cache_position[0] == 0)
            or (past_key_values is None or past_key_values.get_seq_length() == 0)
        )
        if (prefill_compiled_stage or prefill_noncompiled_stage) or self.rope_deltas is None:
            position_ids, rope_deltas = self.get_rope_index(
                input_ids,
                image_grid_thw,
                video_grid_thw,
                attention_mask=attention_mask_tensor,
            )
            self.rope_deltas = rope_deltas
        else:
            batch_size, seq_length, _ = inputs_embeds.shape
            delta = (
                (cache_position[0] + self.rope_deltas).to(inputs_embeds.device)
                if cache_position is not None
                else 0
            )
            position_ids = torch.arange(seq_length, device=inputs_embeds.device)
            position_ids = position_ids.view(1, -1).expand(batch_size, -1)
            if cache_position is not None:
                delta = delta.repeat_interleave(batch_size // delta.shape[0], dim=0)
            position_ids = position_ids.add(delta)
            position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)

    outputs = self.language_model(
        input_ids=None,
        position_ids=position_ids,
        attention_mask=attention_mask,
        past_key_values=past_key_values,
        inputs_embeds=inputs_embeds,
        cache_position=cache_position,
        visual_pos_masks=visual_pos_masks,
        deepstack_visual_embeds=deepstack_visual_embeds,
        **kwargs,
    )

    return Qwen3VLModelOutputWithPast(
        hidden_states=outputs.hidden_states,
        last_hidden_state=outputs.last_hidden_state,
        past_key_values=outputs.past_key_values,
        rope_deltas=self.rope_deltas,
    )

from transformers.models.qwen3_vl.modeling_qwen3_vl import FlashAttentionKwargs, BaseModelOutputWithPast, DynamicCache, Unpack, create_causal_mask
def qwen3_text_model_forward_patched(
        self: Qwen3VLTextModel,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[DynamicCache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        # args for deepstack
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        visual_pos_masks: Optional[torch.Tensor] = None,
        deepstack_visual_embeds: Optional[list[torch.Tensor]] = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> Union[tuple, BaseModelOutputWithPast]:
        r"""
        visual_pos_masks (`torch.Tensor` of shape `(batch_size, seqlen)`, *optional*):
            The mask of the visual positions.
        deepstack_visual_embeds (`list[torch.Tensor]`, *optional*):
            The deepstack visual embeddings. The shape is (num_layers, visual_seqlen, embed_dim).
            The feature is extracted from the different visual encoder layers, and fed to the decoder
            hidden states. It's from the paper DeepStack(https://arxiv.org/abs/2406.04334).
        """
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        # torch.jit.trace() doesn't support cache objects in the output
        if use_cache and past_key_values is None and not torch.jit.is_tracing():
            past_key_values = DynamicCache(config=self.config)

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if cache_position is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position = torch.arange(
                past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1], device=inputs_embeds.device
            )

        # the hard coded `3` is for temporal, height and width.
        if position_ids is None:
            position_ids = cache_position.view(1, 1, -1).expand(3, inputs_embeds.shape[0], -1)
        elif position_ids.ndim == 2:
            position_ids = position_ids[None, ...].expand(3, position_ids.shape[0], -1)

        if position_ids.ndim == 3 and position_ids.shape[0] == 4:
            text_position_ids = position_ids[0]
            position_ids = position_ids[1:]
        else:
            text_position_ids = position_ids[0]

        attention_mask = create_causal_mask(
            config=self.config,
            input_embeds=inputs_embeds,
            attention_mask=attention_mask,
            cache_position=cache_position,
            past_key_values=past_key_values,
            position_ids=text_position_ids,
        )

        hidden_states = inputs_embeds

        # create position embeddings to be shared across the decoder layers
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        all_hidden_states = () if output_hidden_states else None
        all_attnentions = () if output_attentions else None

        # decoder layers
        for layer_idx, decoder_layer in enumerate(self.layers):
            layer_outputs, attentions = decoder_layer(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=text_position_ids,
                past_key_values=past_key_values,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                **kwargs,
            )
            hidden_states = layer_outputs
            if output_hidden_states:
                all_hidden_states += (hidden_states,)
            if output_attentions:
                all_attnentions += (attentions,)
            

            # add visual features to the hidden states of first several layers
            if deepstack_visual_embeds is not None and layer_idx in range(len(deepstack_visual_embeds)):
                hidden_states = self._deepstack_process(
                    hidden_states,
                    visual_pos_masks,
                    deepstack_visual_embeds[layer_idx],
                )

        hidden_states = self.norm(hidden_states)
        
        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        return BaseModelOutputWithPast(
            hidden_states=all_hidden_states,
            attentions=all_attnentions,
            last_hidden_state=hidden_states,
            past_key_values=past_key_values,
        )

def qwen3_vision_forward_patched(self: Qwen3VLVisionModel, hidden_states: torch.Tensor, grid_thw: torch.Tensor, **kwargs) -> tuple:
    """
    Args:
        hidden_states (`torch.Tensor` of shape `(seq_len, hidden_size)`):
            The final hidden states of the model.
        grid_thw (`torch.Tensor` of shape `(num_images_or_videos, 3)`):
            The temporal, height and width of feature shape of each image in LLM.

    Returns:
        tuple: (hidden_states, high_res_hidden_states, position_embeddings)
    """
    # Step 1: Patch Embedding
    hidden_states = self.patch_embed(hidden_states)

    # Step 2: Absolute Position Embedding (Qwen3 Specific)
    # Qwen3 uses learnable absolute position embeddings with interpolation
    pos_embeds = self.fast_pos_embed_interpolate(grid_thw)
    hidden_states = hidden_states + pos_embeds

    # Step 3: Rotary Position Embedding (RoPE)
    rotary_pos_emb = self.rot_pos_emb(grid_thw)

    # Step 4: Reshape and Prepare Position Embeddings
    seq_len, _ = hidden_states.size()
    hidden_states = hidden_states.reshape(seq_len, -1)
    
    rotary_pos_emb = rotary_pos_emb.reshape(seq_len, -1)
    emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
    position_embeddings = (emb.cos(), emb.sin())

    # Step 5: Calculate Cumulative Sequence Lengths (cu_seqlens)
    cu_seqlens = torch.repeat_interleave(grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0]).cumsum(
        dim=0,
        dtype=grid_thw.dtype if torch.jit.is_tracing() else torch.int32,
    )
    cu_seqlens = F.pad(cu_seqlens, (1, 0), value=0)

    # Step 6: Transformer Blocks Iteration
    deepstack_feature_lists = []
    for layer_num, blk in enumerate(self.blocks):
        # Only use gradient checkpointing if:
        # 1. gradient_checkpointing is enabled
        # 2. model is in training mode
        # 3. hidden_states requires gradients
        if self.gradient_checkpointing and self.training and hidden_states.requires_grad: # Ensure position embeddings are passed to the checkpointed function
            hidden_states = self._gradient_checkpointing_func(
                blk.__call__,
                hidden_states,
                cu_seqlens,
                rotary_pos_emb,
                position_embeddings,
                **kwargs,
            )
        else:
            hidden_states = blk(
                hidden_states,
                cu_seqlens=cu_seqlens,
                position_embeddings=position_embeddings,
                **kwargs,
            )
        if layer_num in self.deepstack_visual_indexes:
            deepstack_feature = self.deepstack_merger_list[self.deepstack_visual_indexes.index(layer_num)](
                hidden_states
            )
            deepstack_feature_lists.append(deepstack_feature)
    
    # Step 7: Capture High Resolution States (Before Merger)
    # This corresponds to the feature map before downsampling
    high_res_hidden_states = hidden_states

    # Step 8: Final Merger (Downsampling)
    hidden_states = self.merger(hidden_states)

    # Step 9: Return strictly the 3 requested values
    return hidden_states, deepstack_feature_lists, high_res_hidden_states, position_embeddings

def qwen3_get_image_features_patched(self, pixel_values: torch.FloatTensor, image_grid_thw: Optional[torch.LongTensor] = None):
    """
    Encodes images into continuous embeddings that can be forwarded to the language model. The deepstack visual features are also returned.

    Args:
        pixel_values (`torch.FloatTensor` of shape `(batch_size, num_channels, image_size, image_size)`):
            The tensors corresponding to the input images.
        image_grid_thw (`torch.LongTensor` of shape `(num_images, 3)`, *optional*):
            The temporal, height and width of feature shape of each image in LLM.
    """
    pixel_values = pixel_values.type(self.visual.dtype)
    image_embeds, deepstack_image_embeds, high_res_image_embeds, visual_pe = self.visual(pixel_values, grid_thw=image_grid_thw)
    split_sizes = (image_grid_thw.prod(-1) // self.visual.spatial_merge_size**2).tolist()
    image_embeds = torch.split(image_embeds, split_sizes)
    return image_embeds, deepstack_image_embeds, high_res_image_embeds, visual_pe

# ==============================================================================
# 3. Weights Only Fix (PyTorch 2.6 Compatibility)
# 保持不变，这是通用的
# ==============================================================================
from deepspeed.runtime.checkpoint_engine.torch_checkpoint_engine import TorchCheckpointEngine
def weigths_only_load(self, path: str, map_location=None):
    logger.info(f"[Torch] Loading checkpoint from {path}...")
    partition = torch.load(path, map_location=map_location, weights_only=False)
    logger.info(f"[Torch] Loaded checkpoint from {path}.")
    return partition

def monkey_patch_torch_load():
    TorchCheckpointEngine.load = weigths_only_load


def monkey_patch_qwen3_forward():
    # Patch Qwen3VLModel instead of ForConditionalGeneration
    Qwen3VLModel.forward = qwen3_model_forward_patched
    Qwen3VLVisionModel.forward = qwen3_vision_forward_patched
    Qwen3VLTextModel.forward = qwen3_text_model_forward_patched
    Qwen3VLModel.get_image_features = qwen3_get_image_features_patched
    Qwen3VLVisionAttention.forward = qwen3_vision_attn_forward_patched
    Qwen3VLTextDecoderLayer.forward = qwen3_text_decoder_layer_forward_patched