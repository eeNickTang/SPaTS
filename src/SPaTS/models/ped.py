import os
import copy 
import deepspeed
from typing import Optional, Union, Callable, List, Tuple

import torch
import torch.nn as nn

from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLTextRMSNorm as RMSNorm
)
from SPaTS.utils.flash_attn_patch import flash_attn_varlen_func, apply_rotary_emb

# =============================================================================
# [Backbone Module] Attention Mechanism (Keep Standard)
# =============================================================================

class PEDFlashAttention2(nn.Module):
    def __init__(self, dim: int, num_heads: int = 16, dtype=torch.bfloat16) -> None:
        super().__init__()
        self.dtype = dtype
        self.num_heads = num_heads
        self.q_proj = nn.Linear(dim, dim, bias=True)
        self.k_proj = nn.Linear(dim, dim, bias=True)
        self.v_proj = nn.Linear(dim, dim, bias=True)
        self.proj = nn.Linear(dim, dim)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        query_cu_seqlens: torch.Tensor,
        key_cu_seqlens: torch.Tensor,
        query_pos_emb: torch.Tensor,
        key_pos_emb: torch.Tensor,
        is_rotary_pos_emb: Tuple[bool] = (True, True)
    ) -> torch.Tensor:
        src_dtype = query.dtype
        q = self.q_proj(query) if is_rotary_pos_emb[0] else self.q_proj(query + query_pos_emb)
        k = self.k_proj(key) if is_rotary_pos_emb[1] else self.k_proj(key + key_pos_emb)
        v = self.v_proj(key)

        q = q.reshape(query.shape[0], self.num_heads, -1)
        k = k.reshape(key.shape[0], self.num_heads, -1)
        v = v.reshape(key.shape[0], self.num_heads, -1)

        if is_rotary_pos_emb[0]:
            cos, sin = query_pos_emb
            cos = cos.chunk(2, dim=-1)[0].contiguous()
            sin = sin.chunk(2, dim=-1)[0].contiguous()
            q = q.unsqueeze(0)
            q = apply_rotary_emb(q.float(), cos.float(), sin.float()).type_as(q)
            q = q.squeeze(0)
        if is_rotary_pos_emb[1]:
            cos, sin = key_pos_emb
            cos = cos.chunk(2, dim=-1)[0].contiguous()
            sin = sin.chunk(2, dim=-1)[0].contiguous()
            k = k.unsqueeze(0)
            k = apply_rotary_emb(k.float(), cos.float(), sin.float()).type_as(k)
            k = k.squeeze(0)

        max_seqlen_q = (query_cu_seqlens[1:] - query_cu_seqlens[:-1]).max().item()
        max_seqlen_k = (key_cu_seqlens[1:] - key_cu_seqlens[:-1]).max().item()
        
        # Flash Attention Call
        _q = q.to(torch.bfloat16)
        _k = k.to(torch.bfloat16)
        _v = v.to(torch.bfloat16)
        
        attn_output = flash_attn_varlen_func(
            _q, _k, _v, 
            query_cu_seqlens, key_cu_seqlens, 
            max_seqlen_q, max_seqlen_k
        ).reshape(query.shape[0], -1).to(src_dtype)


        attn_output = self.proj(attn_output)
        return attn_output.to(self.dtype)


PED_VISION_ATTENTION_CLASSES = {
    "flash_attention_2": PEDFlashAttention2,
}

# =============================================================================
# [Backbone Module] Decoder Block (Keep Standard)
# =============================================================================

class PatchEnhancedDecoderBlock(nn.Module):
    def __init__(self, config, attn_implementation: str = "sdpa", update_memory: bool = False, dtype=torch.bfloat16, eps: float = 1e-6) -> None:
        super().__init__()
        self.dtype = dtype

        self.norm1 = RMSNorm(config['hidden_size'], eps=eps)
        self.norm2 = RMSNorm(config['hidden_size'], eps=eps)
        self.norm3 = RMSNorm(config['hidden_size'], eps=eps)
        self.norm4 = RMSNorm(config['hidden_size'], eps=eps)

        self.self_attn = PED_VISION_ATTENTION_CLASSES[attn_implementation](
            config['hidden_size'], num_heads=config['num_heads'], dtype=self.dtype
        )
        self.cross_attn_query_to_image = PED_VISION_ATTENTION_CLASSES[attn_implementation](
            config['hidden_size'], num_heads=config['num_heads'], dtype=self.dtype
        )
        self.mlp = nn.Sequential(
            nn.Linear(config['hidden_size'], config['intermediate_size']),
            nn.GELU(),
            nn.Linear(config['intermediate_size'], config['hidden_size'])
        )
        self.update_memory = update_memory
        if update_memory:
            self.cross_attn_image_to_query = PED_VISION_ATTENTION_CLASSES[attn_implementation](
                config['hidden_size'], num_heads=config['num_heads'], dtype=self.dtype
            )
            self.norm5 = RMSNorm(config['hidden_size'], eps=eps)
            self.norm6 = RMSNorm(config['hidden_size'], eps=eps)

    def forward(
        self,
        query: torch.Tensor,
        memory: torch.Tensor,
        query_cu_seqlens: torch.Tensor,
        memory_cu_seqlens: torch.Tensor,
        query_pos: torch.Tensor,
        memory_pos: torch.Tensor,
    ) -> torch.Tensor:
        # Self Attention
        query_norm = self.norm1(query)
        query = query + self.self_attn(query_norm, query_norm, query_cu_seqlens, query_cu_seqlens, query_pos, query_pos, (False, False))

        # Cross Attention (Query -> Image)
        query_norm = self.norm2(query)
        mem_norm = self.norm3(memory)
        query = query + self.cross_attn_query_to_image(query_norm, mem_norm, query_cu_seqlens, memory_cu_seqlens, query_pos, memory_pos, (False, True))

        # MLP
        query = query + self.mlp(self.norm4(query))

        # Update Memory (Optional)
        if self.update_memory:
            query_norm = self.norm5(query)
            memory_norm = self.norm6(memory)
            memory = memory + self.cross_attn_image_to_query(memory_norm, query_norm, memory_cu_seqlens, query_cu_seqlens, memory_pos, query_pos, (True, False))

            return query, memory
        else:
            return query

# =============================================================================
# Optional geometry feature interaction
# =============================================================================

class GeometricInteractionModule(nn.Module):
    def __init__(self, hidden_size, eps=1e-6, dtype=torch.bfloat16):
        super().__init__()
        self.eps = eps

        # Projections
        self.point_to_box = nn.Linear(hidden_size, hidden_size)
        self.box_to_curve = nn.Linear(hidden_size, hidden_size)
        self.point_to_curve = nn.Linear(hidden_size, hidden_size)

        # Normalization with adjusted eps
        self.norm_box = RMSNorm(hidden_size, eps=self.eps)
        self.norm_curve = RMSNorm(hidden_size, eps=self.eps)
        self.norm_point = RMSNorm(hidden_size, eps=self.eps)
        self.norm_score = RMSNorm(hidden_size, eps=self.eps)

    def forward(self, point_feat, box_feat, curve_feat, score_feat):
        # Point -> Box
        p2b = self.point_to_box(point_feat)
        box_feat = self.norm_box(box_feat + p2b)

        # Point -> Curve and Box -> Curve
        p2c = self.point_to_curve(point_feat)
        b2c = self.box_to_curve(box_feat)
        curve_feat = self.norm_curve(curve_feat + p2c + b2c)

        # Point identity
        point_feat = self.norm_point(point_feat)
        score_feat = self.norm_score(score_feat)

        return point_feat, box_feat, curve_feat, score_feat

# =============================================================================
# [Main Decoder] SPaTS Decoder with Vector Output
# =============================================================================

class PatchEnhancedDecoder(nn.Module):
    def __init__(self, config, dtype):
        super().__init__()

        self.config = config
        self.dtype = dtype
        self.eps = 1e-4

        # Visual Prompt Embedding
        self.vp_embedding = nn.Embedding(1, config['hidden_size']).to(dtype=self.dtype)

        # Task Tokens: Bbox [0], Point [1], Curve [2], Score [3]
        self.task_tokens = nn.Embedding(4, config['hidden_size']).to(dtype=self.dtype)

        # Input Projection
        self.input_projection = nn.Sequential(
            RMSNorm(config['llm_hidden_state'], eps=self.eps),
            nn.Linear(config['llm_hidden_state'], config['hidden_size']),
            nn.GELU(),
            nn.Linear(config['hidden_size'], config['hidden_size']),
        )

        self.spatial_merge_size = config['spatial_merge_size']
        self.patch_size = config['patch_size']
        
        # --- Transformer Backbones ---
        self.low_res_transformer = PatchEnhancedDecoderBlock(config, config['attn_implementation'], update_memory=True, dtype=self.dtype, eps=self.eps)
        self.high_res_transformer1 = PatchEnhancedDecoderBlock(config, config['attn_implementation'], update_memory=True, dtype=self.dtype, eps=self.eps)
        self.high_res_transformer2 = PatchEnhancedDecoderBlock(config, config['attn_implementation'], update_memory=False, dtype=self.dtype, eps=self.eps)
        self.high_res_norm = RMSNorm(config['hidden_size'], eps=self.eps)

        # --- Optional geometry interaction ---
        if config.get('use_geometry_interaction', True):
            self.geometry_interaction = GeometricInteractionModule(config['hidden_size'], eps=self.eps, dtype=self.dtype)

        # --- Prediction Heads ---
        def build_head(out_dim):
            return nn.Sequential(
                nn.Linear(config['hidden_size'], config['hidden_size']),
                nn.GELU(),
                nn.Linear(config['hidden_size'], config['hidden_size']),
                nn.GELU(),
                nn.Linear(config['hidden_size'], out_dim),
                nn.Sigmoid()
            )

        self.bbox_head = build_head(4)
        self.point_head = build_head(2)
        self.bezier_head = build_head(16)
        self.score_head = nn.Linear(config['hidden_size'], 1)

        self.decode_batch_size = config.get('decode_batch_size', 256)


    def _forward(self, object_feat, cu_low_res_feats, cu_high_res_feats, visual_pe, cu_patch, obj_image_grid_thws, device):
        # ------------------------------------------------------------------
        # 1. Preprocessing & Input Construction
        # ------------------------------------------------------------------
        vp_num_into_obj = [i.shape[0] for i in object_feat]
        max_vp_num_into_obj = max(vp_num_into_obj)
        num_object = object_feat.shape[0]

        cu_query = []
        num_task_tokens = 4 
        
        query_attn_mask = torch.zeros((num_object, max_vp_num_into_obj + num_task_tokens), dtype=torch.bool).to(device)

        object_feat = object_feat.view(-1, object_feat.shape[-1]) 
        all_object_feat = self.input_projection(object_feat)

        acc_obj_num = 0 
        for obj_idx, obj_num in enumerate(vp_num_into_obj):
            cu_query.append(self.task_tokens.weight)
            cu_query.append(all_object_feat[acc_obj_num: acc_obj_num+obj_num] + self.vp_embedding.weight)
            query_attn_mask[obj_idx, :num_task_tokens + obj_num] = 1
            acc_obj_num += obj_num

        cu_query = torch.cat(cu_query, dim=0) 

        # [正确] 这里生成的 query_cu_seqlens 已经是 (N+1) 的形状，以 0 开头
        query_cu_seqlens = torch.nn.functional.pad(
            query_attn_mask.sum(dim=-1).cumsum(dim=-1), (1, 0), 'constant', 0
        ).to(torch.int32)
        
        # ------------------------------------------------------------------
        # 2. Image Feature Preparation (Low Res)
        # ------------------------------------------------------------------
        # 此时传入的 cu_patch 已经被外层方法确保包含了开头的 0，形状严格为 (batch_size + 1)
        low_res_feats_cu_seqlens = (cu_patch // self.spatial_merge_size**2).to(torch.int32)
        cu_low_res_feats = self.input_projection(cu_low_res_feats)
        visual_pe_d = visual_pe[0].shape[-1]
        
        low_res_visual_pe = (
            visual_pe[0].reshape(-1, self.spatial_merge_size**2, visual_pe_d)[:, 0, :], 
            visual_pe[1].reshape(-1, self.spatial_merge_size**2, visual_pe_d)[:, 0, :]
        )

        # ------------------------------------------------------------------
        # 3. Transformer Processing
        # ------------------------------------------------------------------
        output = cu_query
        output, cu_low_res_feats = self.low_res_transformer(
            output, cu_low_res_feats,
            query_cu_seqlens, low_res_feats_cu_seqlens,
            cu_query, low_res_visual_pe
        )

        high_res_feats_cu_seqlens = cu_patch
        cu_high_res_feats = self.high_res_norm(
            cu_low_res_feats.unsqueeze(1).repeat_interleave(self.spatial_merge_size ** 2, dim=1).flatten(0, 1) + cu_high_res_feats
        )
        high_res_visual_pe = visual_pe

        output, cu_high_res_feats = self.high_res_transformer1(
            output, cu_high_res_feats, 
            query_cu_seqlens, high_res_feats_cu_seqlens, 
            cu_query, high_res_visual_pe
        )
        output = self.high_res_transformer2(
            output, cu_high_res_feats, 
            query_cu_seqlens, high_res_feats_cu_seqlens, 
            cu_query, high_res_visual_pe
        )

        # ------------------------------------------------------------------
        # 4. Token Extraction & Hierarchical Interaction
        # ------------------------------------------------------------------
        output_in_batch = torch.zeros(
            (num_object, max_vp_num_into_obj + num_task_tokens, self.config['hidden_size']), 
            dtype=output.dtype
        ).to(device)
        output_in_batch[query_attn_mask] = output

        bbox_feat = output_in_batch[:, 0]
        point_feat = output_in_batch[:, 1]
        curve_feat = output_in_batch[:, 2]
        score_feat = output_in_batch[:, 3]

        if self.config.get('use_geometry_interaction', True):
            point_feat, bbox_feat, curve_feat, score_feat = self.geometry_interaction(point_feat, bbox_feat, curve_feat, score_feat)

        # ------------------------------------------------------------------
        # 5. Final Regression / Classification
        # ------------------------------------------------------------------
        pred_points = self.point_head(point_feat)
        pred_boxes = self.bbox_head(bbox_feat)
        pred_bezier = self.bezier_head(curve_feat).reshape(num_object, 8, 2)
        pred_scores = self.score_head(score_feat)

        return pred_points, pred_boxes, pred_bezier, pred_scores

    def forward(
        self,
        object_feat,
        cu_low_res_feats,
        cu_high_res_feats,
        visual_pe,
        cu_patch,
        obj_image_grid_thws,
        device
    ):
        """
        分批处理objects以避免Flash Attention的batch size限制
        使用 self.decode_batch_size 来控制批次大小
        """
        decode_batch_size = self.decode_batch_size
        num_objects = object_feat.shape[0]

        # 如果objects数量小于等于批次大小或未设置分批，直接处理
        if decode_batch_size <= 0 or num_objects <= decode_batch_size:
            # [关键修复 1]: 确保传入直通逻辑的 cu_patch 包含开头的 0，满足 (batch_size + 1) 形状
            if len(cu_patch) == num_objects:
                padded_cu_patch = torch.nn.functional.pad(cu_patch, (1, 0), 'constant', 0).to(torch.int32)
            else:
                padded_cu_patch = cu_patch.to(torch.int32)
                
            return self._forward(
                object_feat, cu_low_res_feats, cu_high_res_feats,
                visual_pe, padded_cu_patch, obj_image_grid_thws, device
            )

        all_pred_points = []
        all_pred_boxes = []
        all_pred_bezier = []
        all_pred_scores = []

        num_batches = (num_objects + decode_batch_size - 1) // decode_batch_size

        for batch_idx in range(num_batches):
            start_idx = batch_idx * decode_batch_size
            end_idx = min((batch_idx + 1) * decode_batch_size, num_objects)

            batch_object_feat = object_feat[start_idx:end_idx]
            batch_obj_image_grid_thws = obj_image_grid_thws[start_idx:end_idx]

            start_patch = cu_patch[start_idx - 1] if start_idx > 0 else 0
            end_patch = cu_patch[end_idx - 1]

            # 提取当前批次的相对偏移
            batch_cu_patch_subset = cu_patch[start_idx:end_idx] - start_patch
            
            # [关键修复 2]: 显式给切片后的 batch_cu_patch 头部补 0，确保 Flash Attention 不报错
            batch_cu_patch = torch.nn.functional.pad(batch_cu_patch_subset, (1, 0), 'constant', 0).to(torch.int32)

            batch_low_res_start = start_patch // self.spatial_merge_size**2
            batch_low_res_end = end_patch // self.spatial_merge_size**2
            batch_cu_low_res_feats = cu_low_res_feats[batch_low_res_start:batch_low_res_end]

            batch_cu_high_res_feats = cu_high_res_feats[start_patch:end_patch]

            batch_visual_pe = (
                visual_pe[0][start_patch:end_patch],
                visual_pe[1][start_patch:end_patch]
            )

            pred_points, pred_boxes, pred_bezier, pred_scores = self._forward(
                batch_object_feat,
                batch_cu_low_res_feats,
                batch_cu_high_res_feats,
                batch_visual_pe,
                batch_cu_patch,
                batch_obj_image_grid_thws,
                device
            )

            all_pred_points.append(pred_points)
            all_pred_boxes.append(pred_boxes)
            all_pred_bezier.append(pred_bezier)
            all_pred_scores.append(pred_scores)

        return (
            torch.cat(all_pred_points, dim=0),
            torch.cat(all_pred_boxes, dim=0),
            torch.cat(all_pred_bezier, dim=0),
            torch.cat(all_pred_scores, dim=0)
        )