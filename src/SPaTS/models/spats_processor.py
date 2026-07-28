import torch
from transformers.tokenization_utils import AddedToken
from transformers.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor

class VisonTextProcessingClass(object):
    def __init__(self, processing_class, spatial_merge_size=2):
        self.processing_class: Qwen3VLProcessor = processing_class
        self.spatial_merge_size = spatial_merge_size
        self.model_embed_token_size = len(processing_class.tokenizer.get_vocab())

    def __getattr__(self, name: str):
        if hasattr(self.processing_class, name):
            return getattr(self.processing_class, name)
        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")
    
    def prepare(self, model_embed_token_size):
        current_vocab_size = len(self.processing_class.tokenizer.get_vocab())
        self.model_embed_token_size = model_embed_token_size
        
        need_pad_size = model_embed_token_size - current_vocab_size
        
        assert  ('<content>' in self.processing_class.tokenizer.vocab and '</content>' in self.processing_class.tokenizer.vocab) or need_pad_size > 0, "Tokenizer already has special tokens."


        if need_pad_size > 2:
            # special tokens to add
            special_to_add = [
                AddedToken("<content>", lstrip=False, rstrip=False, special=False, normalized=False),
                AddedToken("</content>", lstrip=False, rstrip=False, special=False, normalized=False),
            ]
            
            # fill the gap with empty tokens
            remaining_gap = need_pad_size - len(special_to_add)
            pad_tokens = special_to_add + [
                AddedToken(f"<|empty_token_{i}|>", lstrip=False, rstrip=False, special=True, normalized=False) 
                for i in range(remaining_gap)
            ]

            # 3. 统一添加到 tokenizer 中
            self.processing_class.tokenizer.add_tokens(pad_tokens)
        return True

    
    def set_image_grid_thw(self, image_grid_thw):
        # add visual patch tokenization into processing_class
        max_visual_patch_num = image_grid_thw.cumprod(-1).max(dim=0)[0][-1] // (self.spatial_merge_size) ** 2
        if len(self.processing_class.tokenizer.get_vocab()) - self.model_embed_token_size < max_visual_patch_num:
            self.processing_class.tokenizer.add_tokens([AddedToken("<|VT_%d|>" % i, lstrip=False, rstrip=False, special=False, normalized=False) for i in range(len(self.processing_class.tokenizer.get_vocab()) - self.model_embed_token_size, max_visual_patch_num)])
        return True

    def __call__(self, *args, **kwargs):
        parent_ret = self.processing_class(*args, **kwargs)
        if 'image_grid_thw' in parent_ret:
            self.set_image_grid_thw(parent_ret['image_grid_thw'])
        return parent_ret
    
    def assign_to_global_vt_id(self, input_ids, image_grid_thw):
        visual_patch_mask = input_ids >= self.model_embed_token_size
        if visual_patch_mask.sum() > 0:
            each_sample_image_patches = torch.nn.functional.pad((image_grid_thw.cumprod(-1)[:,-1] // (self.spatial_merge_size) ** 2).cumsum(dim=-1), (1, 0), 'constant', 0)
            each_sample_image_patches_ = each_sample_image_patches[:-1, None].expand(-1, input_ids.shape[1])
            input_ids[visual_patch_mask] += each_sample_image_patches_[visual_patch_mask]
        return input_ids
    
    def assign_to_local_vt_id(self, input_ids, image_grid_thw):
        visual_patch_mask = input_ids >= self.model_embed_token_size
        if visual_patch_mask.sum() > 0:
            each_sample_image_patches = torch.nn.functional.pad((image_grid_thw.cumprod(-1)[:,-1] // (self.spatial_merge_size) ** 2).cumsum(dim=-1), (1, 0), 'constant', 0)
            each_sample_image_patches_ = each_sample_image_patches[:-1, None].expand(-1, input_ids.shape[1])
            input_ids[visual_patch_mask] -= each_sample_image_patches_[visual_patch_mask]
        return input_ids
    
    def pid2vt(self, patch_ids):
        if type(patch_ids) == int:
            patch_ids = [patch_ids]
        else:
            patch_ids = [int(i) for i in patch_ids]
        return ''.join(['<|VT_%d|>' % i for i in patch_ids])

def is_visual_token(token_str):
    return '<|VT_' in token_str and '|>' in token_str

import re

def completion_format_check(completion_str: str, check_num: bool = True) -> tuple[bool, str]:
    """
    Validates the structural integrity of the VT-content completion string.
    Checks for label presence, count consistency, and orphaned tags.
    """
    if not completion_str or not completion_str.strip():
        return False, "Empty input string."

    # 1. Extract declared count and label in a single pass (e.g., '7 ["text"]')
    prefix_match = re.search(r'(\d+)\s+\["(.*?)"\]', completion_str)
    if not prefix_match:
        return False, "Missing expected count or bracket label (e.g., '3 [\"text\"]')."
    
    expected_count = int(prefix_match.group(1))

    # 2. Extract all valid object blocks: (One or more VT tokens) + <content>...</content>
    # Group 1 captures the VT sequence part for inner consistency checks
    block_pattern = r'((?:<\|VT_\d+\|\>\s*)+)<content>.*?</content>'
    valid_blocks = re.findall(block_pattern, completion_str, re.DOTALL)
    num_valid_blocks = len(valid_blocks)

    if num_valid_blocks == 0:
        return False, "No valid <|VT_x|><content>...</content> blocks found."

    if num_valid_blocks != expected_count and check_num:
        return False, f"Count mismatch: Expected {expected_count} blocks but found {num_valid_blocks}."

    # 3. Global Tag Accountability (Orphan Detection)
    # Count ALL occurrences of tags in the entire string to find floating/orphaned ones
    total_vt_tags = len(re.findall(r'<\|VT_\d+\|>', completion_str))
    total_content_tags = len(re.findall(r'<content>', completion_str))

    # Calculate how many VT tokens are actually inside our valid blocks
    vts_per_block = [len(re.findall(r'<\|VT_\d+\|>', b)) for b in valid_blocks]
    total_vts_in_blocks = sum(vts_per_block)

    # 3.1 Check for orphaned VT tokens (VTs not followed by a <content> tag)
    if total_vt_tags != total_vts_in_blocks:
        return False, "Format error: Orphaned VT tokens found (not paired with <content>)."

    # 3.2 Check for orphaned <content> tags (Tags not preceded by VT tokens)
    if total_content_tags != num_valid_blocks:
        return False, "Format error: Orphaned <content> tags found (not paired with VT tokens)."

    # 4. Intra-block Symmetry Check
    # Ensure every single block has the exact same number of VT tokens
    if len(set(vts_per_block)) > 1:
        return False, f"Inconsistent VT count per block: Blocks have varying VT counts {vts_per_block}."

    return True, "Strictly valid format."


def parse_visual_tokens_into_completion(processor: VisonTextProcessingClass, completion_ids, hidden_states, need_thinking_mask=None, image_prototype=None, image_grid_thw=None, dtype=torch.bfloat16, check_num:bool=True):
    """
    New format supported:
        <|VT_x|><|VT_x|>...<content>LABEL</content>
    """

    # hidden_states: [N, Layers, BS, 1, D]
    dim = hidden_states[0][-1].shape[-1]

    ret_completions = []
    ret_list = []
    ret_labels = []
    ret_contents = []
    ret_vts = []
    ret_vt_feats = []
    ret_has_objects = []

    # vision patch offset
    if image_grid_thw is not None:
        vision_patch_nums = torch.nn.functional.pad(
            (image_grid_thw.cumprod(-1)[:, -1] // 4).cumsum(-1),
            (1, 0),
            'constant',
            0
        )

    if need_thinking_mask is None:
        need_thinking_mask = torch.ones(len(completion_ids), dtype=torch.bool)

    for batch_idx, completion in enumerate(completion_ids):
        has_object = True
        sample_ret_list = []
        sample_ret_labels = []
        sample_ret_contents = []
        sample_ret_vts = []
        sample_ret_vt_feats = []
            
        completion_tokens = processor.batch_decode(completion, skip_special_tokens=True)
        completion_str = ''.join(completion_tokens)
        
        is_valid, reason = completion_format_check(completion_str, check_num=check_num)
        if not is_valid:
            has_object = False
            dummy_feat = torch.zeros(
                        (1, dim),
                        device=image_grid_thw.device,
                        dtype=hidden_states[0][0].dtype
                    )
            sample_ret_list.append(dummy_feat)
            sample_ret_contents.append("dummy")
            sample_ret_labels.append("dummy")
            sample_ret_vts.append("<|dummy|>")

            if image_prototype is not None:
                if image_prototype.shape[0] > 0:
                    dummy_proto = image_prototype[0:1] * 0.0
                else:
                    dummy_proto = torch.zeros(
                        (1, dim),
                        device=image_grid_thw.device,
                        dtype=hidden_states[0][0].dtype
                    )
                sample_ret_vt_feats.append(dummy_proto)
        
        elif is_valid:
            ret_completions.append(completion_str)

            vob_idx = 0
            without_thinking = not need_thinking_mask[batch_idx].item()

            while vob_idx < len(completion_tokens):

                tok = completion_tokens[vob_idx]

                # === EOS ===
                if processor.tokenizer.eos_token in tok or processor.tokenizer.pad_token in tok:
                    break

                # === only parse inside <answer> unless without_thinking ===
                if without_thinking:
                    # =====================================================
                    # label: ["LABEL"]
                    # =====================================================
                    if '["' in tok:
                        current_label = ""
                        while vob_idx < len(completion_tokens):
                            vob_idx += 1
                            t = completion_tokens[vob_idx]
                            if '"]' in t:
                                break
                            current_label += t
                            
                    # =====================================================
                    # VT block: <|VT_x|><content>LABEL</content>
                    # =====================================================
                    if is_visual_token(tok):

                        # 1. collect consecutive VT tokens
                        vt_hidden_states = []
                        vts_str = ""

                        while vob_idx < len(completion_tokens) and is_visual_token(completion_tokens[vob_idx]):
                            vt_hidden_states.append(
                                hidden_states[vob_idx][-1][batch_idx]
                            )
                            vts_str += completion_tokens[vob_idx]
                            vob_idx += 1

                        # 2. look ahead for <content>LABEL</content>
                        current_content = ""
                        label_start = False
                        

                        while vob_idx < len(completion_tokens):
                            t = completion_tokens[vob_idx]
                            vob_idx += 1
                            # <content>LABEL</content> in one token
                            if '<content>' in t:
                                label_start = True
                                continue
                                
                            if '</content>' in t and label_start:
                                label_start = False
                                break
                            
                            if label_start:
                                current_content += t
                                
                        # 3. save results
                        sample_ret_list.append(
                            torch.cat(vt_hidden_states, dim=0)
                        )
                        sample_ret_contents.append(current_content)
                        sample_ret_labels.append(current_label)
                        sample_ret_vts.append(vts_str)

                        if image_prototype is not None and image_grid_thw is not None:
                            vt_ids = processor(
                                text=vts_str,
                                return_tensors='pt'
                            )['input_ids'].to(image_grid_thw.device)[0]

                            vt_ids = (
                                vt_ids
                                + vision_patch_nums[batch_idx]
                                - processor.model_embed_token_size
                            )
                            vt_feats = image_prototype[vt_ids]
                            sample_ret_vt_feats.append(vt_feats)

                        continue

                vob_idx += 1

            if len(sample_ret_list) == 0:
                has_object = False
                dummy_feat = torch.zeros(
                            (1, dim),
                            device=image_grid_thw.device,
                            dtype=hidden_states[0][0].dtype
                        )
                sample_ret_list.append(dummy_feat)
                sample_ret_contents.append("dummy")
                sample_ret_labels.append("dummy")
                sample_ret_vts.append("<|dummy|>")

                if image_prototype is not None:
                    if image_prototype.shape[0] > 0:
                        dummy_proto = image_prototype[0:1] * 0.0
                    else:
                        dummy_proto = torch.zeros(
                            (1, dim),
                            device=image_grid_thw.device,
                            dtype=hidden_states[0][0].dtype
                        )
                    sample_ret_vt_feats.append(dummy_proto)

        ret_list.append(sample_ret_list)
        ret_contents.append(sample_ret_contents)
        ret_labels.append(sample_ret_labels)
        ret_vts.append(sample_ret_vts)
        ret_vt_feats.append(sample_ret_vt_feats)
        ret_has_objects.append(has_object)

    return ret_completions, ret_list, ret_contents, ret_labels, ret_vts, ret_vt_feats, ret_has_objects


if __name__ == "__main__":
    # Example usage
    test = 'There are 7 ["text"] <|VT_93|><|VT_93|><content>HONESTY</content>, <|VT_71|><|VT_93|><content>INTEGRIT</content>, <|VT_154|><|VT_93|><content>EST</content>, <|VT_176|><|VT_93|><content>190</content>, <|VT_93|><|VT_93|><content>RELIABILITY</content>, <|VT_92|><|VT_93|><content>R</content> and <|VT_103|><content>ATLANTIC</content> in this image.'
    is_valid, reason = completion_format_check(test)
    print(f"Is valid: {is_valid}, Reason: {reason}")