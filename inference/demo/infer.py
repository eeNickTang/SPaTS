from SPaTS import SPaTSForConditionalGeneration
from SPaTS import VisonTextProcessingClass, parse_visual_tokens_into_completion
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor
import os
import torch
import torch.distributed as dist
from PIL import Image
import cv2
import numpy as np
import re
import math
import colorsys
import random
import random
from pathlib import Path
import matplotlib.pyplot as plt
from SPaTS.utils.qwen3vl_monkey_patch import monkey_patch_qwen3_forward, monkey_patch_torch_load
monkey_patch_qwen3_forward()
monkey_patch_torch_load()

def visualize_vt_to_image_attention(
    prompt_completion_ids,
    img_token_id,
    prompt_length,
    attention_weights,
    image_grid_thw,
    vts,
    vt_contents,
    image_path,
    output_path,
    patch_size=14,
    spatial_merge_size=2,
    last_k_layers=2
):
    """
    Aggregate all VT attentions into a single saliency map.

    Args:
        vt_contents: List of recognized text contents corresponding to each VT
    """

    if attention_weights is None or len(attention_weights) == 0:
        print("[Warning] No attention weights available")
        return

    # ---------------------------
    # Grid computation
    # ---------------------------
    grid_t, grid_h, grid_w = image_grid_thw[0].tolist()

    merged_grid_h = grid_h // spatial_merge_size
    merged_grid_w = grid_w // spatial_merge_size
    num_image_tokens = merged_grid_h * merged_grid_w

    # ---------------------------
    # Load image
    # ---------------------------
    original_img = cv2.imread(image_path)
    original_img = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)
    img_h, img_w = original_img.shape[:2]

    # ---------------------------
    # Find VT token positions and match with contents
    # ---------------------------
    vt_info = []
    content_idx = 0
    for idx, vt in enumerate(vts):
        if re.findall(r'<\|VT_(\d+)\|>', vt):
            # Get corresponding content from vt_contents list
            if content_idx < len(vt_contents):
                content = vt_contents[content_idx]
                content_idx += 1
            else:
                content = f"Unknown_{idx}"
            vt_info.append((idx, content))

    if not vt_info:
        print("[Warning] No VT tokens found")
        return

    print(f"[Debug] Found {len(vt_info)} VT tokens with contents: {[c for _, c in vt_info]}")

    image_mask_full = prompt_completion_ids[0] == img_token_id

    # ---------------------------
    # Aggregate attention from all VTs
    # ---------------------------
    aggregated_map = None

    for vt_idx, vt_content in vt_info:

        step_idx = 1 + vt_idx  # decode step

        if step_idx >= len(attention_weights):
            continue

        step_attention = attention_weights[step_idx]
        if step_attention is None:
            continue

        num_layers = len(step_attention)
        selected_layers = range(max(0, num_layers - last_k_layers), num_layers)

        vt_rollout_map = None

        # ---------------------------
        # Layer Rollout for this VT
        # ---------------------------
        for layer_idx in selected_layers:
            layer_attn = step_attention[layer_idx]
            if layer_attn is None:
                continue

            # shape: (B, H, 1, T)
            attn = layer_attn[0]              # (H, 1, T)
            attn = attn.mean(dim=0)           # head average → (1, T)
            attn = attn.squeeze(0)            # (T,)

            total_tokens = attn.shape[0]
            image_mask = image_mask_full[:total_tokens]
            img_attn = attn[image_mask]

            if img_attn.numel() != num_image_tokens:
                continue

            attn_map = img_attn.reshape(merged_grid_h, merged_grid_w)

            # ReLU
            attn_map = torch.relu(attn_map)

            # Normalize per-layer
            attn_map = (attn_map - attn_map.min()) / (
                attn_map.max() - attn_map.min() + 1e-6
            )

            attn_map = attn_map.float().cpu().numpy()

            if vt_rollout_map is None:
                vt_rollout_map = attn_map
            else:
                vt_rollout_map = vt_rollout_map * attn_map

        if vt_rollout_map is None:
            continue

        # Aggregate: sum all VT attentions
        if aggregated_map is None:
            aggregated_map = vt_rollout_map
        else:
            aggregated_map = aggregated_map + vt_rollout_map

    if aggregated_map is None:
        print("[Warning] No valid attention data")
        return

    # Final normalization
    aggregated_map = (aggregated_map - aggregated_map.min()) / (
        aggregated_map.max() - aggregated_map.min() + 1e-6
    )

    # Resize to image resolution
    attn_resized = cv2.resize(
        aggregated_map, (img_w, img_h), interpolation=cv2.INTER_CUBIC
    )

    # Smooth (cleaner for paper)
    attn_resized = cv2.GaussianBlur(attn_resized, (15, 15), 0)

    # ---------------------------
    # Plot single aggregated map
    # ---------------------------
    fig, ax = plt.subplots(1, 1, figsize=(10, 10))

    im = ax.imshow(
        attn_resized,
        cmap='jet',  # More salient colormap
        alpha=0.65
    )

    ax.imshow(original_img, alpha=0.35)
    ax.axis('off')

    # Remove all margins and white borders
    plt.savefig(output_path, dpi=300, bbox_inches='tight', pad_inches=0)
    plt.close()

    print(f"[Info] Saved aggregated visualization to {output_path}")


def smart_resize(
    height: int, width: int, factor: int = 28, min_pixels: int = 56 * 56, max_pixels: int = 14 * 14 * 4 * 1280
):
    """Rescales the image so that the following conditions are met:

    1. Both dimensions (height and width) are divisible by 'factor'.

    2. The total number of pixels is within the range ['min_pixels', 'max_pixels'].

    3. The aspect ratio of the image is maintained as closely as possible.

    """
    if max(height, width) / min(height, width) > 200:
        raise ValueError(
            f"absolute aspect ratio must be smaller than 200, got {max(height, width) / min(height, width)}"
        )
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar

if __name__ == "__main__":
    import argparse
    from datetime import datetime

    parser = argparse.ArgumentParser(description="SPaTS single-image demo")
    parser.add_argument(
        "--model_path",
        default=os.environ.get("MODEL_PATH", "checkpoints/SPaTS-4B-GRPO"),
        help="Path to a trained SPaTS checkpoint",
    )
    parser.add_argument(
        "--image_path",
        default="data/SPaTS/spot/CTW1500/test/images/1090.jpg",
        help="Path to an input image",
    )
    parser.add_argument(
        "--output_dir",
        default=None,
        help="Directory for visualizations (default: output/demo/SPaTS/<timestamp>)",
    )
    args = parser.parse_args()

    MODEL_PATH = args.model_path
    TEST_IMG_PATH = args.image_path
    TIME_STAMP = datetime.now().strftime("%Y%m%d-%H%M%S")
    OUTPUT_DIR = args.output_dir or f"output/demo/SPaTS/{TIME_STAMP}"
    
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_dir = Path(OUTPUT_DIR)


    model = SPaTSForConditionalGeneration.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.bfloat16,
        attn_implementation="eager",
        device_map={"": 0},
    )

    processor = AutoProcessor.from_pretrained(
        MODEL_PATH
    )
    processor = VisonTextProcessingClass(processor, model.config.vision_config.spatial_merge_size)
    processor.prepare(model.language_model.embed_tokens.weight.shape[0])
    
    patch_size = model.config.vision_config.patch_size

    prompt = """Please carefully check the image and detect the following objects: [\"text\"]."""

    # Referring Image Captioning Prompt
    # prompt = "Please describe this image."

    message = [[
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": TEST_IMG_PATH
                },
                {
                    "type": "text",
                    "text": prompt
                }
            ]
        }
    ]]
               

    texts = processor.apply_chat_template(message, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(message, image_patch_size=patch_size)
    
    # image_inputs = []
    # video_inputs = []
    # for msg in message:
    #     imgs, vids = process_vision_info(msg)
    #     if imgs and isinstance(imgs, list):
    #         image_inputs.append(imgs[0])
    #     if vids and isinstance(vids, list):
    #         video_inputs.append(vids[0])
    
    # if not image_inputs:
    #     image_inputs = None
    # if not video_inputs:
    #     video_inputs = None
    
    # Inference Tip: As COCO training images typically have a maximum side length of 640 (~644 = 2*patch_size * 23) pixels, 
    # the visual reference tokens in PaDT MLLM remain unaffected, but the decoder may be sensitive to larger scales. 
    # We suggest resizing inputs to a maximum side length of 644 pixels for optimal inference results.
    
    MAX_SIDE = 644
    new_image_inputs = []
    for image in image_inputs:
        im_w, im_h = image.size
        scale = MAX_SIDE / max(im_w, im_h)
        new_w, new_h = int(im_w * scale), int(im_h * scale)
        new_image_inputs.append(image.resize((new_w, new_h), Image.Resampling.LANCZOS))
    image_inputs = new_image_inputs

    prompt_inputs = processor(
        text=texts,
        images=image_inputs,
        padding=True,
        padding_side="left",
        return_tensors="pt",
        add_special_tokens=False
    ).to("cuda:0")

    with torch.inference_mode():
        # !important
        prompt_inputs["input_ids"] = processor.assign_to_global_vt_id(prompt_inputs["input_ids"], prompt_inputs['image_grid_thw'])
        generate_returned_result = model.generate(**prompt_inputs, use_cache=True, max_new_tokens=1024, do_sample=True,
                                        output_hidden_states=True, return_dict_in_generate=True, output_logits=True,
                                        output_attentions=True)
        # !important
        prompt_completion_ids = processor.assign_to_local_vt_id(generate_returned_result['sequences'], prompt_inputs['image_grid_thw'])

        prompt_length = prompt_inputs["input_ids"].size(1)
        completion_ids = prompt_completion_ids[:, prompt_length:]

        # extract Visual Reference Tokens within the sequence and their corresponding hidden features
        completions, text_feats, contents, labels, vts, vt_feats, has_objects = parse_visual_tokens_into_completion(processor, completion_ids, generate_returned_result['hidden_states'], torch.Tensor([False]), generate_returned_result.past_image_embeds, prompt_inputs['image_grid_thw'])

        with open(output_dir / "completion.txt", 'w') as f:
            f.write('Img: ' + TEST_IMG_PATH + '\n')
            f.write('Prompt: ' + texts[0] + '\n')
            f.write('Completion: ' + completions[0] + '\n')
        
        low_res_image_embeds = generate_returned_result.past_image_embeds
        high_res_image_embeds = generate_returned_result.past_high_res_image_embeds
        visual_pe = generate_returned_result.past_visual_pe

        # Visualize VT token attention to image tokens
        if generate_returned_result.attentions is not None and len(generate_returned_result.attentions) > 0:
            print(f"[Info] Generating VT attention visualization...")

            # Flatten vts list to get individual VT tokens
            flat_vts = sum(vts, [])
            flat_contents = sum(contents, [])  # Also flatten contents

            visualize_vt_to_image_attention(
                prompt_completion_ids=prompt_completion_ids,
                img_token_id=processor.tokenizer.convert_tokens_to_ids("<|image_pad|>"),
                prompt_length=prompt_length,
                attention_weights=generate_returned_result.attentions,
                image_grid_thw=prompt_inputs['image_grid_thw'],
                vts=flat_vts,
                vt_contents=flat_contents,  # Pass the flattened recognized text contents
                image_path=TEST_IMG_PATH,
                output_path=str(output_dir / 'vt_attention.png'),
                patch_size=patch_size,
                spatial_merge_size=model.config.vision_config.spatial_merge_size
            )

        # decode the visual task output
        decoded_list = model.vl_decode(text_feats, vt_feats, low_res_image_embeds, high_res_image_embeds, prompt_inputs['image_grid_thw'], visual_pe)
        
        decoded_list.rm_dummy(has_objects, device=model.device)
        
        pred_boxes = decoded_list['pred_boxes']
        pred_scores = decoded_list['pred_scores'].sigmoid()*2 - 1.
        pred_contents = sum(contents, [])
        pred_vts = sum(vts, [])
        pred_points = decoded_list['pred_points']
        pred_beziers = decoded_list['pred_beziers']
        box_2_sample_idx = decoded_list['sample_idx']

    # draw figure
    image = cv2.imread(TEST_IMG_PATH)
    im_h, im_w = image.shape[:2]

    MAX_SIDE = 644
    scale = MAX_SIDE / max(im_w, im_h)
    im_w, im_h = int(im_w * scale), int(im_h * scale)
    image = cv2.resize(image, (im_w, im_h))

    resized_h, resized_w = smart_resize(im_h, im_w, factor=2*patch_size)
    patch_h, patch_w = resized_h // (2*patch_size), resized_w // (2*patch_size)

    # Optimization: resize once and reuse
    image_resized = cv2.resize(image, (resized_w, resized_h))
    vt_seg = np.zeros_like(image_resized)
    image_all = image_resized.copy()
    image_point = image_resized.copy()
    image_bbox = image_resized.copy()
    image_bezier = image_resized.copy()

    # Store object data for individual visualization
    objects_data = []
    # Store text labels for drawing later (to avoid overlap)
    text_labels = []

    num_objects = len(pred_boxes)

    # Generate a random starting hue offset for this run
    hue_offset = random.random()  # Random value in [0, 1)

    for idx, (box, score, content, sample_idx, vt, point, bezier) in enumerate(zip(pred_boxes, pred_scores, pred_contents, box_2_sample_idx, pred_vts, pred_points, pred_beziers)):
        # Generate vivid colors using HSV with golden ratio spacing
        golden_ratio = 0.618034
        hue = (hue_offset + idx * golden_ratio) % 1.0
        saturation = 1.0  # Maximum saturation
        value = 1.0       # Maximum brightness
        rgb = colorsys.hsv_to_rgb(hue, saturation, value)
        obj_color = (int(rgb[2] * 255), int(rgb[1] * 255), int(rgb[0] * 255))  # BGR for OpenCV

        # Store data for later individual visualization
        objects_data.append({
            'idx': idx,
            'box': box,
            'score': score,
            'content': content,
            'vt': vt,
            'point': point,
            'bezier': bezier,
            'color': obj_color,
        })

        ## box
        # predbox: [cx, cy, w, h] -> [x, y, w, h], value: [0, 1]
        eval_box = (max(box[0].item() - box[2].item() / 2, 0), max(box[1].item() - box[3].item() / 2, 0), min(box[2].item(), 1), min(box[3].item(), 1))
        # scale 0~1 to 0~H/W
        eval_box = (round(eval_box[0] * resized_w), round(eval_box[1] * resized_h), round(eval_box[2] * resized_w), round(eval_box[3] * resized_h))

        # Draw bbox with white outline and colored line
        cv2.rectangle(image_all, (eval_box[0], eval_box[1]), (eval_box[0] + eval_box[2], eval_box[1] + eval_box[3]), (255, 255, 255), 6)
        cv2.rectangle(image_all, (eval_box[0], eval_box[1]), (eval_box[0] + eval_box[2], eval_box[1] + eval_box[3]), obj_color, 4)
        cv2.rectangle(image_bbox, (eval_box[0], eval_box[1]), (eval_box[0] + eval_box[2], eval_box[1] + eval_box[3]), (255, 255, 255), 6)
        cv2.rectangle(image_bbox, (eval_box[0], eval_box[1]), (eval_box[0] + eval_box[2], eval_box[1] + eval_box[3]), obj_color, 4)

        ## point - use object color
        point_x, point_y = point[0].item(), point[1].item()
        point_x, point_y = round(point_x * resized_w), round(point_y * resized_h)

        # Draw point with white outline
        cv2.circle(image_all, (point_x, point_y), 8, (255, 255, 255), 2)
        cv2.circle(image_all, (point_x, point_y), 8, obj_color, -1)
        cv2.circle(image_point, (point_x, point_y), 8, (255, 255, 255), 2)
        cv2.circle(image_point, (point_x, point_y), 8, obj_color, -1)

        ## bezier - use object color
        # Format: [8, 2] where [:4] = upper curve control points, [4:] = lower curve control points
        bezier_pts = bezier.float().cpu().numpy().reshape(8, 2)
        bezier_pts[:, 0] *= resized_w
        bezier_pts[:, 1] *= resized_h

        # Draw bezier curves properly using the same logic as data processing
        upper_pts = bezier_pts[:4]  # Upper curve control points
        lower_pts = bezier_pts[4:][::-1]  # Lower curve control points

        # Sample points along the bezier curves for smooth drawing
        try:
            import bezier as bezier_lib
            # Sample upper curve
            upper_curve = bezier_lib.Curve.from_nodes(upper_pts.T)
            upper_sampled = upper_curve.evaluate_multi(np.linspace(0, 1, 20)).T.astype(np.int32)

            # Sample lower curve
            lower_curve = bezier_lib.Curve.from_nodes(lower_pts.T)
            lower_sampled = lower_curve.evaluate_multi(np.linspace(0, 1, 20)).T.astype(np.int32)

            # Draw smooth curves with white outline
            cv2.polylines(image_all, [upper_sampled], False, (255, 255, 255), 6)
            cv2.polylines(image_all, [lower_sampled], False, (255, 255, 255), 6)
            cv2.polylines(image_all, [upper_sampled], False, obj_color, 4)
            cv2.polylines(image_all, [lower_sampled], False, obj_color, 4)
            cv2.polylines(image_bezier, [upper_sampled], False, (255, 255, 255), 6)
            cv2.polylines(image_bezier, [lower_sampled], False, (255, 255, 255), 6)
            cv2.polylines(image_bezier, [upper_sampled], False, obj_color, 4)
            cv2.polylines(image_bezier, [lower_sampled], False, obj_color, 4)
        except (ImportError, Exception):
            # Fallback: draw simple polylines if bezier library not available
            bezier_pts_int = bezier_pts.astype(np.int32)
            cv2.polylines(image_all, [bezier_pts_int[:4]], False, (255, 255, 255), 6)
            cv2.polylines(image_all, [bezier_pts_int[:4]], False, obj_color, 4)
            cv2.polylines(image_all, [bezier_pts_int[4:]], False, (255, 255, 255), 6)
            cv2.polylines(image_all, [bezier_pts_int[4:]], False, obj_color, 4)
            cv2.polylines(image_bezier, [bezier_pts_int[:4]], False, (255, 255, 255), 6)
            cv2.polylines(image_bezier, [bezier_pts_int[:4]], False, obj_color, 4)
            cv2.polylines(image_bezier, [bezier_pts_int[4:]], False, (255, 255, 255), 6)
            cv2.polylines(image_bezier, [bezier_pts_int[4:]], False, obj_color, 4)

        ## VT - use object color
        vt_idxs = re.findall(r'<\|VT_(\d+)\|>', vt)
        for vt_idx in vt_idxs:
            vt_x, vt_y = int(vt_idx) % patch_w, int(vt_idx) // patch_w
            vt_seg[int(vt_y * 2*patch_size): int((vt_y + 1) * 2*patch_size), int(vt_x * 2*patch_size): int((vt_x + 1) * 2*patch_size), :] = obj_color

            # Store text label info for later drawing (to avoid overlap)
            patch_pixel_size = 2 * patch_size
            text_x = int(vt_x * patch_pixel_size) + 2
            text_y = int(vt_y * patch_pixel_size) - 8  # Above the patch
            text_labels.append({
                'text': content,
                'x': text_x,
                'y': text_y,
                'vt_x': vt_x,
                'vt_y': vt_y,
            })

    # Draw text labels with overlap avoidance
    if text_labels:
        font = cv2.FONT_HERSHEY_DUPLEX
        font_scale = 0.8
        thickness = 2

        # Sort by Y position (top to bottom)
        text_labels.sort(key=lambda t: t['y'])

        # Calculate text size for each label
        for label in text_labels:
            (text_w, text_h), _ = cv2.getTextSize(label['text'], font, font_scale, thickness)
            label['text_w'] = text_w
            label['text_h'] = text_h

        # Adjust positions to avoid overlap
        for i in range(len(text_labels)):
            current = text_labels[i]
            # Check overlap with previous labels
            for j in range(i):
                prev = text_labels[j]
                # Check if current text overlaps with previous text
                if (abs(current['y'] - prev['y']) < current['text_h'] + 5 and
                    abs(current['x'] - prev['x']) < max(current['text_w'], prev['text_w']) + 10):
                    # Overlap detected, move current text down
                    current['y'] = prev['y'] + prev['text_h'] + 8

        # Draw all text labels
        for label in text_labels:
            # Clamp text position within image bounds
            text_x = max(5, min(label['x'], resized_w - label['text_w'] - 5))
            text_y = max(label['text_h'] + 5, min(label['y'], resized_h - 5))
            cv2.putText(vt_seg, label['text'], (text_x, text_y), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)

    # Save global visualizations
    cv2.imwrite(str(output_dir / 'pred_point.png'), image_point)
    cv2.imwrite(str(output_dir / 'pred_box.png'), image_bbox)
    cv2.imwrite(str(output_dir / 'pred_bezier.png'), image_bezier)

    # Create mask where VT regions are non-zero
    vt_mask = np.any(vt_seg != 0, axis=-1)
    # Blend only in VT regions
    vt_seg_blended =  (vt_seg * 0.7 + image_resized * 0.3).astype(np.uint8)
    cv2.imwrite(str(output_dir / 'vt_seg.png'), vt_seg_blended)
    cv2.imwrite(str(output_dir / 'pred_all.png'), image_all)

    # =====================================================================
    # Generate individual visualization for each object
    # =====================================================================
    split_dir = output_dir / 'split'
    os.makedirs(split_dir, exist_ok=True)

    # =====================================================================
    # Save VT patch images
    # =====================================================================
    patch_dir = output_dir / 'patch'
    os.makedirs(patch_dir, exist_ok=True)

    # Get unique VT IDs from all objects
    all_vt_ids = set()
    for obj_data in objects_data:
        vt = obj_data['vt']
        vt_idxs = re.findall(r'<\|VT_(\d+)\|>', vt)
        all_vt_ids.update(vt_idxs)

    # Extract and save each VT patch
    for vt_id in sorted(all_vt_ids, key=lambda x: int(x)):
        vt_idx = int(vt_id)
        vt_x, vt_y = vt_idx % patch_w, vt_idx // patch_w

        # Calculate patch coordinates in resized image
        patch_pixel_size = 2 * patch_size
        x1 = int(vt_x * patch_pixel_size)
        y1 = int(vt_y * patch_pixel_size)
        x2 = x1 + patch_pixel_size
        y2 = y1 + patch_pixel_size

        # Ensure coordinates are within image bounds
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(resized_w, x2), min(resized_h, y2)

        # Extract patch
        patch_img = image_resized[y1:y2, x1:x2].copy()

        # Save patch
        patch_path = patch_dir / f'vt_{vt_id}.png'
        cv2.imwrite(str(patch_path), patch_img)

    print(f"[Info] Saved {len(all_vt_ids)} VT patches to {patch_dir}")

    for obj_data in objects_data:
        idx = obj_data['idx']
        box = obj_data['box']
        content = obj_data['content']
        vt = obj_data['vt']
        point = obj_data['point']
        bezier = obj_data['bezier']
        obj_color = obj_data['color']

        # Extract VT ID for filename
        vt_id = 'N/A'
        vt_match = re.search(r'<\|VT_(\d+)\|>', vt)
        if vt_match:
            vt_id = vt_match.group(1)

        # Create folder for this object
        safe_text = content.replace(' ', '_').replace('/', '_').replace('\\', '_')[:20]
        folder_name = f"obj_{idx:03d}_{safe_text}_VT{vt_id}"
        obj_folder = split_dir / folder_name
        os.makedirs(obj_folder, exist_ok=True)

        # Convert box format: [cx, cy, w, h] -> [x, y, w, h]
        eval_box = (
            max(box[0].item() - box[2].item() / 2, 0),
            max(box[1].item() - box[3].item() / 2, 0),
            min(box[2].item(), 1),
            min(box[3].item(), 1)
        )
        # Scale to image size
        eval_box = (
            round(eval_box[0] * resized_w),
            round(eval_box[1] * resized_h),
            round(eval_box[2] * resized_w),
            round(eval_box[3] * resized_h)
        )

        # Get coordinates for point
        point_x, point_y = point[0].item(), point[1].item()
        point_x, point_y = round(point_x * resized_w), round(point_y * resized_h)

        # Get bezier curves
        bezier_pts = bezier.float().cpu().numpy().reshape(8, 2)
        bezier_pts[:, 0] *= resized_w
        bezier_pts[:, 1] *= resized_h
        upper_pts = bezier_pts[:4]
        lower_pts = bezier_pts[4:][::-1]

        # Prepare bezier sampled points
        try:
            import bezier as bezier_lib
            upper_curve = bezier_lib.Curve.from_nodes(upper_pts.T)
            upper_sampled = upper_curve.evaluate_multi(np.linspace(0, 1, 20)).T.astype(np.int32)
            lower_curve = bezier_lib.Curve.from_nodes(lower_pts.T)
            lower_sampled = lower_curve.evaluate_multi(np.linspace(0, 1, 20)).T.astype(np.int32)
            bezier_success = True
        except (ImportError, Exception):
            bezier_pts_int = bezier_pts.astype(np.int32)
            bezier_success = False

        # ------------------------------------------------------------
        # 1. Point visualization (ONLY point)
        # ------------------------------------------------------------
        obj_point = image_resized.copy()
        cv2.circle(obj_point, (point_x, point_y), 10, (255, 255, 255), 3)
        cv2.circle(obj_point, (point_x, point_y), 10, obj_color, -1)
        cv2.imwrite(str(obj_folder / 'point.png'), obj_point)

        # ------------------------------------------------------------
        # 2. Bbox visualization (ONLY bbox)
        # ------------------------------------------------------------
        obj_bbox = image_resized.copy()
        cv2.rectangle(obj_bbox, (eval_box[0], eval_box[1]), (eval_box[0] + eval_box[2], eval_box[1] + eval_box[3]), (255, 255, 255), 7)
        cv2.rectangle(obj_bbox, (eval_box[0], eval_box[1]), (eval_box[0] + eval_box[2], eval_box[1] + eval_box[3]), obj_color, 5)
        cv2.imwrite(str(obj_folder / 'bbox.png'), obj_bbox)

        # ------------------------------------------------------------
        # 3. Bezier visualization (ONLY bezier curves)
        # ------------------------------------------------------------
        obj_bezier = image_resized.copy()
        if bezier_success:
            cv2.polylines(obj_bezier, [upper_sampled], False, (255, 255, 255), 7)
            cv2.polylines(obj_bezier, [lower_sampled], False, (255, 255, 255), 7)
            cv2.polylines(obj_bezier, [upper_sampled], False, obj_color, 5)
            cv2.polylines(obj_bezier, [lower_sampled], False, obj_color, 5)
        else:
            cv2.polylines(obj_bezier, [bezier_pts_int[:4]], False, (255, 255, 255), 7)
            cv2.polylines(obj_bezier, [bezier_pts_int[:4]], False, obj_color, 5)
            cv2.polylines(obj_bezier, [bezier_pts_int[4:]], False, (255, 255, 255), 7)
            cv2.polylines(obj_bezier, [bezier_pts_int[4:]], False, obj_color, 5)
        cv2.imwrite(str(obj_folder / 'bezier.png'), obj_bezier)

        # ------------------------------------------------------------
        # 4. VT visualization (ONLY VT patch)
        # ------------------------------------------------------------
        obj_vt = np.zeros_like(image_resized)
        vt_idxs = re.findall(r'<\|VT_(\d+)\|>', vt)
        for vt_idx in vt_idxs:
            vt_x, vt_y = int(vt_idx) % patch_w, int(vt_idx) // patch_w
            obj_vt[int(vt_y * 2*patch_size): int((vt_y + 1) * 2*patch_size),
                   int(vt_x * 2*patch_size): int((vt_x + 1) * 2*patch_size), :] = obj_color
            # Clamp text position within image bounds to avoid overflow
            patch_pixel_size = 2 * patch_size
            text_x = min(vt_x * patch_pixel_size + 2, resized_w - 20)
            text_y = min(vt_y * patch_pixel_size + 16, resized_h - 5)
            cv2.putText(obj_vt, '%s' % (vt_idx), (text_x, text_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

        # Blend VT with original image
        obj_vt_blended = (obj_vt * 0.7 + image_resized * 0.3).astype(np.uint8)
        cv2.imwrite(str(obj_folder / 'vt.png'), obj_vt_blended)

        # ------------------------------------------------------------
        # 5. All visualization (bbox + point + bezier combined, no label)
        # ------------------------------------------------------------
        obj_all = image_resized.copy()

        # Draw bbox
        cv2.rectangle(obj_all, (eval_box[0], eval_box[1]), (eval_box[0] + eval_box[2], eval_box[1] + eval_box[3]), (255, 255, 255), 7)
        cv2.rectangle(obj_all, (eval_box[0], eval_box[1]), (eval_box[0] + eval_box[2], eval_box[1] + eval_box[3]), obj_color, 5)

        # Draw point
        cv2.circle(obj_all, (point_x, point_y), 10, (255, 255, 255), 3)
        cv2.circle(obj_all, (point_x, point_y), 10, obj_color, -1)

        # Draw bezier
        if bezier_success:
            cv2.polylines(obj_all, [upper_sampled], False, (255, 255, 255), 7)
            cv2.polylines(obj_all, [lower_sampled], False, (255, 255, 255), 7)
            cv2.polylines(obj_all, [upper_sampled], False, obj_color, 5)
            cv2.polylines(obj_all, [lower_sampled], False, obj_color, 5)
        else:
            cv2.polylines(obj_all, [bezier_pts_int[:4]], False, (255, 255, 255), 7)
            cv2.polylines(obj_all, [bezier_pts_int[:4]], False, obj_color, 5)
            cv2.polylines(obj_all, [bezier_pts_int[4:]], False, (255, 255, 255), 7)
            cv2.polylines(obj_all, [bezier_pts_int[4:]], False, obj_color, 5)

        cv2.imwrite(str(obj_folder / 'all.png'), obj_all)

    print(f"[Info] Generated {len(objects_data)} object folders with visualizations in {split_dir}")