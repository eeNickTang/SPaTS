"""
Inference script for SPaTS when you already have the completion text.
This script skips generation and only performs forward pass to get visualization results.
"""
from SPaTS import SPaTSForConditionalGeneration
from SPaTS import VisonTextProcessingClass, parse_visual_tokens_into_completion
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor
import os
import torch
from PIL import Image
import cv2
import numpy as np
import re
import math
import colorsys
import random
from pathlib import Path
from datetime import datetime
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
    """
    if attention_weights is None or len(attention_weights) == 0:
        print("[Warning] No attention weights available")
        return

    # Grid computation
    grid_t, grid_h, grid_w = image_grid_thw[0].tolist()
    merged_grid_h = grid_h // spatial_merge_size
    merged_grid_w = grid_w // spatial_merge_size
    num_image_tokens = merged_grid_h * merged_grid_w

    # Load image
    original_img = cv2.imread(image_path)
    original_img = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)
    img_h, img_w = original_img.shape[:2]

    # Find VT token positions and match with contents
    vt_info = []
    content_idx = 0
    for idx, vt in enumerate(vts):
        if re.findall(r'<\|VT_(\d+)\|>', vt):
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

    # Aggregate attention from all VTs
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

        # Layer Rollout for this VT
        for layer_idx in selected_layers:
            layer_attn = step_attention[layer_idx]
            if layer_attn is None:
                continue

            attn = layer_attn[0]              # (H, 1, T)
            attn = attn.mean(dim=0)           # head average -> (1, T)
            attn = attn.squeeze(0)            # (T,)

            total_tokens = attn.shape[0]
            image_mask = image_mask_full[:total_tokens]
            img_attn = attn[image_mask]

            if img_attn.numel() != num_image_tokens:
                continue

            attn_map = img_attn.reshape(merged_grid_h, merged_grid_w)
            attn_map = torch.relu(attn_map)
            attn_map = (attn_map - attn_map.min()) / (attn_map.max() - attn_map.min() + 1e-6)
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

    # Smooth
    attn_resized = cv2.GaussianBlur(attn_resized, (15, 15), 0)

    # Plot single aggregated map
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 1, figsize=(10, 10))

    im = ax.imshow(
        attn_resized,
        cmap='jet',
        alpha=0.65
    )

    ax.imshow(original_img, alpha=0.35)
    ax.axis('off')

    plt.savefig(output_path, dpi=300, bbox_inches='tight', pad_inches=0)
    plt.close()

    print(f"[Info] Saved aggregated visualization to {output_path}")


def smart_resize(height: int, width: int, factor: int = 28, min_pixels: int = 56 * 56, max_pixels: int = 14 * 14 * 4 * 1280):
    """Rescales the image so dimensions are divisible by factor and within pixel range."""
    if max(height, width) / min(height, width) > 200:
        raise ValueError(f"absolute aspect ratio must be smaller than 200")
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


def forward_with_completion(
    model,
    processor,
    image_path,
    prompt,
    completion_text,
    output_dir,
    MAX_SIDE=644,
    visualize_attention=True
):
    """
    Run forward pass with given completion text to get visualization results.

    Args:
        model: SPaTS model
        processor: VisonTextProcessingClass processor
        image_path: Path to input image
        prompt: Prompt text
        completion_text: Pre-generated completion text (e.g., '3 ["text"] <|VT_1|><content>TEXT1</content>, ...')
        output_dir: Directory to save outputs
        MAX_SIDE: Maximum side length for image resizing
        visualize_attention: Whether to generate attention visualization
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    patch_size = model.config.vision_config.patch_size

    # Prepare image
    image = Image.open(image_path).convert('RGB')
    im_w, im_h = image.size
    scale = MAX_SIDE / max(im_w, im_h)
    new_w, new_h = int(im_w * scale), int(im_h * scale)
    image = image.resize((new_w, new_h), Image.Resampling.LANCZOS)

    # Prepare message
    message = [[{
        "role": "user",
        "content": [
            {"type": "image", "image": image_path},
            {"type": "text", "text": prompt}
        ]
    }]]

    # Process inputs
    texts = processor.apply_chat_template(message, tokenize=False, add_generation_prompt=True)
    image_inputs, _ = process_vision_info(message, image_patch_size=patch_size)

    # Resize image inputs
    new_image_inputs = []
    for img in image_inputs:
        im_w, im_h = img.size
        scale = MAX_SIDE / max(im_w, im_h)
        new_w, new_h = int(im_w * scale), int(im_h * scale)
        new_image_inputs.append(img.resize((new_w, new_h), Image.Resampling.LANCZOS))
    image_inputs = new_image_inputs

    # Prepare prompt inputs
    prompt_inputs = processor(
        text=texts,
        images=image_inputs,
        padding=True,
        padding_side="left",
        return_tensors="pt",
        add_special_tokens=False
    ).to("cuda:0")

    with torch.inference_mode():
        # !important: assign global VT IDs
        prompt_inputs["input_ids"] = processor.assign_to_global_vt_id(
            prompt_inputs["input_ids"], prompt_inputs['image_grid_thw']
        )

        # Tokenize completion text
        completion_inputs = processor(
            text=[completion_text],
            return_tensors="pt",
            add_special_tokens=False
        ).to("cuda:0")

        completion_ids = completion_inputs["input_ids"]

        # Concatenate prompt and completion
        prompt_completion_ids = torch.cat([prompt_inputs["input_ids"], completion_ids], dim=1)
        prompt_length = prompt_inputs["input_ids"].size(1)

        # !important: assign local VT IDs
        prompt_completion_ids = processor.assign_to_local_vt_id(
            prompt_completion_ids, prompt_inputs['image_grid_thw']
        )

        # Forward pass with output_hidden_states and output_attentions
        outputs = model.forward_main(
            input_ids=prompt_completion_ids,
            pixel_values=prompt_inputs.get('pixel_values'),
            image_grid_thw=prompt_inputs.get('image_grid_thw'),
            attention_mask=prompt_inputs.get('attention_mask'),
            output_hidden_states=True,
            output_attentions=visualize_attention,
            return_dict=True
        )

        # Extract completion hidden states (only completion part)
        completion_hidden_states = [
            layer_hidden[:, prompt_length:, :]
            for layer_hidden in outputs.hidden_states
        ]

        # Extract image embeddings for decode
        low_res_image_embeds = outputs.past_image_embeds
        high_res_image_embeds = outputs.past_high_res_image_embeds
        visual_pe = outputs.past_visual_pe

        # Parse VT tokens and features
        completions, text_feats, contents, labels, vts, vt_feats, has_objects = parse_visual_tokens_into_completion(
            processor,
            completion_ids,
            completion_hidden_states,
            torch.Tensor([False]),
            low_res_image_embeds,
            prompt_inputs['image_grid_thw']
        )

        # Save completion text
        with open(output_dir / "completion.txt", 'w') as f:
            f.write('Prompt: ' + texts[0] + '\n')
            f.write('Completion: ' + completions[0] + '\n')

        # Visualize attention if requested
        if visualize_attention and hasattr(outputs, 'attentions') and outputs.attentions is not None:
            print(f"[Info] Generating VT attention visualization...")

            flat_vts = sum(vts, [])
            flat_contents = sum(contents, [])

            visualize_vt_to_image_attention(
                prompt_completion_ids=prompt_completion_ids,
                img_token_id=processor.tokenizer.convert_tokens_to_ids("<|image_pad|>"),
                prompt_length=prompt_length,
                attention_weights=outputs.attentions,
                image_grid_thw=prompt_inputs['image_grid_thw'],
                vts=flat_vts,
                vt_contents=flat_contents,
                image_path=image_path,
                output_path=str(output_dir / 'vt_attention.png'),
                patch_size=patch_size,
                spatial_merge_size=model.config.vision_config.spatial_merge_size
            )

        # Decode visual task output
        decoded_list = model.vl_decode(
            text_feats, vt_feats,
            low_res_image_embeds, high_res_image_embeds,
            prompt_inputs['image_grid_thw'], visual_pe
        )

        decoded_list.rm_dummy(has_objects, device=model.device)

        pred_boxes = decoded_list['pred_boxes']
        pred_scores = decoded_list['pred_scores'].sigmoid() * 2 - 1.
        pred_contents = sum(contents, [])
        pred_vts = sum(vts, [])
        pred_points = decoded_list['pred_points']
        pred_beziers = decoded_list['pred_beziers']
        box_2_sample_idx = decoded_list['sample_idx']

    # Draw visualizations
    draw_visualizations(
        image_path, output_dir, pred_boxes, pred_scores, pred_contents,
        pred_vts, pred_points, pred_beziers, patch_size
    )

    return {
        'pred_boxes': pred_boxes,
        'pred_scores': pred_scores,
        'pred_contents': pred_contents,
        'pred_vts': pred_vts,
        'pred_points': pred_points,
        'pred_beziers': pred_beziers,
    }


def draw_visualizations(
    image_path, output_dir, pred_boxes, pred_scores, pred_contents,
    pred_vts, pred_points, pred_beziers, patch_size
):
    """Draw and save visualization images."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    image = cv2.imread(image_path)
    im_h, im_w = image.shape[:2]

    MAX_SIDE = 644
    scale = MAX_SIDE / max(im_w, im_h)
    im_w, im_h = int(im_w * scale), int(im_h * scale)
    image = cv2.resize(image, (im_w, im_h))

    resized_h, resized_w = smart_resize(im_h, im_w, factor=2*patch_size)
    patch_h, patch_w = resized_h // (2*patch_size), resized_w // (2*patch_size)

    image_resized = cv2.resize(image, (resized_w, resized_h))
    vt_seg = np.zeros_like(image_resized)
    image_all = image_resized.copy()
    image_point = image_resized.copy()
    image_bbox = image_resized.copy()
    image_bezier = image_resized.copy()

    objects_data = []
    text_labels = []

    num_objects = len(pred_boxes)
    hue_offset = random.random()

    for idx, (box, score, content, vt, point, bezier) in enumerate(
        zip(pred_boxes, pred_scores, pred_contents, pred_vts, pred_points, pred_beziers)
    ):
        # Generate color
        golden_ratio = 0.618034
        hue = (hue_offset + idx * golden_ratio) % 1.0
        saturation = 1.0
        value = 1.0
        rgb = colorsys.hsv_to_rgb(hue, saturation, value)
        obj_color = (int(rgb[2] * 255), int(rgb[1] * 255), int(rgb[0] * 255))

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

        # Draw bbox
        eval_box = (
            max(box[0].item() - box[2].item() / 2, 0),
            max(box[1].item() - box[3].item() / 2, 0),
            min(box[2].item(), 1),
            min(box[3].item(), 1)
        )
        eval_box = (
            round(eval_box[0] * resized_w),
            round(eval_box[1] * resized_h),
            round(eval_box[2] * resized_w),
            round(eval_box[3] * resized_h)
        )

        cv2.rectangle(image_all, (eval_box[0], eval_box[1]),
                     (eval_box[0] + eval_box[2], eval_box[1] + eval_box[3]), (255, 255, 255), 6)
        cv2.rectangle(image_all, (eval_box[0], eval_box[1]),
                     (eval_box[0] + eval_box[2], eval_box[1] + eval_box[3]), obj_color, 4)
        cv2.rectangle(image_bbox, (eval_box[0], eval_box[1]),
                     (eval_box[0] + eval_box[2], eval_box[1] + eval_box[3]), (255, 255, 255), 6)
        cv2.rectangle(image_bbox, (eval_box[0], eval_box[1]),
                     (eval_box[0] + eval_box[2], eval_box[1] + eval_box[3]), obj_color, 4)

        # Draw point
        point_x, point_y = point[0].item(), point[1].item()
        point_x, point_y = round(point_x * resized_w), round(point_y * resized_h)

        cv2.circle(image_all, (point_x, point_y), 8, (255, 255, 255), 2)
        cv2.circle(image_all, (point_x, point_y), 8, obj_color, -1)
        cv2.circle(image_point, (point_x, point_y), 8, (255, 255, 255), 2)
        cv2.circle(image_point, (point_x, point_y), 8, obj_color, -1)

        # Draw bezier
        bezier_pts = bezier.float().cpu().numpy().reshape(8, 2)
        bezier_pts[:, 0] *= resized_w
        bezier_pts[:, 1] *= resized_h

        upper_pts = bezier_pts[:4]
        lower_pts = bezier_pts[4:][::-1]

        try:
            import bezier as bezier_lib
            upper_curve = bezier_lib.Curve.from_nodes(upper_pts.T)
            upper_sampled = upper_curve.evaluate_multi(np.linspace(0, 1, 20)).T.astype(np.int32)
            lower_curve = bezier_lib.Curve.from_nodes(lower_pts.T)
            lower_sampled = lower_curve.evaluate_multi(np.linspace(0, 1, 20)).T.astype(np.int32)

            cv2.polylines(image_all, [upper_sampled], False, (255, 255, 255), 6)
            cv2.polylines(image_all, [lower_sampled], False, (255, 255, 255), 6)
            cv2.polylines(image_all, [upper_sampled], False, obj_color, 4)
            cv2.polylines(image_all, [lower_sampled], False, obj_color, 4)
            cv2.polylines(image_bezier, [upper_sampled], False, (255, 255, 255), 6)
            cv2.polylines(image_bezier, [lower_sampled], False, (255, 255, 255), 6)
            cv2.polylines(image_bezier, [upper_sampled], False, obj_color, 4)
            cv2.polylines(image_bezier, [lower_sampled], False, obj_color, 4)
        except (ImportError, Exception):
            bezier_pts_int = bezier_pts.astype(np.int32)
            cv2.polylines(image_all, [bezier_pts_int[:4]], False, (255, 255, 255), 6)
            cv2.polylines(image_all, [bezier_pts_int[:4]], False, obj_color, 4)
            cv2.polylines(image_all, [bezier_pts_int[4:]], False, (255, 255, 255), 6)
            cv2.polylines(image_all, [bezier_pts_int[4:]], False, obj_color, 4)
            cv2.polylines(image_bezier, [bezier_pts_int[:4]], False, (255, 255, 255), 6)
            cv2.polylines(image_bezier, [bezier_pts_int[:4]], False, obj_color, 4)
            cv2.polylines(image_bezier, [bezier_pts_int[4:]], False, (255, 255, 255), 6)
            cv2.polylines(image_bezier, [bezier_pts_int[4:]], False, obj_color, 4)

        # Draw VT
        vt_idxs = re.findall(r'<\|VT_(\d+)\|>', vt)
        for vt_idx in vt_idxs:
            vt_x, vt_y = int(vt_idx) % patch_w, int(vt_idx) // patch_w
            vt_seg[int(vt_y * 2*patch_size): int((vt_y + 1) * 2*patch_size),
                   int(vt_x * 2*patch_size): int((vt_x + 1) * 2*patch_size), :] = obj_color

            patch_pixel_size = 2 * patch_size
            text_x = int(vt_x * patch_pixel_size) + 2
            text_y = int(vt_y * patch_pixel_size) - 8
            text_labels.append({
                'text': content,
                'x': text_x,
                'y': text_y,
                'vt_x': vt_x,
                'vt_y': vt_y,
            })

    # Draw text labels
    if text_labels:
        font = cv2.FONT_HERSHEY_DUPLEX
        font_scale = 0.8
        thickness = 2

        text_labels.sort(key=lambda t: t['y'])

        for label in text_labels:
            (text_w, text_h), _ = cv2.getTextSize(label['text'], font, font_scale, thickness)
            label['text_w'] = text_w
            label['text_h'] = text_h

        for i in range(len(text_labels)):
            current = text_labels[i]
            for j in range(i):
                prev = text_labels[j]
                if (abs(current['y'] - prev['y']) < current['text_h'] + 5 and
                    abs(current['x'] - prev['x']) < max(current['text_w'], prev['text_w']) + 10):
                    current['y'] = prev['y'] + prev['text_h'] + 8

        for label in text_labels:
            text_y = max(15, min(label['y'], resized_h - 10))
            cv2.putText(vt_seg, label['text'], (label['x'], text_y), font,
                       font_scale, (255, 255, 255), thickness, cv2.LINE_AA)

    # Save visualizations
    cv2.imwrite(str(output_dir / 'pred_point.png'), image_point)
    cv2.imwrite(str(output_dir / 'pred_box.png'), image_bbox)
    cv2.imwrite(str(output_dir / 'pred_bezier.png'), image_bezier)

    vt_mask = np.any(vt_seg != 0, axis=-1)
    vt_seg_blended = (vt_seg * 0.7 + image_resized * 0.3).astype(np.uint8)
    cv2.imwrite(str(output_dir / 'vt_seg.png'), vt_seg_blended)
    cv2.imwrite(str(output_dir / 'pred_all.png'), image_all)

    print(f"[Info] Saved visualizations to {output_dir}")


if __name__ == "__main__":
    # Configuration
    MODEL_PATH = "checkpoints/SPaTS/grpo/SPOT-4B-GRPO-POST-icdar2015|-RewardMask|+iouReward|new"
    TEST_IMG_PATH = "data/SPaTS/spot/icdar2015/test/images/img_118.jpg"

    # Create output directory
    TIME_STAMP = datetime.now().strftime("%Y%m%d-%H%M%S")
    OUTPUT_DIR = f"output/demo/SPaTS/{TIME_STAMP}"

    # Example: Your pre-generated completion text
    # Format: N ["label"] <|VT_x|><content>TEXT</content>, <|VT_y|><content>TEXT2</content>, ...
    COMPLETION_TEXT = """3 ["text"] <|VT_93|><content>HONESTY</content>, <|VT_71|><content>INTEGRITY</content>, <|VT_154|><content>TEST</content>"""

    # Prompt (should match what was used to generate the completion)
    PROMPT = """Please carefully check the image and detect the following objects: [\"text\"]."""

    # Load model
    print("[Info] Loading model...")
    model = SPaTSForConditionalGeneration.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.bfloat16,
        attn_implementation="eager",
        device_map={"": 0},
    )

    processor = AutoProcessor.from_pretrained(MODEL_PATH)
    processor = VisonTextProcessingClass(processor, model.config.vision_config.spatial_merge_size)
    processor.prepare(model.language_model.embed_tokens.weight.shape[0])

    patch_size = model.config.vision_config.patch_size
    print(f"[Info] Model loaded. Patch size: {patch_size}")

    # Run forward pass with completion
    print("[Info] Running forward pass with completion...")
    results = forward_with_completion(
        model=model,
        processor=processor,
        image_path=TEST_IMG_PATH,
        prompt=PROMPT,
        completion_text=COMPLETION_TEXT,
        output_dir=OUTPUT_DIR,
        MAX_SIDE=644,
        visualize_attention=True
    )

    print(f"[Info] Done! Results saved to {OUTPUT_DIR}")
    print(f"[Info] Detected {len(results['pred_contents'])} objects: {results['pred_contents']}")
