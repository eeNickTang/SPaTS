import os
import json
import argparse
import time
from pathlib import Path
from PIL import Image
import torch
import torch.distributed as dist
from collections import defaultdict
from typing import List, Tuple
from tqdm import tqdm

# SPaTS imports
from SPaTS import SPaTSForConditionalGeneration
from SPaTS import VisonTextProcessingClass, parse_visual_tokens_into_completion
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor
from SPaTS.utils.qwen3vl_monkey_patch import monkey_patch_qwen3_forward, monkey_patch_torch_load

# Apply monkey patches
monkey_patch_qwen3_forward()
monkey_patch_torch_load()


# ======================
# Dataset utils
# ======================

def norm_json_str(json_str: str) -> str:
    """Normalize JSON string by removing markdown code blocks"""
    if json_str.startswith('```json') and json_str.endswith('```'):
        json_str = json_str[len('```json'):-3].strip()
    return json_str


def format_check(json_str: str) -> bool:
    """Validate JSON format for text detection results"""
    valid = True
    try:
        objects = json.loads(norm_json_str(json_str))
        if not isinstance(objects, list):
            valid = False
        for obj in objects:
            if not isinstance(obj, dict):
                valid = False

            if ('positions' not in obj) and ('position' not in obj):
                valid = False

            if 'positions' in obj:
                if not isinstance(obj['positions'], dict):
                    valid = False
                else:
                    for key in ['top_left', 'top_right', 'bottom_left', 'bottom_right', 'center']:
                        if key not in obj['positions']:
                            valid = False
                        elif (not isinstance(obj['positions'][key], list)) or len(obj['positions'][key]) != 2:
                            valid = False
                        elif not all(isinstance(coord, (str, int, float)) for coord in obj['positions'][key]):
                            valid = False

                        try:
                            _ = [float(coord) for coord in obj['positions'][key]]
                        except ValueError:
                            valid = False

            if 'position' in obj:
                if (not isinstance(obj['position'], list)) or (len(obj['position']) != 2 and len(obj['position']) != 4):
                    valid = False
                elif not all(isinstance(coord, (str, int, float)) for coord in obj['position']):
                    valid = False

                try:
                    _ = [float(coord) for coord in obj['position']]
                except ValueError:
                    valid = False

            if 'score' not in obj or 'content' not in obj:
                valid = False
            if not isinstance(obj['content'], str):
                valid = False
            if not isinstance(obj['score'], (str, int, float)):
                valid = False

            try:
                float(obj['score'])
            except ValueError:
                valid = False

        return valid

    except Exception:
        valid = False
        return valid


def gather_datasets(datasets, dataset_root):
    """Collect data files and image folders for specified datasets"""
    data_files, image_folders = [], []
    datasets = datasets.split(":")

    for dataset in datasets:
        if dataset == "all":
            for name in ["totaltext", "CTW1500", "icdar2013", "icdar2015"]:
                data_files.append(f"{dataset_root}/{name}/test/annotations.jsonl")
                image_folders.append(f"{dataset_root}/{name}/test/images")
        else:
            data_files.append(f"{dataset_root}/{dataset}/test/annotations.jsonl")
            image_folders.append(f"{dataset_root}/{dataset}/test/images")

    return data_files, image_folders


def collect_tasks(data_files, image_folders):
    """Collect all tasks from dataset files"""
    tasks = []
    for data_file, image_folder in zip(data_files, image_folders):
        try:
            with open(data_file, "r", encoding="utf-8") as f:
                dataset_name = Path(data_file).parent.parent.name
                for line in f:
                    item = json.loads(line)
                    tasks.append((
                        dataset_name,
                        item["id"],
                        item["image"],
                        os.path.join(image_folder, item["image"])
                    ))
        except Exception as e:
            print(f"[ERROR] Failed to read dataset file {data_file}: {e}")
            print(f"[ERROR] Start to load dataset {data_file} by scan directory")
            dataset_name = Path(image_folder).parent.parent.name
            for img_file in os.listdir(image_folder):
                if img_file.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".gif")):
                    tasks.append((
                        dataset_name,
                        img_file.rsplit(".", 1)[0],
                        img_file,
                        os.path.join(image_folder, img_file)
                    ))
    return tasks


def merge_rank_results(args, num_ranks: int):
    """Merge results from all ranks into single files for bbox and point"""
    import glob as glob_module

    for result_type in ["bbox", "point", "bezier"]:
        print(f"[INFO] Merging {result_type} results from {num_ranks} ranks...")
        merged_results = defaultdict(list)

        # Collect all rank-specific files for this result type
        for rank in range(num_ranks):
            pattern = f"{args.output}/{result_type}/{args.model_name}/*_rank{rank}.jsonl"
            jsonl_files = glob_module.glob(pattern)

            for jsonl_file in jsonl_files:
                with open(jsonl_file, "r", encoding="utf-8") as f:
                    for line in f:
                        try:
                            obj = json.loads(line)
                            result = {
                                "id": obj["id"],
                                "image": obj["image_name"],
                                "objects": obj["response"]  # Already a list, not a JSON string
                            }
                            merged_results[obj["dataset_name"]].append(result)
                        except Exception as e:
                            print(f"[WARN] Failed to parse line in {jsonl_file}: {e}")
                            continue

        # Write merged results
        output_path = f"{args.output}/{result_type}/{args.model_name}/results_{args.datasets}.json"
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(merged_results, f, ensure_ascii=False, indent=4)


    print(f"[INFO] Merging completed!")


def load_done_keys(args, rank=None):
    """Load completed task keys for resuming (check bbox results)"""
    done = set()

    # Check bbox results to determine which tasks are done
    if rank is not None:
        glob_pattern = f"{args.output}/bbox/{args.model_name}/*_rank{rank}.jsonl"
    else:
        glob_pattern = f"{args.output}/bbox/{args.model_name}/*.jsonl"

    import glob as glob_module
    jsonl_files = glob_module.glob(glob_pattern)

    for jsonl_file in jsonl_files:
        if not os.path.exists(jsonl_file):
            continue
        with open(jsonl_file, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                    done.add((obj["dataset_name"], obj["id"]))
                except Exception:
                    continue
    return done


def append_jsonl(args, obj, result_type="bbox", rank=None):
    """Append to jsonl file (rank-specific if distributed)"""
    dataset = args.datasets
    model_name = args.model_name

    if rank is not None:
        path = f"{args.output}/{result_type}/{model_name}/results_{dataset}_rank{rank}.jsonl"
    else:
        path = f"{args.output}/{result_type}/{model_name}/results_{dataset}.jsonl"

    os.makedirs(os.path.dirname(path), exist_ok=True)

    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


# ======================
# Image utils
# ======================

def load_and_resize_image(image_path, max_side):
    """Load and resize image"""
    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    scale = max_side / max(w, h)
    if scale < 1:
        img = img.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
    return img


# ======================
# Model Wrapper
# ======================

class SPaTSModel:
    """Wrapper for SPaTS model with batch inference support"""

    def __init__(self, model_path, device_rank=0, max_side=644):
        self.device_rank = device_rank
        self.max_side = max_side
        self.patch_size = None

        print(f"[Rank {device_rank}] Loading model from {model_path}")
        self.model = SPaTSForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
            device_map={"": device_rank},
        )
        self.model.eval()

        self.processor = AutoProcessor.from_pretrained(model_path)
        self.patch_size = self.model.config.vision_config.patch_size

        spatial_merge_size = self.model.config.vision_config.spatial_merge_size
        self.processor = VisonTextProcessingClass(self.processor, spatial_merge_size)
        self.processor.prepare(self.model.language_model.embed_tokens.weight.shape[0])

        print(f"[Rank {device_rank}] Model loaded successfully")

    def infer_batch(self, image_paths: List[str], prompt: str, position: str = "center") -> Tuple[List[List[dict]], List[List[dict]]]:
        """Run batch inference on multiple images

        Returns:
            Tuple of (bbox_results, point_results) where each is a list of lists,
            with the outer list corresponding to each image in the batch
        """
        batch_size = len(image_paths)

        # Load and resize all images
        images = []
        for img_path in image_paths:
            img = load_and_resize_image(img_path, self.max_side)
            images.append(img)

        # Prepare batch messages
        messages = []
        for img_path in image_paths:
            messages.append([{
                "role": "user",
                "content": [
                    {"type": "image", "image": img_path},
                    {"type": "text", "text": prompt}
                ]
            }])

        # Process inputs
        texts = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        all_image_inputs, _ = process_vision_info(messages, image_patch_size=self.patch_size)

        # All images are already resized, just collect them
        image_inputs = all_image_inputs

        # Prepare prompt inputs with padding
        prompt_inputs = self.processor(
            text=texts,
            images=image_inputs,
            padding=True,
            padding_side="left",
            return_tensors="pt",
            add_special_tokens=False
        ).to(self.device_rank)

        # Generate
        with torch.inference_mode():
            prompt_inputs["input_ids"] = self.processor.assign_to_global_vt_id(
                prompt_inputs["input_ids"], prompt_inputs['image_grid_thw']
            )
            generate_returned_result = self.model.generate(
                **prompt_inputs,
                use_cache=True,
                max_new_tokens=1024,
                do_sample=False,
                output_hidden_states=True,
                return_dict_in_generate=True,
                output_logits=True
            )
            prompt_completion_ids = self.processor.assign_to_local_vt_id(
                generate_returned_result['sequences'], prompt_inputs['image_grid_thw']
            )

            prompt_length = prompt_inputs["input_ids"].size(1)
            completion_ids = prompt_completion_ids[:, prompt_length:]

            # Extract Visual Reference Tokens
            _, text_feats, contents, labels, vts, vt_feats, has_objects = parse_visual_tokens_into_completion(
                self.processor,
                completion_ids,
                generate_returned_result['hidden_states'],
                torch.Tensor([False] * batch_size),
                generate_returned_result.past_image_embeds,
                prompt_inputs['image_grid_thw'],
                check_num=False
            )

            # Flatten labels and vrts to match the flattened predictions
            pred_labels = sum(labels, [])
            pred_contents = sum(contents, [])
            pred_vts = sum(vrts, [])

            # Decode visual task output
            low_res_image_embeds = generate_returned_result.past_image_embeds
            high_res_image_embeds = generate_returned_result.past_high_res_image_embeds
            visual_pe = generate_returned_result.past_visual_pe

            decoded_list = self.model.vl_decode(
                text_feats, vt_feats, low_res_image_embeds, high_res_image_embeds,
                prompt_inputs['image_grid_thw'], visual_pe
            )
            
            decoded_list.rm_dummy(has_objects, device=self.model.device)

            pred_boxes = decoded_list['pred_boxes']
            pred_scores = decoded_list['pred_scores'].sigmoid()*2 - 1  # Rescale to [-1, 1]
            pred_points = decoded_list['pred_points']
            pred_beziers = decoded_list['pred_beziers']
            box_2_sample_idx = decoded_list['sample_idx']

        # Format results for each image in batch
        # The model returns flattened predictions, use box_2_sample_idx to group them
        bbox_results = [[] for _ in range(batch_size)]
        point_results = [[] for _ in range(batch_size)]
        bezier_results = [[] for _ in range(batch_size)]

        # Iterate over all predictions and assign to correct sample
        for box, point, bezier, score, content, label, vt, sample_idx in zip(pred_boxes, pred_points, pred_beziers, pred_scores, pred_contents, pred_labels, pred_vts, box_2_sample_idx):
            if sample_idx >= batch_size:
                continue

            point_x, point_y = point[0].item(), point[1].item()

            # Create positions object with all 5 points
            point_positions = {
                "center": [point_x, point_y],
                "top_left": [bezier[0][0].item(), bezier[0][1].item()],
                "top_right": [bezier[3][0].item(), bezier[3][1].item()],
                "bottom_left": [bezier[4][0].item(), bezier[4][1].item()],
                "bottom_right": [bezier[7][0].item(), bezier[7][1].item()],
            }
            bbox_position = [box[0].item(), box[1].item(), box[2].item(), box[3].item()]
            bezier_position = [[bezier[i][0].item(), bezier[i][1].item()] for i in range(8)]

            # Create bbox result
            bbox_result = {
                "position": bbox_position,
                "score": float(score),
                "content": content,
                "label": label,
                "vt": vt
            }
            bbox_results[sample_idx].append(bbox_result)

            # Create point result
            point_result = {
                "positions": point_positions,
                "position": point_positions.get(position, [point_x, point_y]),
                "score": float(score),
                "content": content,
                "label": label,
                "vt": vt

            }
            point_results[sample_idx].append(point_result)
            
            # Create bezier result
            bezier_result = {
                "position": bezier_position,
                "score": float(score),
                "content": content,
                "label": label,
                "vt": vt
            }
            bezier_results[sample_idx].append(bezier_result)

        return bbox_results, point_results, bezier_results


def infer_batch_with_retry(model, image_paths, prompt, position="center", max_retries=3):
    """Batch inference with retry logic"""
    for i in range(max_retries):
        try:
            bbox_results, point_results, bezier_results = model.infer_batch(image_paths, prompt, position)
            return bbox_results, point_results, bezier_results
        except Exception as e:
            print(f"[ERROR] Batch inference failed: {e}, retrying ({i+1}/{max_retries})")
            if i == max_retries - 1:
                raise
            time.sleep(min(2 ** i, 10))
    return None, None


# ======================
# Main
# ======================

def main():
    parser = argparse.ArgumentParser(description="SPaTS Text Detection Inference (Distributed)")
    parser.add_argument("--debug", action="store_true", help="Enable debug mode")
    parser.add_argument("--data_root", required=True, help="Root directory for datasets")
    parser.add_argument("--datasets", default="all", help="Datasets to process (default: all)")
    parser.add_argument("--output", default="outputs/results", help="Output path prefix")
    parser.add_argument("--model_path", required=True, help="Path to SPaTS model checkpoint")
    parser.add_argument("--model_name", default="spats-spot-2b-sft", help="Model name for logging")
    parser.add_argument("--max_side", type=int, default=644, help="Maximum image side length")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size for inference")
    parser.add_argument("--position", type=str, default="center", choices=["center", "top_left", "top_right", "bottom_left", "bottom_right"], help="Position to use for point results")
    args = parser.parse_args()

    # Initialize distributed training
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))

    torch.cuda.set_device(local_rank)

    if rank == 0:
        print(f"[INFO] Distributed inference with {world_size} GPUs")
        print(f"[INFO] Batch size: {args.batch_size}")

    # Load prompt
    prompt = "Please carefully check the image and detect the following objects: [\"text\"]."

    # Broadcast prompt to all ranks
    if world_size > 1:
        prompt = [prompt] if prompt is not None else [None]
        dist.broadcast_object_list(prompt, src=0)
        prompt = prompt[0]

    # Enable debug mode if requested
    if args.debug and rank == 0:
        import debugpy
        print("[INFO] Debug mode enabled, waiting for debugger to attach...")
        debugpy.listen(30010)
        debugpy.wait_for_client()
        print("[INFO] Debugger attached.")

    # Initialize model
    model = SPaTSModel(
        model_path=args.model_path,
        device_rank=local_rank,
        max_side=args.max_side
    )

    # Gather datasets - all ranks read the same dataset files
    data_files, image_folders = gather_datasets(args.datasets, args.data_root)
    all_tasks = collect_tasks(data_files, image_folders)

    if rank == 0:
        print(f"[INFO] Total tasks: {len(all_tasks)}")

    # Each rank calculates its own task slice (no communication needed)
    tasks_per_rank = (len(all_tasks) + world_size - 1) // world_size
    start_idx = rank * tasks_per_rank
    end_idx = min(start_idx + tasks_per_rank, len(all_tasks))
    tasks = all_tasks[start_idx:end_idx]

    print(f"[Rank {rank}] Assigned tasks: {start_idx}-{end_idx} ({len(tasks)} tasks)")

    # Filter out already completed tasks for this rank
    done_keys = load_done_keys(args, rank)
    tasks = [t for t in tasks if (t[0], t[1]) not in done_keys]

    print(f"[Rank {rank}] After filtering: {len(tasks)} remaining tasks")

    # Create output directory
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    # Process tasks in batches
    num_batches = (len(tasks) + args.batch_size - 1) // args.batch_size

    if len(tasks) == 0:
        print(f"[Rank {rank}] WARNING: No tasks to process!")
    else:
        print(f"[Rank {rank}] Processing {len(tasks)} tasks in {num_batches} batches")

    # Create progress bar for this rank with fixed position
    pbar = tqdm(
        total=num_batches,
        desc=f"Rank {rank}",
        disable=len(tasks) == 0,
        position=rank,
        leave=True,
        dynamic_ncols=True
    )

    for batch_idx in range(num_batches):
        start_idx = batch_idx * args.batch_size
        end_idx = min(start_idx + args.batch_size, len(tasks))
        batch_tasks = tasks[start_idx:end_idx]

        image_paths = [task[3] for task in batch_tasks]
        dataset_names = [task[0] for task in batch_tasks]
        ids = [task[1] for task in batch_tasks]
        image_names = [task[2] for task in batch_tasks]

        try:
            bbox_results_batch, point_results_batch, bezier_results_batch = infer_batch_with_retry(model, image_paths, prompt, position=args.position)

            for dataset_name, id, image_name, bbox_result, point_result, bezier_result in zip(
                dataset_names, ids, image_names, bbox_results_batch, point_results_batch, bezier_results_batch
            ):
                # Save bbox results
                append_jsonl(args, {
                    "dataset_name": dataset_name,
                    "id": id,
                    "image_name": image_name,
                    "response": bbox_result
                }, result_type="bbox", rank=rank)

                # Save point results
                append_jsonl(args, {
                    "dataset_name": dataset_name,
                    "id": id,
                    "image_name": image_name,
                    "response": point_result
                }, result_type="point", rank=rank)

                # Save bezier results
                append_jsonl(args, {
                    "dataset_name": dataset_name,
                    "id": id,
                    "image_name": image_name,
                    "response": bezier_result
                }, result_type="bezier", rank=rank)

            pbar.update(1)

        except Exception as e:
            print(f"[Rank {rank}] ERROR: Batch {batch_idx} failed: {e}")
            for dataset_name, id, image_name in zip(dataset_names, ids, image_names):
                print(f"[Rank {rank}] Failed: {dataset_name}:{id} ({image_name})")

    pbar.close()

    # Synchronize all ranks
    if world_size > 1:
        dist.barrier()

    # Merge results from all ranks (only rank 0 does this)
    if rank == 0:
        merge_rank_results(args, world_size)
        print("[INFO] Inference completed!")

    # Clean up
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
