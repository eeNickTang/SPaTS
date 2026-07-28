# /// script
# dependencies = [
#     "trl",
#     "Pillow",
#     "peft",
#     "math-verify",
#     "latex2sympy2_extended",
#     "torchvision",
#     "trackio",
#     "kernels",
# ]
# ///

"""
pip install math_verify

# For Qwen/Qwen2.5-VL-3B-Instruct
accelerate launch \
    --config_file examples/accelerate_configs/deepspeed_zero3.yaml \
    examples/scripts/grpo_vlm.py \
    --model_name_or_path Qwen/Qwen2.5-VL-3B-Instruct \
    --output_dir grpo-Qwen2.5-VL-3B-Instruct \
    --learning_rate 1e-5 \
    --gradient_checkpointing \
    --dtype bfloat16 \
    --max_completion_length 1024 \
    --use_vllm \
    --vllm_mode colocate \
    --use_peft \
    --lora_target_modules "q_proj", "v_proj" \
    --log_completions

# For HuggingFaceTB/SmolVLM2-2.2B-Instruct
pip install num2words==0.5.14

accelerate launch \
    --config_file examples/accelerate_configs/deepspeed_zero3.yaml \
    examples/scripts/grpo_vlm.py \
    --model_name_or_path HuggingFaceTB/SmolVLM2-2.2B-Instruct \
    --output_dir grpo-SmolVLM2-2.2B-Instruct \
    --learning_rate 1e-5 \
    --dtype bfloat16 \
    --max_completion_length 1024 \
    --use_peft \
    --lora_target_modules "q_proj", "v_proj" \
    --log_completions \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 2 \
    --num_generations 2

"""

import os
import json
import pathlib
import torch
from datasets import Dataset


from trl import (
    TrlParser,
    get_kbit_device_map,
    get_peft_config,
    get_quantization_config,
)

from SPaTS.trainer.grpo import SPaSOConfig, SPaTSScriptArguments, SPaTSModelConfig
from SPaTS.trainer.grpo import SPaSOTrainer
from SPaTS.trainer.grpo.rewards import (
    rec_exact_match_reward,
    rec_fuzzy_match_reward,
    rec_format_reward,
    rec_character_accuracy_reward,
    rec_word_level_reward,
    det_iou_reward,
    det_format_reward,
    det_precision_reward,
    det_recall_reward,
    det_f1_reward,
    det_center_distance_reward,
    grounding_format_reward,
    patch_dominance_reward,
    grounding_detection_reward,
    patch_generation_reward,
)

from SPaTS.trainer.grpo.prompts import SYSTEM_PROMPT, DET_PROMPT, REC_PROMPT
from SPaTS.utils import spats_env_patch
spats_env_patch()


def gather_datasets(datasets, dataset_root="data/SPaTS", task="spot", stage="rl"):
    """参考 SFT trainer 的做法：先在内存中读取所有数据，预处理后统一创建 Dataset"""
    # Datasets grouped by task type
    ALL_DATASETS = {
        "spot": [
            "totaltext", "mlt2017", "CTW1500", "syntext1", "syntext2",
            "icdar2013", "icdar2015"
        ],
        "kie": [
            "SROIE", "cord-v2"
        ],
    }

    datasets = datasets.split(":")

    # Determine the base dataset root and available datasets based on task
    if stage == "pt":
        if task == "mix":
            raise ValueError("Post-training does not support mixed task 'mix'. Choose 'spot' or 'kie'.")
        available_datasets = {
            task: ALL_DATASETS[task],
        }
    elif stage == "rl":
        available_datasets = ALL_DATASETS
    else:
        raise ValueError(f"Unknown stage: {stage}. Choose 'pt' or 'rl'.")

    # Collect data files and image folders for requested datasets
    data_files = []
    image_folders = []

    def add_dataset(dataset_task, dataset):
        root = os.path.join(dataset_root, dataset_task, dataset, "train")
        data_files.append(os.path.join(root, "annotations.jsonl"))
        image_folders.append(os.path.join(root, "images"))

    for dataset_task, dataset_names in available_datasets.items():
        for dataset in datasets:
            if dataset == "all":
                # Use all datasets available for the current task
                for ds in dataset_names:
                    add_dataset(dataset_task, ds)
            elif dataset in dataset_names:
                add_dataset(dataset_task, dataset)

    if data_files == [] or image_folders == []:
        raise ValueError(f"No valid datasets found for the specified names: {datasets}")

    # 第一步：在内存中读取所有数据（参考 SFT trainer 的快速加载方式）
    all_data = []

    for data_file, image_folder in zip(data_files, image_folders):
        # 一次性读取并解析整个文件（比逐行读取快）
        data = [json.loads(line) for line in open(data_file, 'r').readlines()]

        # 遍历处理每个 item
        for item in data:
            # 1. 保存图片路径（不加载图片，让 trainer 处理）
            item["image_path"] = [os.path.join(image_folder, item["image"])]
            del item["image"]  # 删除原始路径字段

            # 2. 规范化 objects 字段的 schema
            if "objects" in item and item["objects"]:
                normalized_objects = []
                for obj in item["objects"]:
                    normalized_obj = obj.copy()

                    # 将 area 从 float 转换为 int（如果需要）
                    if "area" in normalized_obj and isinstance(normalized_obj["area"], float):
                        normalized_obj["area"] = int(normalized_obj["area"])

                    # 添加默认的 rle 字段（如果缺失）
                    if "rle" not in normalized_obj:
                        normalized_obj["rle"] = {"size": [0, 0], "counts": ""}

                    normalized_objects.append(normalized_obj)

                item["objects"] = normalized_objects

            # 3. 创建 prompts 和答案模板
            det_prompt = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": DET_PROMPT},
            ]
            rec_prompt = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": REC_PROMPT},
            ]
            sft_prompt = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": item['sft']['conversations'][0]['value']},
            ]

            item["prompt"] = {
                "det": det_prompt,
                "rec": rec_prompt,
                "sft": sft_prompt,
            }

            item["answer_template"] = item['sft']['answer_template']

            # 4. 删除不需要的字段
            del item["sft"]
            del item["grpo"]

            all_data.append(item)

    print(f"Total items loaded: {len(all_data)}")

    # 第二步：从列表创建 Dataset（一次性，无缓存）
    dataset = Dataset.from_list(all_data)

    return dataset

def gather_reward_funcs(task, stage):
    ALL_REWARD_FNS = {
        "rec": [rec_exact_match_reward, rec_fuzzy_match_reward, rec_format_reward, rec_character_accuracy_reward, rec_word_level_reward],
        "det": [det_iou_reward, det_format_reward, det_precision_reward, det_recall_reward, det_f1_reward, det_center_distance_reward],
        "pt": [grounding_format_reward, patch_generation_reward, grounding_detection_reward, patch_dominance_reward],
    }
    
    
    if stage == "pt":
        if task == "spot" or task == "kie":
            return ALL_REWARD_FNS["pt"], [1.0, 1.0, 0.8, 0.2]  # Example weights for post-training rewards
        else:
            raise ValueError(f"Unsupported task for post-training: {task}. Choose 'spot' or 'kie'.")
        
    elif stage == "rl":
        if task == "rec" or task == "det":
            return ALL_REWARD_FNS[task], None
        elif task == "mix":
            return ALL_REWARD_FNS["rec"] + ALL_REWARD_FNS["det"], None
        else:
            raise ValueError(f"Unsupported task for reinforcement learning: {task}. Choose 'spot', 'det', or 'mix'.")
        
    else:
        raise ValueError(f"Unknown stage: {stage}. Choose 'pt' or 'rl'.")


def init_wandb(training_args, script_args, model_args):
    report_to = training_args.report_to
    enabled = report_to == "wandb" if isinstance(report_to, str) else "wandb" in report_to
    if not enabled or int(os.getenv("RANK", "0")) != 0:
        return

    import wandb

    if wandb.run is None:
        wandb.init(
            project=script_args.wandb_project,
            group=script_args.wandb_group,
            name=training_args.run_name,
            config={
                "training_args": vars(training_args),
                "script_args": vars(script_args),
                "model_args": vars(model_args),
            },
        )


def main(script_args: SPaTSScriptArguments, training_args: SPaSOConfig, model_args: SPaTSModelConfig):
    init_wandb(training_args, script_args, model_args)
    dtype = model_args.dtype if model_args.dtype in ["auto", None] else getattr(torch, model_args.dtype)
    training_args.model_init_kwargs = dict(
        revision=model_args.model_revision,
        attn_implementation=model_args.attn_implementation,
        dtype=dtype,
    )
    quantization_config = get_quantization_config(model_args)
    if quantization_config is not None:
        # Passing None would not be treated the same as omitting the argument, so we include it only when valid.
        training_args.model_init_kwargs["device_map"] = get_kbit_device_map()
        training_args.model_init_kwargs["quantization_config"] = quantization_config

    ################
    # Dataset
    ################
    dataset = gather_datasets(script_args.datasets, script_args.dataset_root, script_args.task, script_args.stage)
    dataset = dataset.train_test_split(test_size=100, seed=training_args.seed)

    train_dataset = dataset["train"]
    eval_dataset = dataset["test"] if training_args.eval_strategy != "no" else None
    
    reward_funcs, reward_weights = gather_reward_funcs(script_args.task, script_args.stage)

    ################
    # Training
    ################
    trainer = SPaSOTrainer(
        model=model_args.model_name_or_path,
        task=script_args.task,
        stage=script_args.stage,
        args=training_args,
        script_args=script_args,
        model_args=model_args,
        reward_funcs=reward_funcs,
        reward_weights=reward_weights,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        peft_config=get_peft_config(model_args),
    )

    if list(pathlib.Path(training_args.output_dir).glob("checkpoint-*")) and (training_args.resume_from_checkpoint == 'true' or training_args.resume_from_checkpoint is True):
        print("Resuming training from the last checkpoint...")
        trainer.train(resume_from_checkpoint=True)
    else:
        trainer.train()

    # Save and push to hub
    trainer.save_model(training_args.output_dir)
    if training_args.push_to_hub:
        trainer.push_to_hub(dataset_name=script_args.dataset_name)


if __name__ == "__main__":
    parser = TrlParser((SPaTSScriptArguments, SPaSOConfig, SPaTSModelConfig))
    script_args, training_args, model_args = parser.parse_args_and_config()
    
    main(script_args, training_args, model_args)