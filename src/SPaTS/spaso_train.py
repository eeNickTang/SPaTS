# Copyright 2025 SPaTS Team. All rights reserved.
#
# SPaSO / GRPO training entrypoint.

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

from SPaTS.trainer.spaso import SPaSOConfig, SPaTSScriptArguments, SPaTSModelConfig
from SPaTS.trainer.spaso import SPaSOTrainer
from SPaTS.trainer.spaso.rewards import (
    grounding_format_reward,
    patch_generation_reward,
    patch_dominance_reward,
)

from SPaTS.trainer.spaso.prompts import SYSTEM_PROMPT, DET_PROMPT, REC_PROMPT
from SPaTS.utils import spats_env_patch
spats_env_patch()


def gather_datasets(datasets, dataset_root="data/SPaTS", task="spot", stage="rl"):
    ALL_DATASETS = {
        "spot": [
            "totaltext", "mlt2017", "CTW1500", "syntext1", "syntext2",
            "icdar2013", "icdar2015",
        ],
        "kie": [
            "SROIE", "cord-v2",
        ],
    }

    datasets = datasets.split(":")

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

    data_files = []
    image_folders = []

    def add_dataset(dataset_task, dataset):
        root = os.path.join(dataset_root, dataset_task, dataset, "train")
        data_files.append(os.path.join(root, "annotations.jsonl"))
        image_folders.append(os.path.join(root, "images"))

    for dataset_task, dataset_names in available_datasets.items():
        for dataset in datasets:
            if dataset == "all":
                for ds in dataset_names:
                    add_dataset(dataset_task, ds)
            elif dataset in dataset_names:
                add_dataset(dataset_task, dataset)

    if data_files == [] or image_folders == []:
        raise ValueError(f"No valid datasets found for the specified names: {datasets}")

    all_data = []

    for data_file, image_folder in zip(data_files, image_folders):
        data = [json.loads(line) for line in open(data_file, 'r').readlines()]

        for item in data:
            item["image_path"] = [os.path.join(image_folder, item["image"])]
            del item["image"]

            if "objects" in item and item["objects"]:
                normalized_objects = []
                for obj in item["objects"]:
                    normalized_obj = obj.copy()

                    if "area" in normalized_obj and isinstance(normalized_obj["area"], float):
                        normalized_obj["area"] = int(normalized_obj["area"])

                    if "rle" not in normalized_obj:
                        normalized_obj["rle"] = {"size": [0, 0], "counts": ""}

                    normalized_objects.append(normalized_obj)

                item["objects"] = normalized_objects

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

            del item["sft"]
            item.pop("grpo", None)

            all_data.append(item)

    print(f"Total items loaded: {len(all_data)}")

    dataset = Dataset.from_list(all_data)

    return dataset

def gather_reward_funcs(task, stage):
    # Paper SPaSO: r_gen (Eq.8) + r_dom (Eq.9). Format is a gate/log term only.
    if stage == "pt":
        if task in ("spot", "kie"):
            return (
                [grounding_format_reward, patch_generation_reward, patch_dominance_reward],
                [0.0, 0.7, 0.3],
            )
        raise ValueError(f"Unsupported task for post-training: {task}. Choose 'spot' or 'kie'.")

    raise ValueError(f"Unknown stage: {stage}. SPaSO uses stage='pt'.")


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

    dataset = gather_datasets(script_args.datasets, script_args.dataset_root, script_args.task, script_args.stage)
    dataset = dataset.train_test_split(test_size=100, seed=training_args.seed)

    train_dataset = dataset["train"]
    eval_dataset = dataset["test"] if training_args.eval_strategy != "no" else None

    reward_funcs, reward_weights = gather_reward_funcs(script_args.task, script_args.stage)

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

    trainer.save_model(training_args.output_dir)
    if training_args.push_to_hub:
        trainer.push_to_hub(dataset_name=script_args.dataset_name)


if __name__ == "__main__":
    parser = TrlParser((SPaTSScriptArguments, SPaSOConfig, SPaTSModelConfig))
    script_args, training_args, model_args = parser.parse_args_and_config()
    
    main(script_args, training_args, model_args)