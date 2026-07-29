# Copyright 2025 SPaTS Team. All rights reserved.
#
# SFT training entrypoint.

import os
import sys
import json
import pathlib
from typing import Tuple
from datasets import load_dataset, Dataset

from transformers import HfArgumentParser


from SPaTS.trainer.sft import SPaTSSFTConfig, SPaTSScriptArguments, SPaTSModelConfig
from SPaTS.trainer.sft import SPaTSSFTTrainer
from SPaTS.utils import spats_env_patch
spats_env_patch()


def gather_datasets(datasets, dataset_root="./data/SPaTS", task="spot") -> Tuple[list, list]:
    data_files = []
    image_folders = []

    datasets = datasets.split(":")

    dataset_root = os.path.join(dataset_root, task)
    
    for dataset in datasets:
        if task == "spot":
            if dataset == "all":
                data_files.extend([
                    os.path.join(dataset_root, "totaltext", "train", "annotations.jsonl"),
                    os.path.join(dataset_root, "mlt2017", "train", "annotations.jsonl"),
                    os.path.join(dataset_root, "CTW1500", "train", "annotations.jsonl"),
                    os.path.join(dataset_root, "syntext1", "train", "annotations.jsonl"),
                    os.path.join(dataset_root, "syntext2", "train", "annotations.jsonl"),
                    os.path.join(dataset_root, "icdar2013", "train", "annotations.jsonl"),
                    os.path.join(dataset_root, "icdar2015", "train", "annotations.jsonl"),
                ])
                image_folders.extend([
                    os.path.join(dataset_root, "totaltext", "train", "images"),
                    os.path.join(dataset_root, "mlt2017", "train", "images"),
                    os.path.join(dataset_root, "CTW1500", "train", "images"),
                    os.path.join(dataset_root, "syntext1", "train", "images"),
                    os.path.join(dataset_root, "syntext2", "train", "images"),
                    os.path.join(dataset_root, "icdar2013", "train", "images"),
                    os.path.join(dataset_root, "icdar2015", "train", "images"),
                ])
            elif dataset == "totaltext":
                data_files.append(os.path.join(dataset_root, "totaltext", "train", "annotations.jsonl"))
                image_folders.append(os.path.join(dataset_root, "totaltext", "train", "images"))
            elif dataset == "mlt2017":
                data_files.append(os.path.join(dataset_root, "mlt2017", "train", "annotations.jsonl"))
                image_folders.append(os.path.join(dataset_root, "mlt2017", "train", "images"))
            elif dataset == "CTW1500":
                data_files.append(os.path.join(dataset_root, "CTW1500", "train", "annotations.jsonl"))
                image_folders.append(os.path.join(dataset_root, "CTW1500", "train", "images"))
            elif dataset == "syntext1":
                data_files.append(os.path.join(dataset_root, "syntext1", "train", "annotations.jsonl"))
                image_folders.append(os.path.join(dataset_root, "syntext1", "train", "images"))
            elif dataset == "syntext2":
                data_files.append(os.path.join(dataset_root, "syntext2", "train", "annotations.jsonl"))
                image_folders.append(os.path.join(dataset_root, "syntext2", "train", "images"))
            elif dataset == "icdar2013":
                data_files.append(os.path.join(dataset_root, "icdar2013", "train", "annotations.jsonl"))
                image_folders.append(os.path.join(dataset_root, "icdar2013", "train", "images"))
            elif dataset == "icdar2015":
                data_files.append(os.path.join(dataset_root, "icdar2015", "train", "annotations.jsonl"))
                image_folders.append(os.path.join(dataset_root, "icdar2015", "train", "images"))
            else:
                raise ValueError(f"Unknown dataset: {dataset}")
            
        elif task == "kie":
            if dataset == "all":
                data_files.extend([
                    os.path.join(dataset_root, "SROIE", "train", "annotations.jsonl"),
                    os.path.join(dataset_root, "cord-v2", "train", "annotations.jsonl"),
                ])
                image_folders.extend([
                    os.path.join(dataset_root, "SROIE", "train", "images"),
                    os.path.join(dataset_root, "cord-v2", "train", "images"),
                ])
            elif dataset == "SROIE":
                data_files.append(os.path.join(dataset_root, "SROIE", "train", "annotations.jsonl"))
                image_folders.append(os.path.join(dataset_root, "SROIE", "train", "images"))
            elif dataset == "cord-v2":
                data_files.append(os.path.join(dataset_root, "cord-v2", "train", "annotations.jsonl"))
                image_folders.append(os.path.join(dataset_root, "cord-v2", "train", "images"))
            else:
                raise ValueError(f"Unknown dataset: {dataset}")
        else:
            raise ValueError(f"Unknown task: {task}")
            
    return data_files, image_folders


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


def main(script_args, training_args, model_args):
    init_wandb(training_args, script_args, model_args)
    # Load the JSONL datasets
    data_files, image_folders = gather_datasets(script_args.datasets, script_args.dataset_root, script_args.task)
    assert len(data_files) == len(image_folders), "Number of data files must match number of image folders"

    all_data = []
    for data_file, image_folder in zip(data_files, image_folders):
        if os.path.exists(data_file) is False:
            data = load_dataset("/".join(data_file.split("/")[:-1]), data_files=data_file.split("/")[-1])['train'].to_list()
        else:
            data = [json.loads(i) for i in open(data_file, 'r').readlines()]

        for item in data:
            if 'image' in item:
                if isinstance(item['image'], str):
                    # Store image path instead of loading the image
                    item['image_path'] = [os.path.join(image_folder, item['image'])]
                    del item['image'] # remove the image column so that it can be loaded later
                elif isinstance(item['image'], list):
                    # if the image is a list, then it is a list of images (for multi-image input)
                    item['image_path'] = [os.path.join(image_folder, image) for image in item['image']]
                    del item['image'] # remove the image column so that it can be loaded later
                else:
                    raise ValueError(f"Unsupported image type: {type(item['image'])}")
            
            sft_item = item['sft']
            item['problem'] = sft_item['conversations'][0]['value'].replace('<image>', '')
            item['solution'] = {
                'text': sft_item['answer_template'],
                'objects': item['objects']
            }
            del item['objects']
            del item['sft']
            del item['task']

            # # TODO: change to support new data format
            # sft_item = item['sft']
            # item['problem'] = sft_item['conversations'][0]['value'].replace('<image>', '')
            # item['solution'] = {
            #     'text': sft_item['answer_template'],
            #     'objects': sft_item['objects']
            # }
            # del item['objects']
            # del item['conversations']
            # del item['answer_template']
            
            all_data.append(item)

    dataset = Dataset.from_list(all_data)
    
    def make_conversation(example):
        assert all(os.path.exists(p) for p in example['image_path']), f"Image paths do not exist: {example['image_path']}"
        # Don't load image here, just store the path

        return {
            'image_path': [p for p in example['image_path']],  # Store path instead of loaded image
            'problem': example['problem'],
            'solution': example['solution'],
            'prompt': [{
                'role': 'user',
                'content': [
                    *({'type': 'image', 'text': None} for _ in range(len(example['image_path']))),
                    {'type': 'text', 'text': example['problem']}
                ]
            }]
        }

    # Map the conversations
    dataset = dataset.map(make_conversation, num_proc=16)

    # Split dataset for validation if requested
    splits = {'train': dataset}
    if script_args.val_split_ratio > 0:
        train_val_split = dataset.train_test_split(
            test_size=script_args.val_split_ratio
        )
        splits['train'] = train_val_split['train']
        splits['validation'] = train_val_split['test']

    trainer_cls = SPaTSSFTTrainer
    print("using trainer:", trainer_cls.__name__)

    # Initialize the SFT trainer
    trainer = trainer_cls(
        model=model_args.model_name_or_path,
        script_args=script_args,
        training_args=training_args,
        model_args=model_args,
        train_dataset=splits['train'],
        eval_dataset=splits.get('validation') if training_args.eval_strategy != "no" else None
    )

    # Train and push the model to the Hub
    if list(pathlib.Path(training_args.output_dir).glob("checkpoint-*")) and (training_args.resume_from_checkpoint == 'true' or training_args.resume_from_checkpoint is True):
        print("Resuming training from the last checkpoint...")
        trainer.train(resume_from_checkpoint=True)
    else:
        trainer.train()

    # Save and push to hub
    trainer.save_model(training_args.output_dir)


if __name__ == "__main__":
    parser = HfArgumentParser((SPaTSScriptArguments, SPaTSSFTConfig, SPaTSModelConfig))
    if len(sys.argv) == 2 and sys.argv[1].endswith((".yaml", ".yml")):
        script_args, training_args, model_args = parser.parse_yaml_file(sys.argv[1])
    else:
        script_args, training_args, model_args = parser.parse_args_into_dataclasses()

    main(script_args, training_args, model_args)
