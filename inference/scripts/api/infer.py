import os
import json
import argparse
import base64
import requests
import time
import random
from pathlib import Path
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
from PIL import Image
import io
from threading import Lock
from collections import defaultdict


# ======================
# Globals (for map)
# ======================

CLIENT = None
PROMPT = None
MAX_SIDE = None
WRITE_LOCK = Lock()


# ======================
# Dataset utils
# ======================
def norm_json_str(json_str: str) -> str:
    if json_str.startswith('```json') and json_str.endswith('```'):
        json_str = json_str[len('```json'):-3].strip()
    return json_str

def format_check(json_str: str) -> bool:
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
    tasks = []
    for data_file, image_folder in zip(data_files, image_folders):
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
    return tasks

def collect_results(output_path: str, position: str):
    results = defaultdict(list)
    outputs = []
    with open(output_path + ".jsonl", "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            outputs.append(obj)
            
    for output in outputs:
        id, image, dataset_name, response = output["id"], output["image_name"], output["dataset_name"], output["response"]
        
        if "response" in output:
            try:
                objects = json.loads(norm_json_str(response))
            except Exception:
                objects = []
            

        for obj in objects:
            if 'position' not in obj and 'positions' in obj:
                obj['position'] = obj['positions'].get(position, [None, None])
              
        result = {
            "id": id,
            "image": image,
            "objects": objects
        }
        
        results[dataset_name].append(result)
    
    print(f"[INFO] Writing final results to {output_path}.json")
    with open(output_path + ".json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=4)



# ======================
# Resume utils
# ======================

def load_done_keys(output_path):
    done = set()
    if not os.path.exists(output_path + ".jsonl"):
        return done

    with open(output_path + ".jsonl", "r", encoding="utf-8") as f:
        for line in f:
            try:
                obj = json.loads(line)
                done.add((obj["dataset_name"], obj["id"]))
            except Exception:
                continue
    return done


def append_jsonl(path, obj):
    with WRITE_LOCK:
        with open(path + ".jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")


# ======================
# Image utils
# ======================

def load_image(path, max_side):
    img = Image.open(path).convert("RGB")
    w, h = img.size
    scale = max_side / max(w, h)
    if scale < 1:
        img = img.resize((int(w * scale), int(h * scale)), Image.BICUBIC)
    return img, (w, h)


def image_to_base64(image):
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


# ======================
# Client
# ======================

class OpenAIClient:
    def __init__(self, api_url, model_name, api_key=None):
        self.api_url = api_url.rstrip("/")
        self.model_name = model_name
        self.api_key = api_key

    def infer(self, image, prompt):
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = {
            "model": self.model_name,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url",
                     "image_url": {"url": f"data:image/png;base64,{image_to_base64(image)}"}},
                    {"type": "text", "text": prompt}
                ]
            }],
            "temperature": 0.8,
        }

        r = requests.post(
            f"{self.api_url}/v1/chat/completions" if ((not self.api_url.endswith("completions")) and (not self.api_url.endswith("responses"))) else self.api_url,
            headers=headers,
            json=payload,
            timeout=300
        )
        r.raise_for_status()
        return r.json()


def infer_with_retry(client, image, prompt, max_retries=2):
    for i in range(max_retries):
        try:
            result = client.infer(image, prompt)
            response = result["choices"][0]["message"]["content"]
            valid = format_check(response)
            if valid:
                return response
            else:
                continue
        except Exception as e:
            if i == max_retries - 1:
                raise
            time.sleep(min(2 ** i, 30))
    else:
        return None


# ======================
# Worker (map-friendly)
# ======================

def process_one_task(task):
    dataset_name, id, image_name, img_path = task
    image, _ = load_image(img_path, MAX_SIDE)
    response = infer_with_retry(CLIENT, image, PROMPT)
    
    return {
        "dataset_name": dataset_name,
        "id": id,
        "image_name": image_name,
        "response": response
    }


# ======================
# Main
# ======================

def main():
    global CLIENT, PROMPT, MAX_SIDE

    parser = argparse.ArgumentParser()
    parser.add_argument("--debug", action="store_true", help="Enable debug mode")
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--datasets", default="all")
    parser.add_argument("--output", default="outputs/results")
    parser.add_argument("--position", choices=["top_left", "top_right", "bottom_left", "bottom_right", "center"], default="center")
    parser.add_argument("--prompt_path", default="./inference/prompts/text_spotting_singlepoint_all.txt")
    parser.add_argument("--api_url", default="https://api.apiyi.com")
    parser.add_argument("--model_name", required=True)
    parser.add_argument("--api_key", default=None, type=str, help="API key for authentication")
    parser.add_argument("--max_side", type=int, default=1024)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    with open(args.prompt_path, "r", encoding="utf-8") as f:
        PROMPT = f.read()
    MAX_SIDE = args.max_side

    import debugpy
    if args.debug:
        print("[INFO] Debug mode enabled, waiting for debugger to attach...")
        debugpy.listen(30010)
        debugpy.wait_for_client()
        print("[INFO] Debugger attached.")

    CLIENT = OpenAIClient(
        api_url=args.api_url,
        model_name=args.model_name,
        api_key=args.api_key
    )

    data_files, image_folders = gather_datasets(args.datasets, args.data_root)
    tasks = collect_tasks(data_files, image_folders)

    done_keys = load_done_keys(args.output)
    tasks = [t for t in tasks if (t[0], t[1]) not in done_keys]

    print(f"[INFO] Remaining tasks: {len(tasks)}")

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:

        futures = [pool.submit(process_one_task, task) for task in tasks]
        
        for future in tqdm(as_completed(futures), total=len(tasks)):
            try:
                res = future.result() # 获取返回值
                if res['response'] is not None:   # 防止处理失败返回 None 的情况
                    append_jsonl(args.output, res)
            except Exception as e:
                print(f"任务出错: {e}")
            
    collect_results(args.output, args.position)
    
    


if __name__ == "__main__":
    main()
