import json
import random
import os
import copy
import subprocess
import pandas as pd
import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import queue
import threading
import re

# Paths relative to LettuceDetect root
RAGTRUTH_PATH = "data/ragtruth/ragtruth_data.json"

CDRL_PATH = "data/generatedonly_cdrl_ragtruth_data.json"
FEWSHOT_PATH = "data/generatedonly_fewshot_ragtruth_data.json"

RESULTS_CSV = "results_cdrl.csv"
OUTPUT_MODELS_DIR = "output/results_cdrl"
TEMP_DATA_DIR = "data/temp_results_cdrl"

# Lock for thread-safe CSV writing
csv_lock = threading.Lock()

def load_jsonl(path):
    with open(path, 'r') as f:
        return [json.loads(line) for line in f]

def load_json(path):
    with open(path, 'r') as f:
        return json.load(f)

def run_cmd(cmd, gpu_id=None):
    env = os.environ.copy()
    if gpu_id is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    
    prefix = f"[GPU {gpu_id}] " if gpu_id is not None else "[EXEC] "
    print(f"\n{prefix}{cmd}")
    
    process = subprocess.Popen(
        cmd, 
        shell=True, 
        stdout=subprocess.PIPE, 
        stderr=subprocess.STDOUT, 
        text=True,
        env=env,
        bufsize=1,
        universal_newlines=True
    )
    
    output = []
    for line in process.stdout:
        # Stream epoch progress and key metrics to console
        if any(x in line for x in ["Epoch", "Step", "F1:", "Precision:", "Recall:", "Loss:", "Task type:"]):
            print(f"{prefix}{line.strip()}")
        output.append(line)
    
    process.wait()
    return "".join(output)

def extract_metrics(eval_output, class_id=0):
    """
    Extract metrics from the QA task block.

    supported recall = recall of Supported Content (Class 0)
    """
    task_match = re.search(
        r"Task type:\s*QA\b(.*?)(?=\nTask type:|\Z)",
        eval_output,
        re.S
    )
    if not task_match:
        return None

    qa_block = task_match.group(1)

    if class_id == 0:
        label = r"Supported Content \(Class 0\)"
    elif class_id == 1:
        label = r"Hallucination Detection \(Class 1\)"
    else:
        raise ValueError(f"Unsupported class_id: {class_id}")

    metric_match = re.search(
        rf"{label}:\s*"
        r"\n\s*Precision:\s*([0-9.]+)"
        r"\n\s*Recall:\s*([0-9.]+)"
        r"\n\s*F1:\s*([0-9.]+)",
        qa_block
    )

    if not metric_match:
        return None

    return {
        "precision": float(metric_match.group(1)),
        "recall": float(metric_match.group(2)),
        "f1": float(metric_match.group(3)),
    }

def prepare_item(item, split, dataset):
    item = copy.deepcopy(item)
    item["split"] = split
    if "dataset" not in item:
        item["dataset"] = dataset
    return item

def make_split(pool, rng, train_n=500, test_n=200, dataset="hard_negative"):
    selected = rng.sample(pool, train_n + test_n)
    train = [prepare_item(x, "train", dataset) for x in selected[:train_n]]
    test = [prepare_item(x, "test", dataset) for x in selected[train_n:]]
    return train, test

def worker(task, gpu_id, args, ragtruth_base, cdrl_pool, fewshot_pool):
    config, trial = task
    seed = args.seed_base + trial

    print(f"\n>>> [GPU {gpu_id}] Starting Config={config}, Trial={trial}, Seed={seed}")

    rng = random.Random(seed)

    cdrl_train, cdrl_test = make_split(
        cdrl_pool, rng, args.train_per_origin, args.test_per_origin, "cdrl_hard_negative"
    )
    fewshot_train, fewshot_test = make_split(
        fewshot_pool, rng, args.train_per_origin, args.test_per_origin, "fewshot_hard_negative"
    )

    if config == "fewshot":
        added_train = fewshot_train
    elif config == "cdrl":
        added_train = cdrl_train
    elif config == "mix":
        added_train = cdrl_train + fewshot_train
    elif config == "original":
        added_train = []
    else:
        raise ValueError(f"Unknown config: {config}")

    model_tag = args.model.split("/")[-1]

    if config == "original":
        model_path = args.original_model
    else:
        merged_dataset = ragtruth_base + added_train

        temp_json_path = os.path.join(TEMP_DATA_DIR, f"train_{config}_t{trial}.json")
        with open(temp_json_path, "w") as f:
            json.dump(merged_dataset, f)

        model_path = os.path.join(OUTPUT_MODELS_DIR, f"{model_tag}_{config}_t{trial}")

        train_cmd = (
            f"python scripts/train.py "
            f"--ragtruth-path {temp_json_path} "
            f"--model-name {args.model} "
            f"--output-dir {model_path} "
            f"--batch-size {args.batch_size} "
            f"--epochs {args.epochs} "
            f"--learning-rate {args.learning_rate} "
            f"--seed {seed}"
        )
        run_cmd(train_cmd, gpu_id=gpu_id)

        if os.path.exists(temp_json_path):
            os.remove(temp_json_path)

    test_sets = {
        "test_cdrl": cdrl_test,
        "test_fewshot": fewshot_test,
    }

    for test_name, test_data in test_sets.items():
        temp_test_path = os.path.join(TEMP_DATA_DIR, f"{test_name}_{config}_t{trial}.json")
        with open(temp_test_path, "w") as f:
            json.dump(test_data, f)

        eval_cmd = (
            f"python scripts/evaluate.py "
            f"--model_path {model_path} "
            f"--data_path {temp_test_path} "
            f"--evaluation_type example_level"
        )
        eval_output = run_cmd(eval_cmd, gpu_id=gpu_id)

        metrics = extract_metrics(eval_output, class_id=0)

        if metrics:
            f1 = metrics.get("f1")
            prec = metrics.get("precision")
            rec = metrics.get("recall")
            print(
                f"\n[GPU {gpu_id}] DONE: {config}, Trial {trial}, {test_name} "
                f"-> Supported Recall: {rec}, Prec: {prec}, F1: {f1}"
            )
        else:
            f1, prec, rec = None, None, None
            print(f"\n[GPU {gpu_id}] WARNING: Could not extract Class 0 metrics for {config}, {test_name}, Trial {trial}")

        with csv_lock:
            if os.path.exists(RESULTS_CSV):
                df = pd.read_csv(RESULTS_CSV)
            else:
                df = pd.DataFrame(columns=[
                    "config", "trial", "seed", "test_set",
                    "supported_recall", "supported_precision", "supported_f1",
                    "model_path", "epochs", "base_model"
                ])

            new_row = {
                "config": config,
                "trial": trial,
                "seed": seed,
                "test_set": test_name,
                "supported_recall": rec,
                "supported_precision": prec,
                "supported_f1": f1,
                "model_path": model_path,
                "epochs": args.epochs,
                "base_model": args.original_model if config == "original" else args.model,
            }

            df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
            df.to_csv(RESULTS_CSV, index=False)

        if os.path.exists(temp_test_path):
            os.remove(temp_test_path)

def get_available_gpus():
    try:
        output = subprocess.check_output(["nvidia-smi", "-L"]).decode("utf-8")
        return len(output.strip().split("\n"))
    except:
        return 1

def main():
    parser = argparse.ArgumentParser(description="Table 5.3 with 10 seeds")
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--model", type=str, default="answerdotai/ModernBERT-base")
    parser.add_argument("--original-model", type=str, default="KRLabsOrg/lettucedect-large-modernbert-en-v1")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--num-gpus", type=int, default=None)
    parser.add_argument("--seed-base", type=int, default=2024)
    parser.add_argument("--train-per-origin", type=int, default=500)
    parser.add_argument("--test-per-origin", type=int, default=200)
    parser.add_argument("--configs", type=str, nargs="+", default=["original", "fewshot", "cdrl", "mix"],
                        choices=["original", "fewshot", "cdrl", "mix"])
    args = parser.parse_args()

    os.makedirs(OUTPUT_MODELS_DIR, exist_ok=True)
    os.makedirs(TEMP_DATA_DIR, exist_ok=True)

    # Detect GPUs
    num_detected = get_available_gpus()
    num_to_use = args.num_gpus if args.num_gpus is not None else num_detected
    print(f"Using {num_to_use} GPUs for parallel training.")

    # Load Data
    ragtruth_base = load_json(RAGTRUTH_PATH)
    cdrl_pool = load_jsonl(CDRL_PATH)
    fewshot_pool = load_jsonl(FEWSHOT_PATH)

    # Filter pending tasks
    pending_tasks = []
    if os.path.exists(RESULTS_CSV):
        df_existing = pd.read_csv(RESULTS_CSV)
    else:
        df_existing = pd.DataFrame()

    for config in args.configs:
        for trial in range(args.trials):
            if not df_existing.empty:
                done_rows = df_existing[
                    (df_existing["config"] == config) &
                    (df_existing["trial"] == trial)
                ]
                done_tests = set(done_rows["test_set"].dropna().tolist())
                if {"test_cdrl", "test_fewshot"}.issubset(done_tests):
                    continue

            pending_tasks.append((config, trial))

    if not pending_tasks:
        print("All tasks already completed.")
        return

    # Multi-GPU Orchestration
    gpu_q = queue.Queue()
    for i in range(num_to_use):
        gpu_q.put(i)

    def gpu_worker_wrapper(task):
        gpu_id = gpu_q.get()
        try:
            worker(task, gpu_id, args, ragtruth_base, cdrl_pool, fewshot_pool)
        finally:
            gpu_q.put(gpu_id)

    print(f"Starting {len(pending_tasks)} tasks on {num_to_use} workers...")
    with ThreadPoolExecutor(max_workers=num_to_use) as executor:
        executor.map(gpu_worker_wrapper, pending_tasks)

    print(f"\nAll requested runs completed. Final results in {RESULTS_CSV}")

if __name__ == "__main__":
    main()
