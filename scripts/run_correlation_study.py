import json
import random
import os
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
#CURIOSITY_PATH = "data/generatedonly_cdrl_ragtruth_data.json"
CURIOSITY_PATH = "data/generatedonly_fewshot_ragtruth_data.json"
RESULTS_CSV = "results_correlation.csv"
OUTPUT_MODELS_DIR = "output/correlation_study"
TEMP_DATA_DIR = "data/temp_study"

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

def extract_metrics(eval_output):
    """
    Extracts Precision, Recall, and F1 for Hallucination Detection (Class 1) 
    from the QA task block.
    """
    blocks = eval_output.split("Task type: ")
    for block in blocks:
        if block.startswith("QA"):
            if "Hallucination Detection (Class 1):" in block:
                metrics = {}
                m_prec = re.search(r"Precision:\s*([0-9.]+)", block)
                if m_prec: metrics['precision'] = float(m_prec.group(1))

                m_rec = re.search(r"Recall:\s*([0-9.]+)", block)
                if m_rec: metrics['recall'] = float(m_rec.group(1))

                m_f1 = re.search(r"F1:\s*([0-9.]+)", block)
                if m_f1: metrics['f1'] = float(m_f1.group(1))
                
                return metrics
    return None

def worker(task, gpu_id, args, ragtruth_base, curiosity_pool):
    size, trial = task
    
    print(f"\n>>> [GPU {gpu_id}] Starting Size={size}, Trial={trial}")

    # 1. Sampling (Consistent seed per trial to ensure subset variability)
    random.seed(trial + 2024) 
    if size > 0:
        sampled_curiosity = random.sample(curiosity_pool, min(size, len(curiosity_pool)))
    else:
        sampled_curiosity = []
    
    merged_dataset = ragtruth_base + sampled_curiosity
    
    temp_json_path = os.path.join(TEMP_DATA_DIR, f"train_s{size}_t{trial}.json")
    with open(temp_json_path, 'w') as f:
        json.dump(merged_dataset, f)
    
    # 2. Train
    model_tag = args.model.split('/')[-1]
    model_out = os.path.join(OUTPUT_MODELS_DIR, f"{model_tag}_s{size}_t{trial}")
    
    train_cmd = (
        f"python scripts/train.py "
        f"--ragtruth-path {temp_json_path} "
        f"--model-name {args.model} "
        f"--output-dir {model_out} "
        f"--batch-size {args.batch_size} "
        f"--epochs {args.epochs} "
        f"--learning-rate {args.learning_rate} "
        f"--seed 42"
    )
    run_cmd(train_cmd, gpu_id=gpu_id)
    
    # 3. Evaluate (on original RAGTruth test set)
    eval_cmd = (
        f"python scripts/evaluate.py "
        f"--model_path {model_out} "
        f"--data_path {RAGTRUTH_PATH} "
        f"--evaluation_type example_level"
    )
    eval_output = run_cmd(eval_cmd, gpu_id=gpu_id)
    
    # 4. Parse & Record
    metrics = extract_metrics(eval_output)
    if metrics:
        f1, prec, rec = metrics.get('f1'), metrics.get('precision'), metrics.get('recall')
        print(f"\n[GPU {gpu_id}] DONE: Size {size}, Trial {trial} -> F1: {f1}, Prec: {prec}, Rec: {rec}")
    else:
        f1, prec, rec = None, None, None
        print(f"\n[GPU {gpu_id}] WARNING: Could not extract metrics for Size {size}, Trial {trial}")
    
    with csv_lock:
        if os.path.exists(RESULTS_CSV):
            df = pd.read_csv(RESULTS_CSV)
        else:
            df = pd.DataFrame(columns=["size", "trial", "f1", "precision", "recall", "model_path", "epochs", "base_model"])
        
        new_row = {
            "size": size, "trial": trial, "f1": f1, "precision": prec, "recall": rec,
            "model_path": model_out, "epochs": args.epochs, "base_model": args.model
        }
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
        df.to_csv(RESULTS_CSV, index=False)
    
    # Cleanup
    if os.path.exists(temp_json_path):
        os.remove(temp_json_path)

def get_available_gpus():
    try:
        output = subprocess.check_output(["nvidia-smi", "-L"]).decode("utf-8")
        return len(output.strip().split("\n"))
    except:
        return 1

def main():
    parser = argparse.ArgumentParser(description="Multi-GPU Correlation Study (Tracking Prec/Rec/F1)")
    parser.add_argument("--sizes", type=int, nargs="+", default=[1, 500]) # [200, 400, 700, 1000]
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--model", type=str, default="answerdotai/ModernBERT-large")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--num-gpus", type=int, default=None, help="Number of GPUs to use")
    args = parser.parse_args()

    os.makedirs(OUTPUT_MODELS_DIR, exist_ok=True)
    os.makedirs(TEMP_DATA_DIR, exist_ok=True)

    # Detect GPUs
    num_detected = get_available_gpus()
    num_to_use = args.num_gpus if args.num_gpus is not None else num_detected
    print(f"Using {num_to_use} GPUs for parallel training.")

    # Load Data
    ragtruth_base = load_json(RAGTRUTH_PATH)
    curiosity_pool = load_jsonl(CURIOSITY_PATH)
    for item in curiosity_pool:
        item["split"] = "train"
        if "dataset" not in item:
            item["dataset"] = "curiosity_added"

    # Filter pending tasks
    pending_tasks = []
    if os.path.exists(RESULTS_CSV):
        df_existing = pd.read_csv(RESULTS_CSV)
    else:
        df_existing = pd.DataFrame()

    for size in args.sizes:
        for trial in range(args.trials):
            if not df_existing.empty:
                exists = not df_existing[
                    (df_existing['size'] == size) & 
                    (df_existing['trial'] == trial) & 
                    (df_existing['base_model'] == args.model)
                ].empty
                if exists: continue
            pending_tasks.append((size, trial))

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
            worker(task, gpu_id, args, ragtruth_base, curiosity_pool)
        finally:
            gpu_q.put(gpu_id)

    print(f"Starting {len(pending_tasks)} tasks on {num_to_use} workers...")
    with ThreadPoolExecutor(max_workers=num_to_use) as executor:
        executor.map(gpu_worker_wrapper, pending_tasks)

    print(f"\nAll requested runs completed. Final results in {RESULTS_CSV}")

if __name__ == "__main__":
    main()
