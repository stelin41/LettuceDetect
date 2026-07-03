#!/usr/bin/env python3
import argparse
import glob
import os
import re
from dataclasses import dataclass
from typing import Dict, Optional, Tuple, List

import pandas as pd


# Canonical headings for "paper-style" wide table (RAGTruth-like)
TASK_CANON = {
    "qa": "QUESTION ANSWERING",
    "question": "QUESTION ANSWERING",
    "questionanswering": "QUESTION ANSWERING",
    "question_answering": "QUESTION ANSWERING",
    "data2txt": "DATA-TO-TEXT WRITING",
    "data2text": "DATA-TO-TEXT WRITING",
    "data-to-text": "DATA-TO-TEXT WRITING",
    "summary": "SUMMARIZATION",
    "summarization": "SUMMARIZATION",
}

PAPER_TASKS = ["QUESTION ANSWERING", "DATA-TO-TEXT WRITING", "SUMMARIZATION", "OVERALL"]
PAPER_COLS = ["Prec.", "Rec.", "F1", "Supp P.", "Supp R.", "Supp F1", "AUROC"]


@dataclass
class Metrics:
    precision: Optional[float] = None
    recall: Optional[float] = None
    f1: Optional[float] = None
    supp_precision: Optional[float] = None
    supp_recall: Optional[float] = None
    supp_f1: Optional[float] = None
    auroc: Optional[float] = None


def safe_float(x: str) -> Optional[float]:
    try:
        return float(x)
    except Exception:
        return None


def canon_task(raw: str) -> str:
    k = re.sub(r"[^a-z0-9]+", "", raw.strip().lower())
    return TASK_CANON.get(k, raw.strip())


def parse_header_kv(text: str) -> Dict[str, str]:
    out = {}
    for line in text.splitlines():
        if line.strip() == "----":
            break
        if "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def parse_log_file(path: str) -> Tuple[Dict[str, str], Dict[str, Metrics]]:
    txt = open(path, "r", encoding="utf-8", errors="ignore").read()
    meta = parse_header_kv(txt)

    # Fallbacks for older logs
    base = os.path.basename(path)
    if "RUN_NAME" not in meta:
        meta["RUN_NAME"] = base.split("__")[0]
    if "DATA_NAME" not in meta:
        if "__ragtruth" in base:
            meta["DATA_NAME"] = "ragtruth"
        elif "__ragbench" in base:
            meta["DATA_NAME"] = "ragbench"
        else:
            meta["DATA_NAME"] = "unknown"

    # Parse per "Task type: X" block and extract Class 1 and Class 0 metrics
    task_blocks = re.split(r"(?m)^\s*Task type:\s*", txt)
    metrics_by_task: Dict[str, Metrics] = {}

    for block in task_blocks[1:]:
        first_line, *rest = block.splitlines()
        raw_task = first_line.strip()
        task = canon_task(raw_task)

        btxt = "\n".join(rest)

        # Class 1 (Hallucination)
        p = re.search(r"(?i)Hallucination Detection\s*\(Class\s*1\).*?Precision:\s*([0-9.]+)", btxt, re.S)
        r = re.search(r"(?i)Hallucination Detection\s*\(Class\s*1\).*?Recall:\s*([0-9.]+)", btxt, re.S)
        f = re.search(r"(?i)Hallucination Detection\s*\(Class\s*1\).*?F1:\s*([0-9.]+)", btxt, re.S)
        
        # Class 0 (Supported)
        sp = re.search(r"(?i)Supported Content\s*\(Class\s*0\).*?Precision:\s*([0-9.]+)", btxt, re.S)
        sr = re.search(r"(?i)Supported Content\s*\(Class\s*0\).*?Recall:\s*([0-9.]+)", btxt, re.S)
        sf = re.search(r"(?i)Supported Content\s*\(Class\s*0\).*?F1:\s*([0-9.]+)", btxt, re.S)
        
        a = re.search(r"(?i)AUROC:\s*([0-9.]+)", btxt)

        m = metrics_by_task.get(task, Metrics())
        if p: m.precision = safe_float(p.group(1))
        if r: m.recall = safe_float(r.group(1))
        if f: m.f1 = safe_float(f.group(1))
        if sp: m.supp_precision = safe_float(sp.group(1))
        if sr: m.supp_recall = safe_float(sr.group(1))
        if sf: m.supp_f1 = safe_float(sf.group(1))
        if a: m.auroc = safe_float(a.group(1))

        # Only store if at least one metric exists (prevents junk tasks)
        if any(v is not None for v in [m.precision, m.recall, m.f1, m.supp_precision, m.supp_recall, m.supp_f1, m.auroc]):
            metrics_by_task[task] = m

    return meta, metrics_by_task


def mean_or_none(vals: List[Optional[float]]) -> Optional[float]:
    vv = [v for v in vals if v is not None]
    return (sum(vv) / len(vv)) if vv else None


def compute_dataset_overall(metrics_by_task: Dict[str, Metrics]) -> Metrics:
    """
    Prefer "whole dataset" if present (ragbench).
    Otherwise:
      - if canonical paper tasks exist (ragtruth), average those
      - else average across all tasks present
    """
    # 1) Prefer ragbench’s explicit overall
    for key in ["whole dataset", "Whole dataset", "WHOLE DATASET"]:
        if key in metrics_by_task:
            return metrics_by_task[key]

    # 2) If ragtruth-like tasks exist, average them
    canonical_present = [t for t in ["QUESTION ANSWERING", "DATA-TO-TEXT WRITING", "SUMMARIZATION"] if t in metrics_by_task]
    if canonical_present:
        return Metrics(
            precision=mean_or_none([metrics_by_task[t].precision for t in canonical_present]),
            recall=mean_or_none([metrics_by_task[t].recall for t in canonical_present]),
            f1=mean_or_none([metrics_by_task[t].f1 for t in canonical_present]),
            supp_precision=mean_or_none([metrics_by_task[t].supp_precision for t in canonical_present]),
            supp_recall=mean_or_none([metrics_by_task[t].supp_recall for t in canonical_present]),
            supp_f1=mean_or_none([metrics_by_task[t].supp_f1 for t in canonical_present]),
            auroc=mean_or_none([metrics_by_task[t].auroc for t in canonical_present]),
        )

    # 3) Fallback: average across all tasks
    tasks = list(metrics_by_task.keys())
    return Metrics(
        precision=mean_or_none([metrics_by_task[t].precision for t in tasks]),
        recall=mean_or_none([metrics_by_task[t].recall for t in tasks]),
        f1=mean_or_none([metrics_by_task[t].f1 for t in tasks]),
        supp_precision=mean_or_none([metrics_by_task[t].supp_precision for t in tasks]),
        supp_recall=mean_or_none([metrics_by_task[t].supp_recall for t in tasks]),
        supp_f1=mean_or_none([metrics_by_task[t].supp_f1 for t in tasks]),
        auroc=mean_or_none([metrics_by_task[t].auroc for t in tasks]),
    )


def to_markdown_percent(df: pd.DataFrame, drop_auroc_in_md: bool = True) -> str:
    show = df.copy()
    if drop_auroc_in_md and "AUROC" in show.columns:
        show = show.drop(columns=["AUROC"])

    def to_pct(x):
        if pd.isna(x):
            return ""
        return f"{x*100:.2f}"

    show_fmt = show.apply(lambda col: col.map(to_pct))
    return show_fmt.to_markdown()


def write_table_bundle(df: pd.DataFrame, base: str, markdown_percent: bool = True) -> None:
    os.makedirs(os.path.dirname(base), exist_ok=True)
    df.to_csv(base + ".csv", float_format="%.6f")
    df.to_csv(base + ".tsv", sep="\t", float_format="%.6f")

    if markdown_percent:
        md = to_markdown_percent(df, drop_auroc_in_md=False)
    else:
        md = df.to_markdown()

    with open(base + ".md", "w", encoding="utf-8") as f:
        f.write(md + "\n")

    print("\n" + "=" * 80)
    print(os.path.basename(base))
    print("=" * 80)
    print(md)


def build_overall_table(rows: List[Tuple[Dict[str, str], Dict[str, Metrics]]]) -> Dict[str, pd.DataFrame]:
    """
    dataset -> df with rows=run, cols=[Prec,Rec,F1,Supp P,Supp R,Supp F1,AUROC] for dataset-level overall.
    """
    by_dataset: Dict[str, List[Tuple[str, Metrics]]] = {}
    for meta, mbt in rows:
        ds = meta.get("DATA_NAME", "unknown")
        run = meta.get("RUN_NAME", "unknown")
        overall = compute_dataset_overall(mbt)
        by_dataset.setdefault(ds, []).append((run, overall))

    out: Dict[str, pd.DataFrame] = {}
    for ds, items in by_dataset.items():
        items.sort(key=lambda x: x[0])
        data = []
        idx = []
        for run, m in items:
            idx.append(run)
            data.append({
                "Prec.": m.precision, "Rec.": m.recall, "F1": m.f1,
                "Supp P.": m.supp_precision, "Supp R.": m.supp_recall, "Supp F1": m.supp_f1,
                "AUROC": m.auroc
            })
        out[ds] = pd.DataFrame(data, index=idx)
    return out


def build_by_task_table(rows: List[Tuple[Dict[str, str], Dict[str, Metrics]]]) -> Dict[str, pd.DataFrame]:
    """
    dataset -> df with rows=run::task, cols=[Prec,Rec,F1,Supp P,Supp R,Supp F1,AUROC].
    """
    by_dataset: Dict[str, List[Tuple[str, str, Metrics]]] = {}
    for meta, mbt in rows:
        ds = meta.get("DATA_NAME", "unknown")
        run = meta.get("RUN_NAME", "unknown")
        for task, m in mbt.items():
            by_dataset.setdefault(ds, []).append((run, task, m))

    out: Dict[str, pd.DataFrame] = {}
    for ds, items in by_dataset.items():
        items.sort(key=lambda x: (x[0], x[1]))
        idx = []
        data = []
        for run, task, m in items:
            idx.append(f"{run}::{task}")
            data.append({
                "Prec.": m.precision, "Rec.": m.recall, "F1": m.f1,
                "Supp P.": m.supp_precision, "Supp R.": m.supp_recall, "Supp F1": m.supp_f1,
                "AUROC": m.auroc
            })
        out[ds] = pd.DataFrame(data, index=idx)
    return out


def build_paper_wide_if_possible(rows: List[Tuple[Dict[str, str], Dict[str, Metrics]]]) -> Dict[str, pd.DataFrame]:
    """
    Only for datasets where canonical tasks exist (ragtruth-like).
    dataset -> wide multiindex df for screenshot-style comparison.
    """
    out: Dict[str, pd.DataFrame] = {}

    # group
    by_dataset: Dict[str, List[Tuple[str, Dict[str, Metrics]]]] = {}
    for meta, mbt in rows:
        ds = meta.get("DATA_NAME", "unknown")
        run = meta.get("RUN_NAME", "unknown")
        by_dataset.setdefault(ds, []).append((run, mbt))

    for ds, items in by_dataset.items():
        # detect if canonical tasks exist in at least one run
        has_canonical = False
        for _, mbt in items:
            if any(t in mbt for t in ["QUESTION ANSWERING", "DATA-TO-TEXT WRITING", "SUMMARIZATION"]):
                has_canonical = True
                break
        if not has_canonical:
            continue

        items.sort(key=lambda x: x[0])
        records = []
        idx = []
        for run, mbt in items:
            idx.append(run)
            # compute OVERALL same rule as ragtruth canonical mean
            overall = compute_dataset_overall(mbt)
            mbt2 = dict(mbt)
            mbt2["OVERALL"] = overall

            rec = {}
            for task in PAPER_TASKS:
                m = mbt2.get(task, Metrics())
                rec[(task, "Prec.")] = m.precision
                rec[(task, "Rec.")] = m.recall
                rec[(task, "F1")] = m.f1
                rec[(task, "Supp P.")] = m.supp_precision
                rec[(task, "Supp R.")] = m.supp_recall
                rec[(task, "Supp F1")] = m.supp_f1
                rec[(task, "AUROC")] = m.auroc
            records.append(rec)

        df = pd.DataFrame.from_records(records, index=idx)
        df.columns = pd.MultiIndex.from_tuples(df.columns)

        col_order = []
        for task in PAPER_TASKS:
            for met in PAPER_COLS:
                col_order.append((task, met))
        df = df.reindex(columns=pd.MultiIndex.from_tuples(col_order))
        out[ds] = df

    return out


def paper_md(df: pd.DataFrame) -> str:
    # drop AUROC from display and percent-format
    show = df.copy()
    show = show.loc[:, [c for c in show.columns if c[1] != "AUROC"]]

    def to_pct(x):
        if pd.isna(x):
            return ""
        return f"{x*100:.2f}"

    show_fmt = show.apply(lambda col: col.map(to_pct))
    show_fmt.columns = [f"{a} | {b}" for a, b in show_fmt.columns]
    return show_fmt.to_markdown()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log_glob", required=True, help='Glob for logs, e.g. "logs/*.log"')
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    paths = sorted(glob.glob(args.log_glob))
    if not paths:
        raise SystemExit(f"No logs found for glob: {args.log_glob}")

    rows = [parse_log_file(p) for p in paths]

    os.makedirs(args.out_dir, exist_ok=True)

    # 1) Dataset-level overall per run (compact comparison)
    overall_tables = build_overall_table(rows)
    for ds, df in overall_tables.items():
        base = os.path.join(args.out_dir, f"summary__{ds}")
        write_table_bundle(df, base, markdown_percent=True)

    # 2) By-task/subset table (debug + ragbench analysis)
    by_task_tables = build_by_task_table(rows)
    for ds, df in by_task_tables.items():
        base = os.path.join(args.out_dir, f"summary__{ds}__by_task")
        write_table_bundle(df, base, markdown_percent=True)

    # 3) Paper-style wide table where possible (ragtruth-like)
    paper_tables = build_paper_wide_if_possible(rows)
    for ds, df in paper_tables.items():
        base = os.path.join(args.out_dir, f"summary__{ds}__paper")
        # exports: csv/tsv wide, md in percent
        df.to_csv(base + ".csv", float_format="%.6f")
        df.to_csv(base + ".tsv", sep="\t", float_format="%.6f")
        md = paper_md(df)
        with open(base + ".md", "w", encoding="utf-8") as f:
            f.write(md + "\n")
        print("\n" + "=" * 80)
        print(os.path.basename(base))
        print("=" * 80)
        print(md)


if __name__ == "__main__":
    main()