#!/usr/bin/env python3
"""Download the locally stored benchmark inputs from their original datasets."""
import argparse
import json
from pathlib import Path

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work-dir", type=Path, default=Path("eval-work"))
    p.add_argument("--benchmark", choices=["gsm8k", "mmlu", "gpqa"], required=True)
    p.add_argument("--gpqa-csv", type=Path, help="Path to the original GPQA Diamond CSV")
    a = p.parse_args()
    root = a.work_dir.expanduser().resolve()
    (root / "big-bench").mkdir(parents=True, exist_ok=True)
    if a.benchmark == "gsm8k":
        from datasets import load_dataset
        data = load_dataset("openai/gsm8k", "main", split="test")
        dest = root / "big-bench" / "gsm8k-test.jsonl"
        with dest.open("w", encoding="utf-8") as f:
            for row in data:
                f.write(json.dumps(dict(row), ensure_ascii=False) + "\n")
    elif a.benchmark == "mmlu":
        from datasets import load_dataset
        data = load_dataset("cais/mmlu", "all", split="test")
        dest = root / "mmlu" / "test.parquet"
        dest.parent.mkdir(parents=True, exist_ok=True)
        data.to_parquet(str(dest))
    else:
        import shutil
        from suite import gpqaJobs
        if not a.gpqa_csv:
            p.error("GPQA is gated. Obtain the original CSV from Idavidrein/gpqa and pass --gpqa-csv.")
        gpqaJobs(a.gpqa_csv)
        dest = root / "big-bench" / "gpqa_diamond.csv"
        if a.gpqa_csv.resolve() != dest.resolve():
            shutil.copyfile(a.gpqa_csv, dest)
    print(dest)

if __name__ == "__main__":
    main()
