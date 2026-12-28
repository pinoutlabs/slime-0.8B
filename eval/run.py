#!/usr/bin/env python3
"""Run one slime-0.8B benchmark with greedy decoding and a 32,768-token limit."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
BENCHMARKS = ["humanevalplus", "mbpp", "math500", "gsm8k", "ifeval", "gpqa", "mmlu", "mmlupro", "livecodebench"]

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--benchmark", required=True, choices=BENCHMARKS)
    p.add_argument("--gguf", required=True, type=Path)
    p.add_argument("--tokenizer-dir", required=True, type=Path)
    p.add_argument("--work-dir", type=Path, default=Path("eval-work"))
    p.add_argument("--llama-server", default="llama-server")
    p.add_argument("--parallel", type=int, default=8)
    p.add_argument("--port", type=int, default=8081)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--thinking", action="store_true")
    mode.add_argument("--no-thinking", action="store_true")
    a = p.parse_args()
    if a.parallel < 1:
        p.error("--parallel must be positive")
    gguf = a.gguf.expanduser().resolve()
    tok = a.tokenizer_dir.expanduser().resolve()
    if not gguf.is_file():
        p.error(f"GGUF not found: {gguf}")
    if not (tok / "tokenizer_config.json").is_file():
        p.error(f"tokenizer_config.json not found in {tok}")
    server = shutil.which(a.llama_server)
    if not server:
        p.error(f"llama-server not found: {a.llama_server}")
    work = a.work_dir.expanduser().resolve()
    bench = "mmlu32k" if a.benchmark == "mmlu" else a.benchmark
    name = "slime-0.8B-" + ("thinking" if a.thinking else "nonthinking")
    out = work / "results" / name / a.benchmark
    out.mkdir(parents=True, exist_ok=True)
    (work / "big-bench").mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(B=str(work), EVAL_CONTEXT=env.get("EVAL_CONTEXT", "49152"),
               EVAL_SAMPLED="0", PYTHONDONTWRITEBYTECODE="1")
    env.pop("MATH500_SCREEN", None)
    if bench == "mmlu32k":
        env.setdefault("MMLU_PARQUET", str(work / "mmlu" / "test.parquet"))
    cmd = [sys.executable, str(HERE / "record.py"), bench,
           "--model-name", name, "--gguf", str(gguf), "--tokenizer-dir", str(tok),
           "--output-dir", str(out), "--benchmarks", bench,
           "--parallel", str(a.parallel), "--port", str(a.port),
           "--llama-server", str(Path(server).resolve())]
    if a.thinking:
        cmd.append("--thinking")
    return subprocess.call(cmd, env=env)

if __name__ == "__main__":
    sys.exit(main())
