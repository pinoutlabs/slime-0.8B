"""Full L4 tasks. Partition generation only; validate and grade the complete set."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import re
from pathlib import Path

if __package__:
    from . import mmluAnswer
else:
    import mmluAnswer

counts = {"gpqa": 198, "gsm8k": 1319, "mmlupro": 12032, "mbpp": 378, "livecodebench": 1055, "mmlu32k": 14042}
diamondDigest = "41d1213cd7a4998605a26c2798500652572007161b3a92817ba46b35befcd305"


def gsmAnswer(text):
    # GSM8K's reference evaluator uses the first #### number, removing commas.
    match = re.search(r"#### (\-?[0-9\.\,]+)", text)
    return match[1].replace(",", "") if match else None


def gpqaJobs(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != diamondDigest:
        raise ValueError("expected the audited GPQA Diamond CSV, including original order")
    csv.field_size_limit(10**8)
    rng = random.Random(42)
    jobs = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            choices = [row["Correct Answer"]] + [row[f"Incorrect Answer {i}"] for i in range(1, 4)]
            order = list(range(4))
            rng.shuffle(order)
            options = "\n".join(f"{letter}. {choices[i].strip()}" for letter, i in zip("ABCD", order))
            prompt = ("Answer the following multiple choice question. Think step by step and put your final answer "
                      "inside \\boxed{}, using only the letter of the correct option.\n\n"
                      + row["Question"].strip() + "\n\n" + options)
            jobs.append(dict(id=row["Record ID"], category=row["High-level domain"], letters="ABCD",
                             gold="ABCD"[order.index(0)], userMessage=prompt))
    return jobs


def mmluJob(index, row):
    if not 0 <= row["answer"] < 4:
        raise ValueError("invalid MMLU choice")
    return dict(id=str(index), category=row["subject"], letters="ABCD", gold="ABCD"[row["answer"]],
                userMessage=mmluAnswer.prompt(row))


def proJob(row, examples):
    def formatQuestion(item):
        options = [s for s in item["options"] if s.strip() != "N/A"]
        letters = "ABCDEFGHIJ"[:len(options)]
        index = int(item["answer_index"])
        if not 2 <= len(options) <= 10 or not 0 <= index < len(options) or letters[index] != item["answer"]:
            raise ValueError("invalid MMLU-Pro choice mapping")
        block = "\n".join(f"{letter}. {option}" for letter, option in zip(letters, options))
        return f"Question: {item['question']}\nOptions:\n{block}\nAnswer: ", letters

    category = row["category"]
    if len(examples) != 5:
        raise ValueError(f"expected 5 MMLU-Pro validation examples for {category}")
    prompt = (f"The following are multiple choice questions (with answers) about {category}. "
              'Think step by step and then finish your answer with "the answer is (X)" '
              "where X is the correct letter choice.\n\n")
    for example in examples:
        question, _ = formatQuestion(example)
        prompt += question + example["cot_content"].removeprefix("A: ").strip() + "\n\n"
    question, letters = formatQuestion(row)
    return dict(id=str(row["question_id"]), category=category, letters=letters,
                gold=row["answer"], userMessage=prompt + question + "Let's think step by step.")


def liveJob(problem):
    prompt = "Write a Python solution to the following problem.\n\n" + problem.question_content
    if problem.starter_code:
        prompt += "\n\nUse the supplied interface:\n```python\n" + problem.starter_code + "\n```"
    else:
        prompt += "\n\nRead from standard input and write to standard output."
    prompt += "\nReturn the complete Python code inside a single ```python code block."
    return dict(id=f"{problem.platform}/{problem.question_id}", userMessage=prompt)


def liveCode(text):
    blocks = re.findall(r"```(?:python3?|py)?[ \t]*\r?\n(.*?)```", text, re.S | re.I)
    return (blocks[-1] if blocks else text).strip()


def loadJobs(bench):
    root = Path(os.environ["B"]) / "big-bench"
    problems = None
    if bench == "gpqa":
        jobs = gpqaJobs(root / "gpqa_diamond.csv")
    elif bench == "gsm8k":
        jobs = []
        with (root / "gsm8k-test.jsonl").open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                gold = gsmAnswer(row["answer"])
                if gold is None:
                    raise ValueError("missing GSM8K reference answer")
                jobs.append(dict(id=hashlib.sha256(row["question"].encode()).hexdigest(), gold=gold,
                                 userMessage=row["question"] + "\nSolve step by step. End with #### followed by "
                                 "a space and the numerical answer only."))
    elif bench == "mmlu32k":
        import pyarrow.parquet as pq

        rows = pq.read_table(os.getenv("MMLU_PARQUET", root.parent / "mmlu/test.parquet")).to_pylist()
        if len({row["subject"] for row in rows}) != 57:
            raise ValueError("expected all 57 MMLU subjects")
        jobs = [mmluJob(i, row) for i, row in enumerate(rows)]
    elif bench == "mmlupro":
        from datasets import load_dataset

        data = load_dataset("TIGER-Lab/MMLU-Pro")
        examples = {}
        for row in data["validation"]:
            examples.setdefault(row["category"], []).append(row)
        jobs = [proJob(row, examples[row["category"]]) for row in data["test"]]
    elif bench == "mbpp":
        from evalplus.data import get_mbpp_plus

        jobs = [dict(id=taskId, entryPoint=row["entry_point"],
                     userMessage=f"Write a Python function named {row['entry_point']}. "
                     "Return only valid Python code implementing the function.\n\n" + row["prompt"])
                for taskId, row in get_mbpp_plus().items()]
    elif bench == "livecodebench":
        from lcb_runner.benchmarks.code_generation import load_code_generation_dataset

        problems = list(load_code_generation_dataset(release_version="release_v6"))
        jobs = [liveJob(problem) for problem in problems]
    else:
        raise ValueError(bench)
    if len(jobs) != counts[bench] or len({job["id"] for job in jobs}) != len(jobs):
        raise ValueError(f"expected {counts[bench]} unique {bench} tasks, got {len(jobs)} rows")
    return jobs, problems


def gradeCode(rb, bench, rows, problems, samplesPath):
    if bench == "mbpp":
        for row in rows:
            row["solution"] = rb.extractPythonCode(row["gradedText"], row["entryPoint"]).strip()
        rb.atomicWriteJsonl(samplesPath, [{"task_id": row["id"], "solution": row["solution"]} for row in rows])
        results = rb.runEvalPlus(samplesPath, "mbpp")["perTask"]
        for row in rows:
            row.update(results[row["id"]])
            row["correct"] = row["plusPass"]
        return

    from lcb_runner.evaluation import codegen_metrics

    for row in rows:
        row["solution"] = liveCode(row["gradedText"])
    samples = [problem.get_evaluation_sample() for problem in problems]
    metrics, results, *_ = codegen_metrics(samples, [[row["solution"]] for row in rows],
                                         num_process_evaluate=4, timeout=6)
    if len(results) != len(rows):
        raise RuntimeError("LiveCodeBench returned incomplete execution results")
    for index, row in enumerate(rows):
        tests, = results[index]
        row["correct"] = bool(len(tests)) and all(status > 0 for status in tests)
    if abs(float(metrics["pass@1"]) - rb.meanBool([row["correct"] for row in rows])) > 1e-8:
        raise RuntimeError("LiveCodeBench pass@1 mismatch")


def digestJobs(jobs):
    return hashlib.sha256(json.dumps(jobs, sort_keys=True).encode()).hexdigest()


def merge(rb, bench, paths, outputDir, loaded=None):
    jobs, problems = loaded if loaded is not None else loadJobs(bench)
    digest = digestJobs(jobs)
    records = {}
    identity = None
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            header = json.loads(next(handle))
            if identity is None:
                identity = header["identity"]
            if (header["identity"] != identity or identity["datasetDigest"] != digest
                    or identity["benchmark"] != bench or identity["shards"] != len(paths)):
                raise ValueError("mixed or incomplete shard set")
            shard = header["shard"]
            if not 0 <= shard < len(paths):
                raise ValueError("invalid shard number")
            for line in handle:
                record = json.loads(line)
                index = record["index"]
                if (not 0 <= index < len(jobs) or index % len(paths) != shard or index in records
                        or record["id"] != jobs[index]["id"] or record.get("error")
                        or record.get("truncated") or record["stopType"] == "error"):
                    raise ValueError(f"inconsistent or failed row {index}")
                records[index] = record
    if len(records) != len(jobs):
        raise ValueError("missing generations")
    name = identity["modelName"]
    if Path(name).name != name:
        raise ValueError("invalid model name")
    rows = []
    for index, job in enumerate(jobs):
        row = {**job, **records[index]}
        row["gradedText"] = rb.stripThinkBlocks(row["rawText"], identity["thinking"])
        if "gold" in job:
            text = row["gradedText"]
            if bench == "gsm8k":
                row["extracted"] = gsmAnswer(text)
            else:
                row["extracted"] = mmluAnswer.extract(text, job["letters"], legacy=bench == "mmlu32k")[0]
            row["correct"] = row["extracted"] == job["gold"]
        rows.append(row)
    if bench in ("mbpp", "livecodebench"):
        gradeCode(rb, bench, rows, problems, outputDir / f"{name}_{bench}_samples.jsonl")
    correct = sum(row["correct"] for row in rows)
    tokens = rb.tokenStats([row["nTokens"] for row in rows])
    summary = dict(identity, n=len(rows), nCorrect=correct, accuracy=correct / len(rows), errors=0,
                   hitLimit=sum(row["hitLimit"] for row in rows), tokens=tokens, avgTokens=tokens["avg"],
                   emptyAnswers=sum(not row["gradedText"].strip() for row in rows))
    if bench == "mbpp":
        summary.update(basePassAt1=rb.meanBool([row["basePass"] for row in rows]), plusPassAt1=summary["accuracy"])
    elif bench == "livecodebench":
        summary["pass@1"] = summary["accuracy"]
    else:
        summary["unparseable"] = sum(row["extracted"] is None for row in rows)
    rb.writeBenchmarkOutputs(outputDir, name, bench, summary, rows)
    return summary


def run(rb, bench, tokenizer, args, outputDir):
    jobs, problems = loadJobs(bench)
    shard, shards = int(os.getenv("EVAL_SHARD", "0")), int(os.getenv("EVAL_SHARDS", "1"))
    if args.limit is not None or not 0 <= shard < shards <= len(jobs):
        raise ValueError("full dataset required; check shard and shard count")
    identity = dict(rb.runIdentity, benchmark=bench, modelName=args.modelName,
                    datasetDigest=digestJobs(jobs), shards=shards)
    selected = [dict(job, index=i) for i, job in enumerate(jobs) if i % shards == shard]
    generated = rb.generateBatch(tokenizer, selected, 32768, args.thinking, progressEvery=50, progressLabel=bench)
    path = outputDir / f"{args.modelName}_{bench}.part{shard}-of-{shards}.jsonl"
    keys = ("index", "id", "rawText", "nTokens", "stopType", "hitLimit", "error")
    rb.atomicWriteJsonl(path, [{"identity": identity, "shard": shard}] +
                       [{key: row[key] for key in keys} for row in generated])
    if shards > 1:
        print(f"Generation only: {path}; merge all {shards} shards before grading", flush=True)
        return {"part": str(path), "n": len(selected)}
    return merge(rb, bench, [path], outputDir, (jobs, problems))


if __name__ == "__main__":
    import run_big_benchmarks as rb

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--merge", choices=counts, required=True)
    parser.add_argument("--output-dir", dest="outputDir", type=Path, required=True)
    parser.add_argument("parts", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps(merge(rb, args.merge, args.parts, args.outputDir), indent=2))
