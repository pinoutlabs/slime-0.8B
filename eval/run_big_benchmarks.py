#!/usr/bin/env python3
"""High-throughput batched external benchmark runner for Qwen GGUF models via llama-server."""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import statistics
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import requests
from requests.adapters import HTTPAdapter

if __package__:
    from . import suite
    from .mmluAnswer import answerText, extract
else:
    import suite
    from mmluAnswer import answerText, extract

contextPerSlot = int(os.environ.get("EVAL_CONTEXT", "34816"))
runIdentity = {}
BENCHMARK_ORDER = ("humanevalplus", "math500", "ifeval", "mmlu_pro", *suite.counts)
BENCHMARK_MAX_NEW_TOKENS = {
    "humanevalplus": 1024,
    "math500": 2048,
    "ifeval": 1024,
    "mmlu_pro": 1024,
    **dict.fromkeys(suite.counts, 32768),
}
MMLU_LETTERS = "ABCDEFGHIJ"
MMLU_CHECKPOINT_EVERY = 1000
HEALTH_TIMEOUT_S = 180.0
COMPLETION_TIMEOUT_S = 600.0
COMPLETION_RETRIES = 3
EVALPLUS_TIMEOUT_S = 1800.0
PASS_STATUS = "pass"

PYTHON_FENCE_RE = re.compile(
    r"```(?:python|py)\s*\n(.*?)```",
    re.DOTALL | re.IGNORECASE,
)
GENERIC_FENCE_RE = re.compile(r"```[^\n`]*\n(.*?)```", re.DOTALL)
IMPORT_LINE_RE = re.compile(r"^(?:from\s+\S+\s+import\s+.+|import\s+.+)$")
FINAL_ANSWER_LINE_RE = re.compile(
    r"(?:final\s+answer|the\s+answer\s+is|answer)\s*(?:is|:)?\s*(.+)$",
    re.IGNORECASE,
)
MATH_INLINE_RE = re.compile(r"\$\$(.+?)\$\$|\$(.+?)\$", re.DOTALL)

threadLocal = threading.local()
activeParallel = 1
completionUrl = ""
healthUrl = ""


def parseArgs(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run official external benchmarks against a llama-server GGUF model.",
    )
    parser.add_argument("--model-name", dest="modelName", required=True, help="Short model id, e.g. base, stA, stB")
    parser.add_argument("--gguf", required=True, help="Path to the GGUF model file")
    parser.add_argument("--tokenizer-dir", dest="tokenizerDir", required=True, help="Local Hugging Face tokenizer directory")
    parser.add_argument("--output-dir", dest="outputDir", required=True, help="Directory for summaries, predictions, and logs")
    parser.add_argument(
        "--llama-server",
        dest="llamaServer",
        default="llama-server",
        help="Path to llama-server binary",
    )
    parser.add_argument("--port", type=int, default=8081, help="llama-server listen port")
    parser.add_argument("--parallel", type=int, default=64, help="Initial llama-server slot count")
    parser.add_argument(
        "--benchmarks",
        default="humanevalplus,math500,ifeval,mmlu_pro",
        help="Comma-separated benchmark ids",
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on prompts per benchmark")
    parser.add_argument(
        "--thinking",
        action="store_true",
        default=False,
        help="Enable thinking mode in the chat template (default: non-thinking)",
    )
    return parser.parse_args(argv)


def parseBenchmarks(raw: str) -> list[str]:
    names = [part.strip() for part in raw.split(",") if part.strip()]
    if not names:
        raise ValueError("No benchmarks specified")
    unknown = [name for name in names if name not in BENCHMARK_MAX_NEW_TOKENS]
    if unknown:
        raise ValueError(f"Unknown benchmark(s): {', '.join(unknown)}")
    return names


def requireExistingPath(pathValue: str, label: str, expectDir: bool = False) -> Path:
    path = Path(pathValue).expanduser().resolve()
    if expectDir:
        if not path.is_dir():
            raise FileNotFoundError(f"{label} directory not found: {path}")
    elif not path.is_file():
        raise FileNotFoundError(f"{label} file not found: {path}")
    return path


def atomicWriteBytes(targetPath: Path, data: bytes) -> None:
    targetPath.parent.mkdir(parents=True, exist_ok=True)
    fd, tmpName = tempfile.mkstemp(prefix=f".{targetPath.name}.", suffix=".tmp", dir=str(targetPath.parent))
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmpName, targetPath)
    except Exception:
        try:
            os.unlink(tmpName)
        except OSError:
            pass
        raise


def atomicWriteJson(targetPath: Path, payload: Any) -> None:
    encoded = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=False) + "\n"
    atomicWriteBytes(targetPath, encoded.encode("utf-8"))


def atomicWriteJsonl(targetPath: Path, rows: Iterable[dict[str, Any]]) -> None:
    lines = [json.dumps(row, ensure_ascii=False) for row in rows]
    payload = ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")
    atomicWriteBytes(targetPath, payload)


def readJsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        return rows
    with path.open("r", encoding="utf-8") as handle:
        for lineNumber, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                rows.append(json.loads(text))
            except json.JSONDecodeError:
                print(f"[warn] skipping malformed JSONL line {lineNumber} in {path}", flush=True)
    return rows


def tokenStats(values: list[int]) -> dict[str, float]:
    if not values:
        return {"avg": 0.0, "median": 0.0, "min": 0, "max": 0, "total": 0}
    return {
        "avg": float(sum(values) / len(values)),
        "median": float(statistics.median(values)),
        "min": int(min(values)),
        "max": int(max(values)),
        "total": int(sum(values)),
    }


def meanBool(values: list[bool]) -> float:
    if not values:
        return 0.0
    return float(sum(1 for value in values if value) / len(values))


def stripThinkBlocks(text: str, thinking: bool = False) -> str:
    return answerText(text, thinking)


def flattenTokenIds(rendered: Any) -> list[int]:
    if rendered is None:
        raise ValueError("Chat template returned no tokens")
    if hasattr(rendered, "input_ids"):
        rendered = rendered["input_ids"]
    if hasattr(rendered, "tolist"):
        rendered = rendered.tolist()
    if isinstance(rendered, dict) and "input_ids" in rendered:
        rendered = rendered["input_ids"]
        if hasattr(rendered, "tolist"):
            rendered = rendered.tolist()
    if isinstance(rendered, list) and rendered and isinstance(rendered[0], list):
        rendered = rendered[0]
    if not isinstance(rendered, list):
        raise TypeError(f"Unsupported chat template output type: {type(rendered)!r}")
    return [int(tokenId) for tokenId in rendered]


def loadTokenizer(tokenizerDir: Path) -> Any:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        str(tokenizerDir),
        local_files_only=True,
        trust_remote_code=False,
        use_fast=True,
    )
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def renderPromptIds(tokenizer: Any, userMessage: str, thinking: bool) -> list[int]:
    messages = [{"role": "user", "content": userMessage}]
    kwargs = {
        "tokenize": True,
        "add_generation_prompt": True,
        "enable_thinking": thinking,
    }
    ids = flattenTokenIds(tokenizer.apply_chat_template(messages, **kwargs))
    suffix = "<|im_start|>assistant\n<think>\n" + ("" if thinking else "\n</think>\n\n")
    if not tokenizer.decode(ids[-32:], skip_special_tokens=False).endswith(suffix):
        raise ValueError(f"Unexpected Qwen chat template suffix for thinking={thinking}")
    return ids


def decodeGenerated(tokenizer: Any, tokens: list[int] | None, content: str) -> str:
    if tokens:
        return tokenizer.decode(tokens, skip_special_tokens=False)
    return content or ""


def generatedTokenCount(tokenizer: Any, resp: dict[str, Any], text: str) -> int:
    tokens = resp.get("tokens")
    if isinstance(tokens, list) and tokens:
        return len(tokens)
    timings = resp.get("timings") or {}
    predictedN = timings.get("predicted_n")
    if predictedN is not None:
        return int(predictedN)
    if resp.get("tokens_predicted") is not None:
        return int(resp["tokens_predicted"])
    return len(tokenizer.encode(text, add_special_tokens=False))


def getSession() -> requests.Session:
    session = getattr(threadLocal, "session", None)
    if session is None:
        session = requests.Session()
        poolSize = max(8, activeParallel + 16)
        adapter = HTTPAdapter(pool_connections=poolSize, pool_maxsize=poolSize, max_retries=0)
        session.mount("http://", adapter)
        session.mount("https://", adapter)
        threadLocal.session = session
    return session


def isTransientError(exc: Exception, statusCode: int | None = None) -> bool:
    if statusCode in {408, 409, 425, 429, 500, 502, 503, 504}:
        return True
    return isinstance(
        exc,
        (
            requests.exceptions.ConnectionError,
            requests.exceptions.Timeout,
            requests.exceptions.ChunkedEncodingError,
            requests.exceptions.ContentDecodingError,
            json.JSONDecodeError,
        ),
    )


def completePrompt(promptIds: list[int], maxNewTokens: int) -> dict[str, Any]:
    payload = {
        "prompt": promptIds,
        "n_predict": maxNewTokens,
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": 42,
        "return_tokens": True,
        "stop": ["<|im_end|>", "<|endoftext|>", "<|im_start|>"],
        "cache_prompt": False,
        "stream": False,
    }
    lastError: Exception | None = None
    for attempt in range(COMPLETION_RETRIES + 1):
        try:
            response = getSession().post(
                completionUrl,
                json=payload,
                timeout=COMPLETION_TIMEOUT_S,
            )
            if response.status_code != 200:
                err = RuntimeError(f"HTTP {response.status_code}: {response.text[:500]}")
                if isTransientError(err, response.status_code) and attempt < COMPLETION_RETRIES:
                    time.sleep(min(8.0, 0.5 * (2 ** attempt)))
                    lastError = err
                    continue
                raise err
            data = response.json()
            if not isinstance(data, dict):
                raise RuntimeError(f"Unexpected completion payload type: {type(data)!r}")
            return data
        except Exception as exc:
            lastError = exc
            statusCode = getattr(getattr(exc, "response", None), "status_code", None)
            if attempt < COMPLETION_RETRIES and isTransientError(exc, statusCode):
                time.sleep(min(8.0, 0.5 * (2 ** attempt)))
                continue
            raise
    raise RuntimeError(f"Completion failed after retries: {lastError}")


def generateOne(
    tokenizer: Any,
    userMessage: str,
    maxNewTokens: int,
    thinking: bool,
) -> dict[str, Any]:
    promptIds = renderPromptIds(tokenizer, userMessage, thinking)
    if len(promptIds) + maxNewTokens > contextPerSlot:
        raise ValueError(f"prompt {len(promptIds)} + budget {maxNewTokens} exceeds slot context {contextPerSlot}")
    resp = completePrompt(promptIds, maxNewTokens)
    if resp.get("truncated") or resp.get("error") or resp.get("stop_type") == "error":
        raise RuntimeError(f"truncated or failed completion: {resp.get('error')}")
    if not resp.get("tokens") and not isinstance(resp.get("content"), str):
        raise RuntimeError("missing completion")
    tokens = resp.get("tokens") if isinstance(resp.get("tokens"), list) else None
    rawText = decodeGenerated(tokenizer, tokens, str(resp.get("content", "")))
    gradedText = stripThinkBlocks(rawText, thinking)
    nTokens = generatedTokenCount(tokenizer, resp, rawText)
    if resp.get("stop_type") == "limit" and nTokens < maxNewTokens:
        raise RuntimeError(f"premature server limit at {nTokens}/{maxNewTokens} tokens")
    return {
        "rawText": rawText,
        "gradedText": gradedText,
        "nTokens": nTokens,
        "promptTokens": len(promptIds),
        "stopType": resp.get("stop_type"),
        "hitLimit": resp.get("stop_type") == "limit" or nTokens >= maxNewTokens,
    }


def generateBatch(
    tokenizer: Any,
    jobs: list[dict[str, Any]],
    maxNewTokens: int,
    thinking: bool,
    progressEvery: int | None = None,
    progressLabel: str = "",
    onProgress: Callable[[int, int, float], None] | None = None,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any] | None] = [None] * len(jobs)
    started = time.time()
    completed = 0

    def runJob(index: int, job: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        try:
            generated = generateOne(tokenizer, job["userMessage"], maxNewTokens, thinking)
            generated["error"] = None
        except Exception as exc:  # noqa: BLE001 - isolate per-prompt failures
            generated = {
                "rawText": "",
                "gradedText": "",
                "nTokens": 0,
                "promptTokens": 0,
                "stopType": "error",
                "error": f"{type(exc).__name__}: {exc}",
            }
        merged = dict(job)
        merged.update(generated)
        return index, merged

    with ThreadPoolExecutor(max_workers=max(1, activeParallel)) as executor:
        futures = [executor.submit(runJob, index, job) for index, job in enumerate(jobs)]
        for future in as_completed(futures):
            index, merged = future.result()
            results[index] = merged
            completed += 1
            if progressEvery and (completed % progressEvery == 0 or completed == len(jobs)):
                elapsed = max(1e-6, time.time() - started)
                rate = completed / elapsed
                print(
                    f"[{progressLabel}] {completed}/{len(jobs)} "
                    f"elapsed={elapsed:.1f}s prompts/s={rate:.2f}",
                    flush=True,
                )
                if onProgress is not None:
                    onProgress(completed, len(jobs), elapsed)
    errors = [row["error"] for row in results if row and row["error"] is not None]
    if errors or None in results:
        raise RuntimeError(f"Incomplete {progressLabel} batch; rerun to resume: {errors[:3]}")
    return [row for row in results if row is not None]


def serverFallbackPlan(requestedParallel: int) -> list[tuple[int, int]]:
    plan: list[tuple[int, int]] = []
    for slots in (requestedParallel, 64, 48, 32, 16, 8, 4, 2, 1):
        if slots <= 0:
            continue
        if plan and slots >= plan[0][0]:
            continue
        item = (slots, slots * contextPerSlot)
        if item not in plan:
            plan.append(item)
    return plan


def portInUse(port: int) -> bool:
    try:
        response = requests.get(f"http://127.0.0.1:{port}/health", timeout=1.0)
        return response.status_code in {200, 503}
    except requests.exceptions.RequestException:
        return False


def waitForHealth(proc: subprocess.Popen[Any], timeoutS: float = HEALTH_TIMEOUT_S) -> bool:
    deadline = time.time() + timeoutS
    while time.time() < deadline:
        if proc.poll() is not None:
            return False
        try:
            response = requests.get(healthUrl, timeout=2.0)
            if response.status_code == 200:
                return True
        except requests.exceptions.RequestException:
            pass
        time.sleep(0.4)
    return False


def stopServer(proc: subprocess.Popen[Any] | None) -> None:
    if proc is None:
        return
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        proc.terminate()
    try:
        proc.wait(timeout=20)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        proc.kill()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        pass


def startServer(
    llamaServer: Path,
    gguf: Path,
    port: int,
    requestedParallel: int,
    logPath: Path,
) -> tuple[subprocess.Popen[Any], int]:
    global activeParallel, completionUrl, healthUrl
    completionUrl = f"http://127.0.0.1:{port}/completion"
    healthUrl = f"http://127.0.0.1:{port}/health"
    if portInUse(port):
        raise RuntimeError(f"Port {port} already has a llama-server /health responder; refusing to attach")

    lastError = "llama-server failed to start"
    logPath.parent.mkdir(parents=True, exist_ok=True)
    for slots, ctxSize in serverFallbackPlan(requestedParallel):
        cmd = [
            str(llamaServer),
            "-m",
            str(gguf),
            "--port",
            str(port),
            "--host",
            "127.0.0.1",
            "-ngl",
            "99",
            "-np",
            str(slots),
            "-c",
            str(ctxSize),
            "-fa",
            "on",
            "--no-context-shift",
            "--no-webui",
        ]
        print(f"[server] starting np={slots} ctx={ctxSize}: {' '.join(cmd)}", flush=True)
        logHandle = logPath.open("ab")
        proc = subprocess.Popen(
            cmd,
            stdout=logHandle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        healthy = waitForHealth(proc)
        if healthy:
            activeParallel = slots
            print(f"[server] healthy on port {port} with parallel={slots}", flush=True)
            proc._logHandle = logHandle  # type: ignore[attr-defined]
            return proc, slots
        returnCode = proc.poll()
        stopServer(proc)
        try:
            logHandle.close()
        except OSError:
            pass
        lastError = (
            f"llama-server np={slots} ctx={ctxSize} failed "
            f"(exit={returnCode}, health timeout={HEALTH_TIMEOUT_S:.0f}s)"
        )
        print(f"[server] {lastError}; trying fallback", flush=True)
    raise RuntimeError(lastError)


def loadHfSplit(repo: str, split: str, limit: int | None) -> list[dict[str, Any]]:
    from datasets import load_dataset

    dataset = load_dataset(repo, split=split)
    if limit is not None:
        dataset = dataset.select(range(min(limit, len(dataset))))
    rows: list[dict[str, Any]] = []
    for row in dataset:
        rows.append({key: row[key] for key in row})
    return rows


def extractPythonCode(text: str, entryPoint: str) -> str:
    source = text or ""
    blocks = [block for block in GENERIC_FENCE_RE.findall(source) if block.strip()]
    for index, block in enumerate(blocks):
        if re.search(rf"(?m)^\s*def\s+{re.escape(entryPoint)}\s*\(", block):
            imports = [line for prior in blocks[:index] for line in prior.splitlines()
                       if IMPORT_LINE_RE.fullmatch(line) and line not in block.splitlines()]
            return "\n".join(imports + [textwrap.dedent(block)]).strip()
    pythonBlocks = PYTHON_FENCE_RE.findall(source)
    return (pythonBlocks or blocks or [source])[-1].strip("\n")


def promptImportLines(prompt: str) -> list[str]:
    imports: list[str] = []
    for line in prompt.splitlines():
        stripped = line.strip()
        if stripped.startswith("def "):
            break
        if IMPORT_LINE_RE.match(stripped):
            imports.append(stripped)
    return imports


def indentFunctionBody(body: str) -> str:
    lines = body.splitlines()
    nonempty = [line for line in lines if line.strip()]
    if not nonempty:
        return body
    alreadyIndented = all(line.startswith((" ", "\t")) or not line.strip() for line in lines)
    if alreadyIndented:
        return body.rstrip() + "\n"
    indented = [("    " + line if line.strip() else line) for line in lines]
    return "\n".join(indented).rstrip() + "\n"


def buildHumanEvalSolution(prompt: str, entryPoint: str, modelText: str) -> str:
    if not modelText.strip():
        return ""
    extracted = extractPythonCode(modelText, entryPoint)
    name = re.escape(entryPoint)
    if re.search(rf"(?m)^\s*def\s+{name}\s*\(", extracted):
        solution = textwrap.dedent(extracted) if extracted[:1].isspace() else extracted
        solution = re.sub(rf"(?m)^(def\s+{name}\(.*\):)[ \t]*\n(?=\1$)", "", solution)
        missingImports = [
            line for line in promptImportLines(prompt) if line not in solution.splitlines()
        ]
        if missingImports:
            lines = solution.splitlines()
            afterFuture = max((i + 1 for i, line in enumerate(lines) if line.startswith("from __future__ import ")), default=0)
            lines[afterFuture:afterFuture] = missingImports + [""]
            solution = "\n".join(lines)
        return solution if solution.endswith("\n") else solution + "\n"
    body = extracted
    if body.startswith(prompt):
        body = body[len(prompt) :]
    combined = prompt.rstrip() + "\n" + indentFunctionBody(body)
    return combined if combined.endswith("\n") else combined + "\n"


def findEvalResultsPath(samplesPath: Path) -> Path | None:
    candidates = [
        samplesPath.with_name(samplesPath.name.replace(".jsonl", "_eval_results.json")),
        samplesPath.with_suffix(".eval_results.json"),
        samplesPath.with_name(samplesPath.stem + "_eval_results.json"),
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def parseEvalPlusResults(resultsPath: Path) -> dict[str, Any]:
    with resultsPath.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    evalBlock = payload.get("eval") or {}
    perTask: dict[str, dict[str, Any]] = {}
    for taskId, rows in evalBlock.items():
        if not rows:
            continue
        rec = rows[0]
        baseStatus = str(rec.get("base_status", "")).lower()
        plusStatus = str(rec.get("plus_status", "")).lower()
        basePass = baseStatus == PASS_STATUS
        plusPass = basePass and plusStatus == PASS_STATUS
        perTask[taskId] = {
            "baseStatus": rec.get("base_status"),
            "plusStatus": rec.get("plus_status"),
            "basePass": basePass,
            "plusPass": plusPass,
        }
    passAtK = payload.get("pass_at_k") or {}
    baseOfficial = ((passAtK.get("base") or {}).get("pass@1"))
    plusOfficial = ((passAtK.get("plus") or {}).get("pass@1"))
    return {
        "raw": payload,
        "perTask": perTask,
        "basePassAt1Official": baseOfficial,
        "plusPassAt1Official": plusOfficial,
    }


def runEvalPlus(samplesPath: Path, dataset: str = "humaneval") -> dict[str, Any]:
    for stale in samplesPath.parent.glob(samplesPath.stem + "*eval_results.json"):
        stale.unlink()
    cmd = [
        sys.executable,
        "-m",
        "evalplus.evaluate",
        "--dataset",
        dataset,
        "--samples",
        str(samplesPath),
        "--parallel",
        "8",
        "--test-details",
    ]
    print(f"[{dataset}] running: {' '.join(cmd)}", flush=True)
    completed = subprocess.run(
        cmd,
        check=False,
        capture_output=True,
        text=True,
        timeout=EVALPLUS_TIMEOUT_S,
    )
    if completed.stdout:
        print(completed.stdout, flush=True)
    if completed.returncode != 0:
        if completed.stderr:
            print(completed.stderr, file=sys.stderr, flush=True)
        raise RuntimeError(f"evalplus.evaluate failed with exit {completed.returncode}")
    resultsPath = findEvalResultsPath(samplesPath)
    if resultsPath is None:
        raise FileNotFoundError(f"Could not find evalplus *_eval_results.json next to {samplesPath}")
    parsed = parseEvalPlusResults(resultsPath)
    if set(parsed["perTask"]) != {row["task_id"] for row in readJsonl(samplesPath)}:
        raise RuntimeError("EvalPlus task coverage mismatch")
    parsed["resultsPath"] = str(resultsPath)
    return parsed


def extractLastBoxed(text: str) -> str | None:
    if not text:
        return None
    marker = "\\boxed"
    searchFrom = 0
    lastValue: str | None = None
    while True:
        idx = text.find(marker, searchFrom)
        if idx < 0:
            break
        braceIdx = idx + len(marker)
        while braceIdx < len(text) and text[braceIdx].isspace():
            braceIdx += 1
        if text[braceIdx:braceIdx + 1] != "{":
            searchFrom = braceIdx
            continue
        depth = 0
        endIdx = None
        for pos in range(braceIdx, len(text)):
            char = text[pos]
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    endIdx = pos
                    break
        if endIdx is not None:
            lastValue = text[braceIdx + 1 : endIdx].strip()
            searchFrom = endIdx + 1
        else:
            break
    return lastValue


def extractMathAnswer(text: str) -> tuple[str, bool]:
    boxed = extractLastBoxed(text)
    if boxed:
        return boxed, True
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    for line in reversed(lines):
        match = FINAL_ANSWER_LINE_RE.search(line)
        if match:
            return match.group(1).strip().rstrip("."), False
    inlineMatches = list(MATH_INLINE_RE.finditer(text or ""))
    if inlineMatches:
        last = inlineMatches[-1]
        return (last.group(1) or last.group(2) or "").strip(), False
    if lines:
        return lines[-1], False
    return (text or "").strip(), False


def wrapMathForParse(value: str) -> str:
    text = (value or "").strip()
    if not text:
        return text
    if "$" in text or "\\boxed" in text or "\\(" in text or "\\[" in text:
        return text
    return f"${text}$"


def normalizeMathString(value: str) -> str:
    text = (value or "").strip()
    text = text.strip("$").strip()
    replacements = {
        "\\left": "",
        "\\right": "",
        "\\,": "",
        "\\!": "",
        "\\ ": "",
        "dfrac": "frac",
        "tfrac": "frac",
        " ": "",
        "\n": "",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    return text.lower()


def mathVerifyMatch(gold: str, pred: str) -> bool | None:
    try:
        from math_verify import parse, verify
    except ImportError:
        return None
    try:
        goldParsed = parse(wrapMathForParse(gold))
        predParsed = parse(wrapMathForParse(pred) if pred else pred)
        if not goldParsed or not predParsed:
            goldParsed = parse(gold)
            predParsed = parse(pred)
        return bool(verify(goldParsed, predParsed))
    except Exception:
        return False


def sympyMatch(gold: str, pred: str) -> bool:
    goldNorm = normalizeMathString(gold)
    predNorm = normalizeMathString(pred)
    if not goldNorm or not predNorm:
        return False
    try:
        from sympy import simplify
        from sympy.parsing.latex import parse_latex

        candidates: list[tuple[Any, Any]] = []
        try:
            candidates.append((parse_latex(goldNorm, strict=True), parse_latex(predNorm, strict=True)))
        except Exception:
            pass
        for goldExpr, predExpr in candidates:
            try:
                if simplify(goldExpr - predExpr) == 0:
                    return True
            except Exception:
                try:
                    if goldExpr.equals(predExpr):
                        return True
                except Exception:
                    continue
    except Exception:
        return False
    return False


def mathAnswersMatch(gold: str, pred: str) -> bool:
    def normalizeCurrency(value):
        value = value.strip()
        if re.fullmatch(r"\\\$-?\d+(?:,(?:\\!)?\d{3})*(?:\.\d+)?", value):
            return value[2:].replace("\\!", "").replace(",", "")
        return value

    gold, pred = normalizeCurrency(gold), normalizeCurrency(pred)
    if not gold or not pred or re.search(r"[+\-*/^]$", pred):
        return False
    if normalizeMathString(gold) == normalizeMathString(pred):
        return bool(normalizeMathString(gold))
    # Symbolic parsers may accept just the first element of a list.
    if ("," in gold) != ("," in pred):
        grouped = gold if "," in gold else pred
        if not re.fullmatch(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?", grouped):
            return False
    verified = mathVerifyMatch(gold, pred)
    if verified:
        return True
    return sympyMatch(gold, pred)


def loadIfevalProcessResults() -> Callable[[dict[str, Any], list[str]], dict[str, Any]]:
    try:
        from lm_eval.tasks.ifeval.utils import process_results
    except ImportError as exc:
        raise ImportError(
            "IFEval grading requires lm_eval.tasks.ifeval.utils.process_results"
        ) from exc
    return process_results


def gradeIfevalDoc(processResults: Callable[..., dict[str, Any]], doc: dict[str, Any], response: str) -> dict[str, Any]:
    if not response.strip():
        count = len(doc["instruction_id_list"])
        return dict(promptLevelStrictAcc=False, promptLevelLooseAcc=False,
                    instLevelStrictAcc=[False] * count, instLevelLooseAcc=[False] * count)
    result = processResults(doc, [response])
    required = (
        "prompt_level_strict_acc",
        "prompt_level_loose_acc",
        "inst_level_strict_acc",
        "inst_level_loose_acc",
    )
    missing = [key for key in required if key not in result]
    if missing:
        raise KeyError(f"IFEval process_results missing keys: {missing}; got {sorted(result)}")
    instStrict = result["inst_level_strict_acc"]
    instLoose = result["inst_level_loose_acc"]
    if isinstance(instStrict, bool):
        instStrict = [instStrict]
    if isinstance(instLoose, bool):
        instLoose = [instLoose]
    return {
        "promptLevelStrictAcc": bool(result["prompt_level_strict_acc"]),
        "promptLevelLooseAcc": bool(result["prompt_level_loose_acc"]),
        "instLevelStrictAcc": [bool(value) for value in instStrict],
        "instLevelLooseAcc": [bool(value) for value in instLoose],
    }


def cleanMmluOptions(options: list[Any]) -> list[str]:
    cleaned: list[str] = []
    for option in options:
        text = str(option)
        if text.strip() == "N/A":
            continue
        cleaned.append(text)
    return cleaned


def extractMmluAnswer(text: str, validLetters: str) -> str | None:
    return extract(text, validLetters, legacy=False)[0]


def writeBenchmarkOutputs(
    outputDir: Path,
    modelName: str,
    bench: str,
    summary: dict[str, Any],
    predictions: list[dict[str, Any]],
) -> None:
    if runIdentity:
        summary.update(runIdentity)
    if predictions and "nTokens" in predictions[0]:
        summary["hitLimit"] = sum(row.get("hitLimit", False) for row in predictions)
    summaryPath = outputDir / f"{modelName}_{bench}_summary.json"
    predPath = outputDir / f"{modelName}_{bench}_predictions.jsonl"
    atomicWriteJson(summaryPath, summary)
    atomicWriteJsonl(predPath, predictions)
    print(f"[{bench}] wrote {summaryPath.name} and {predPath.name}", flush=True)


def runHumanEvalPlus(
    tokenizer: Any,
    args: argparse.Namespace,
    outputDir: Path,
) -> dict[str, Any]:
    rows = loadHfSplit("evalplus/humanevalplus", "test", args.limit)
    if args.limit is None and (len(rows) != 164 or len({row["task_id"] for row in rows}) != 164):
        raise ValueError("expected 164 unique HE+ tasks")
    jobs = []
    for row in rows:
        userMessage = (
            "Complete the following Python function. Return only valid Python code implementing the function.\n\n"
            + str(row["prompt"])
        )
        jobs.append(
            {
                "taskId": row["task_id"],
                "entryPoint": row["entry_point"],
                "prompt": row["prompt"],
                "userMessage": userMessage,
            }
        )
    generated = generateBatch(
        tokenizer,
        jobs,
        BENCHMARK_MAX_NEW_TOKENS["humanevalplus"],
        args.thinking,
        progressEvery=max(1, min(20, len(jobs))),
        progressLabel="humanevalplus",
    )
    samples = []
    predictions = []
    for item in generated:
        solution = buildHumanEvalSolution(item["prompt"], item["entryPoint"], item["gradedText"])
        samples.append({"task_id": item["taskId"], "solution": solution})
        predictions.append(
            {
                "taskId": item["taskId"],
                "entryPoint": item["entryPoint"],
                "prompt": item["prompt"],
                "response": item["rawText"],
                "gradedResponse": item["gradedText"],
                "solution": solution,
                "hitLimit": item["hitLimit"],
                "stopType": item["stopType"],
                "nTokens": item["nTokens"],
                "error": item["error"],
            }
        )

    samplesPath = outputDir / f"{args.modelName}_humanevalplus_samples.jsonl"
    evalSamples = list(samples)
    generatedIds = {sample["task_id"] for sample in evalSamples}
    padded = False
    if args.limit is not None:
        fullRows = loadHfSplit("evalplus/humanevalplus", "test", None)
        for row in fullRows:
            if row["task_id"] not in generatedIds:
                evalSamples.append({"task_id": row["task_id"], "solution": row["prompt"] + "\n    pass\n"})
                padded = True
    atomicWriteJsonl(samplesPath, evalSamples)
    evalParsed = runEvalPlus(samplesPath)
    perTask = evalParsed["perTask"]

    scoredBase: list[bool] = []
    scoredPlus: list[bool] = []
    tokenCounts: list[int] = []
    for pred in predictions:
        taskResult = perTask.get(pred["taskId"], {"basePass": False, "plusPass": False, "baseStatus": None, "plusStatus": None})
        pred["basePass"] = bool(taskResult["basePass"])
        pred["plusPass"] = bool(taskResult["plusPass"])
        pred["baseStatus"] = taskResult.get("baseStatus")
        pred["plusStatus"] = taskResult.get("plusStatus")
        scoredBase.append(pred["basePass"])
        scoredPlus.append(pred["plusPass"])
        tokenCounts.append(int(pred["nTokens"]))

    summary = {
        "benchmark": "humanevalplus",
        "dataset": "evalplus/humanevalplus",
        "split": "test",
        "n": len(predictions),
        "limit": args.limit,
        "paddedForEvalplus": padded,
        "accuracy": meanBool(scoredPlus),
        "basePassAt1": meanBool(scoredBase),
        "plusPassAt1": meanBool(scoredPlus),
        "basePassAt1Official": evalParsed.get("basePassAt1Official"),
        "plusPassAt1Official": evalParsed.get("plusPassAt1Official"),
        "nBasePass": int(sum(scoredBase)),
        "nPlusPass": int(sum(scoredPlus)),
        "tokens": tokenStats(tokenCounts),
        "avgTokens": tokenStats(tokenCounts)["avg"],
        "medianTokens": tokenStats(tokenCounts)["median"],
        "evalResultsPath": evalParsed.get("resultsPath"),
        "thinking": bool(args.thinking),
        "modelName": args.modelName,
    }
    writeBenchmarkOutputs(outputDir, args.modelName, "humanevalplus", summary, predictions)
    return summary


def runMath500(
    tokenizer: Any,
    args: argparse.Namespace,
    outputDir: Path,
) -> dict[str, Any]:
    rows = loadHfSplit("HuggingFaceH4/MATH-500", "test", args.limit)
    expected = 64 if os.getenv("MATH500_SCREEN") == "1" else 500
    if args.limit is None and (len(rows) != expected or len({row["unique_id"] for row in rows}) != expected):
        raise ValueError(f"expected {expected} unique MATH tasks")
    jobs = []
    for index, row in enumerate(rows):
        userMessage = (
            "Solve the following math problem step by step and put your final answer inside \\boxed{}.\n\n"
            + str(row["problem"])
        )
        jobs.append(
            {
                "index": index,
                "uniqueId": row.get("unique_id", str(index)),
                "problem": row["problem"],
                "gold": row["answer"],
                "subject": row.get("subject"),
                "level": row.get("level"),
                "userMessage": userMessage,
            }
        )
    generated = generateBatch(
        tokenizer,
        jobs,
        BENCHMARK_MAX_NEW_TOKENS["math500"],
        args.thinking,
        progressEvery=max(1, min(50, len(jobs))),
        progressLabel="math500",
    )
    predictions = []
    verifiedFlags: list[bool] = []
    boxedFlags: list[bool] = []
    tokenCounts: list[int] = []
    for item in generated:
        extracted, hasBoxed = extractMathAnswer(item["gradedText"])
        boxedContent = extractLastBoxed(item["gradedText"])
        verified = mathAnswersMatch(str(item["gold"]), extracted)
        strictBoxed = bool(boxedContent) and mathAnswersMatch(str(item["gold"]), boxedContent or "")
        verifiedFlags.append(verified)
        boxedFlags.append(strictBoxed)
        tokenCounts.append(int(item["nTokens"]))
        predictions.append(
            {
                "index": item["index"],
                "uniqueId": item["uniqueId"],
                "problem": item["problem"],
                "gold": item["gold"],
                "subject": item["subject"],
                "level": item["level"],
                "response": item["rawText"],
                "gradedResponse": item["gradedText"],
                "extracted": extracted,
                "hasBoxed": hasBoxed,
                "verified": verified,
                "strictBoxed": strictBoxed,
                "hitLimit": item["hitLimit"],
                "stopType": item["stopType"],
                "nTokens": item["nTokens"],
                "error": item["error"],
            }
        )
    tokens = tokenStats(tokenCounts)
    summary = {
        "benchmark": "math500",
        "dataset": "HuggingFaceH4/MATH-500",
        "split": "test",
        "n": len(predictions),
        "limit": args.limit,
        "accuracy": meanBool(verifiedFlags),
        "verifiedAccuracy": meanBool(verifiedFlags),
        "strictBoxedAccuracy": meanBool(boxedFlags),
        "nVerified": int(sum(verifiedFlags)),
        "nStrictBoxed": int(sum(boxedFlags)),
        "tokens": tokens,
        "avgTokens": tokens["avg"],
        "medianTokens": tokens["median"],
        "thinking": bool(args.thinking),
        "modelName": args.modelName,
    }
    writeBenchmarkOutputs(outputDir, args.modelName, "math500", summary, predictions)
    return summary


def runIfeval(
    tokenizer: Any,
    args: argparse.Namespace,
    outputDir: Path,
) -> dict[str, Any]:
    processResults = loadIfevalProcessResults()
    rows = loadHfSplit("google/IFEval", "train", args.limit)
    if args.limit is None and (len(rows) != 541 or len({row["key"] for row in rows}) != 541):
        raise ValueError("expected 541 unique IFEval prompts")
    jobs = []
    for row in rows:
        jobs.append(
            {
                "key": row["key"],
                "prompt": row["prompt"],
                "instructionIdList": list(row["instruction_id_list"]),
                "kwargs": list(row["kwargs"]),
                "userMessage": str(row["prompt"]),
                "doc": {
                    "key": row["key"],
                    "prompt": row["prompt"],
                    "instruction_id_list": list(row["instruction_id_list"]),
                    "kwargs": list(row["kwargs"]),
                },
            }
        )
    generated = generateBatch(
        tokenizer,
        jobs,
        BENCHMARK_MAX_NEW_TOKENS["ifeval"],
        args.thinking,
        progressEvery=max(1, min(50, len(jobs))),
        progressLabel="ifeval",
    )
    predictions = []
    promptStrict: list[bool] = []
    promptLoose: list[bool] = []
    instStrictTrue = 0
    instLooseTrue = 0
    instTotal = 0
    tokenCounts: list[int] = []
    for item in generated:
        graded = gradeIfevalDoc(processResults, item["doc"], item["gradedText"])
        promptStrict.append(graded["promptLevelStrictAcc"])
        promptLoose.append(graded["promptLevelLooseAcc"])
        instStrictTrue += sum(1 for flag in graded["instLevelStrictAcc"] if flag)
        instLooseTrue += sum(1 for flag in graded["instLevelLooseAcc"] if flag)
        instTotal += len(graded["instLevelStrictAcc"])
        tokenCounts.append(int(item["nTokens"]))
        predictions.append(
            {
                "key": item["key"],
                "prompt": item["prompt"],
                "instructionIdList": item["instructionIdList"],
                "kwargs": item["kwargs"],
                "hitLimit": item["hitLimit"],
                "stopType": item["stopType"],
                "response": item["rawText"],
                "gradedResponse": item["gradedText"],
                "promptLevelStrictAcc": graded["promptLevelStrictAcc"],
                "promptLevelLooseAcc": graded["promptLevelLooseAcc"],
                "instLevelStrictAcc": graded["instLevelStrictAcc"],
                "instLevelLooseAcc": graded["instLevelLooseAcc"],
                "nTokens": item["nTokens"],
                "error": item["error"],
            }
        )
    tokens = tokenStats(tokenCounts)
    summary = {
        "benchmark": "ifeval",
        "dataset": "google/IFEval",
        "split": "train",
        "n": len(predictions),
        "limit": args.limit,
        "accuracy": meanBool(promptStrict),
        "strictPromptAccuracy": meanBool(promptStrict),
        "loosePromptAccuracy": meanBool(promptLoose),
        "strictInstructionAccuracy": (instStrictTrue / instTotal) if instTotal else 0.0,
        "looseInstructionAccuracy": (instLooseTrue / instTotal) if instTotal else 0.0,
        "nInstructions": instTotal,
        "tokens": tokens,
        "avgTokens": tokens["avg"],
        "medianTokens": tokens["median"],
        "thinking": bool(args.thinking),
        "modelName": args.modelName,
    }
    writeBenchmarkOutputs(outputDir, args.modelName, "ifeval", summary, predictions)
    return summary


def loadMmluCheckpoint(path: Path) -> dict[int, dict[str, Any]]:
    completed: dict[int, dict[str, Any]] = {}
    for row in readJsonl(path):
        questionId = row.get("questionId", row.get("question_id"))
        if questionId is None or row.get("error") or row.get("truncated"):
            continue
        completed[int(questionId)] = row
    return completed


def persistMmluCheckpoint(path: Path, completed: dict[int, dict[str, Any]]) -> None:
    rows = [completed[key] for key in sorted(completed)]
    atomicWriteJsonl(path, rows)


def runMmluPro(
    tokenizer: Any,
    args: argparse.Namespace,
    outputDir: Path,
) -> dict[str, Any]:
    rows = loadHfSplit("TIGER-Lab/MMLU-Pro", "test", args.limit)
    checkpointPath = outputDir / f"{args.modelName}_mmlu_pro_checkpoint.jsonl"
    completed = loadMmluCheckpoint(checkpointPath)
    if completed:
        print(f"[mmlu_pro] resuming from {len(completed)} checkpointed question_ids", flush=True)

    pendingJobs = []
    allMeta: dict[int, dict[str, Any]] = {}
    for row in rows:
        questionId = int(row["question_id"])
        options = cleanMmluOptions(list(row["options"]))
        letters = MMLU_LETTERS[: len(options)]
        optionBlock = "\n".join(f"{letter}. {opt}" for letter, opt in zip(letters, options))
        userMessage = (
            "Answer the following multiple choice question. Think concisely and finish with "
            "'The answer is (X)' where X is the correct option letter.\n\n"
            "Question: "
            + str(row["question"])
            + "\n\nOptions:\n"
            + optionBlock
        )
        meta = {
            "questionId": questionId,
            "question": row["question"],
            "options": options,
            "letters": letters,
            "gold": str(row["answer"]).strip().upper(),
            "category": row.get("category", "unknown"),
            "src": row.get("src"),
            "userMessage": userMessage,
        }
        allMeta[questionId] = meta
        if questionId not in completed:
            pendingJobs.append(meta)

    started = time.time()
    processedSinceStart = 0
    pendingNew: list[dict[str, Any]] = []
    runningCorrect = 0
    runningTotal = 0
    for questionId, row in completed.items():
        if questionId not in allMeta:
            continue
        extracted = row.get("extracted")
        gold = allMeta[questionId]["gold"]
        runningTotal += 1
        if extracted == gold:
            runningCorrect += 1

    def flushCheckpoint() -> None:
        persistMmluCheckpoint(checkpointPath, completed)

    if pendingJobs:
        batchSize = max(1, activeParallel * 4)
        for start in range(0, len(pendingJobs), batchSize):
            chunk = pendingJobs[start : start + batchSize]
            generated = generateBatch(
                tokenizer,
                chunk,
                BENCHMARK_MAX_NEW_TOKENS["mmlu_pro"],
                args.thinking,
            )
            for item in generated:
                extracted = extractMmluAnswer(item["gradedText"], item["letters"])
                record = {
                    "questionId": item["questionId"],
                    "question": item["question"],
                    "options": item["options"],
                    "letters": item["letters"],
                    "gold": item["gold"],
                    "category": item["category"],
                    "src": item["src"],
                    "response": item["rawText"],
                    "gradedResponse": item["gradedText"],
                    "extracted": extracted,
                    "correct": extracted == item["gold"],
                    "nTokens": item["nTokens"],
                    "error": item["error"],
                }
                completed[int(item["questionId"])] = record
                pendingNew.append(record)
                processedSinceStart += 1
                runningTotal += 1
                if record["correct"]:
                    runningCorrect += 1
                if processedSinceStart % MMLU_CHECKPOINT_EVERY == 0:
                    if pendingNew:
                        # Rewrite atomically so a crash cannot leave a partial last line.
                        flushCheckpoint()
                        pendingNew = []
                    elapsed = max(1e-6, time.time() - started)
                    done = len([qid for qid in allMeta if qid in completed])
                    acc = (runningCorrect / runningTotal) if runningTotal else 0.0
                    rate = processedSinceStart / elapsed
                    print(
                        f"[mmlu_pro] {done}/{len(allMeta)} "
                        f"elapsed={elapsed:.1f}s acc={acc * 100:.2f}% prompts/s={rate:.2f}",
                        flush=True,
                    )
        if pendingNew or processedSinceStart:
            flushCheckpoint()

    predictions = []
    tokenCounts: list[int] = []
    correctFlags: list[bool] = []
    categoryTotals: dict[str, list[bool]] = {}
    for questionId in [int(row["question_id"]) for row in rows]:
        meta = allMeta[questionId]
        record = completed.get(questionId)
        if record is None:
            record = {
                "questionId": questionId,
                "question": meta["question"],
                "options": meta["options"],
                "letters": meta["letters"],
                "gold": meta["gold"],
                "category": meta["category"],
                "src": meta["src"],
                "response": "",
                "gradedResponse": "",
                "extracted": None,
                "correct": False,
                "nTokens": 0,
                "error": "missing generation",
            }
        extracted = record.get("extracted")
        if extracted is None and record.get("gradedResponse"):
            extracted = extractMmluAnswer(str(record.get("gradedResponse")), meta["letters"])
            record["extracted"] = extracted
        isCorrect = extracted == meta["gold"]
        record["correct"] = isCorrect
        record["gold"] = meta["gold"]
        record["category"] = meta["category"]
        predictions.append(record)
        correctFlags.append(isCorrect)
        tokenCounts.append(int(record.get("nTokens") or 0))
        categoryTotals.setdefault(str(meta["category"]), []).append(isCorrect)

    perCategory = {
        category: {
            "n": len(flags),
            "nCorrect": int(sum(flags)),
            "accuracy": meanBool(flags),
        }
        for category, flags in sorted(categoryTotals.items())
    }
    tokens = tokenStats(tokenCounts)
    summary = {
        "benchmark": "mmlu_pro",
        "dataset": "TIGER-Lab/MMLU-Pro",
        "split": "test",
        "n": len(predictions),
        "limit": args.limit,
        "accuracy": meanBool(correctFlags),
        "nCorrect": int(sum(correctFlags)),
        "nCategories": len(perCategory),
        "perCategory": perCategory,
        "tokens": tokens,
        "avgTokens": tokens["avg"],
        "medianTokens": tokens["median"],
        "thinking": bool(args.thinking),
        "modelName": args.modelName,
        "checkpointPath": str(checkpointPath),
    }
    writeBenchmarkOutputs(outputDir, args.modelName, "mmlu_pro", summary, predictions)
    return summary


def primaryAccuracy(summary: dict[str, Any]) -> float:
    bench = summary.get("benchmark")
    if bench == "humanevalplus":
        return float(summary.get("plusPassAt1", summary.get("accuracy", 0.0)))
    if bench == "math500":
        return float(summary.get("verifiedAccuracy", summary.get("accuracy", 0.0)))
    if bench == "ifeval":
        return float(summary.get("strictPromptAccuracy", summary.get("accuracy", 0.0)))
    return float(summary.get("accuracy", 0.0))


def writeAllSummary(
    outputDir: Path,
    args: argparse.Namespace,
    summaries: dict[str, dict[str, Any]],
    elapsedS: float,
    parallelUsed: int,
) -> Path:
    accuracies = [primaryAccuracy(summaries[name]) for name in BENCHMARK_ORDER if name in summaries]
    tokenAvgs = [
        float(summaries[name].get("avgTokens", 0.0))
        for name in BENCHMARK_ORDER
        if name in summaries
    ]
    payload = {
        "modelName": args.modelName,
        "gguf": str(Path(args.gguf).expanduser()),
        "tokenizerDir": str(Path(args.tokenizerDir).expanduser()),
        "thinking": bool(args.thinking),
        "limit": args.limit,
        "parallelRequested": args.parallel,
        "parallelUsed": parallelUsed,
        "elapsedSeconds": elapsedS,
        "benchmarks": summaries,
        "completedBenchmarks": [name for name in BENCHMARK_ORDER if name in summaries],
        "tokensPerTask": {
            name: {
                "avg": summaries[name].get("avgTokens"),
                "median": summaries[name].get("medianTokens"),
            }
            for name in BENCHMARK_ORDER
            if name in summaries
        },
        "macroAverageAccuracy": (sum(accuracies) / len(accuracies)) if accuracies else 0.0,
        "macroAverageTokensPerTask": (sum(tokenAvgs) / len(tokenAvgs)) if tokenAvgs else 0.0,
        "accuracyByBenchmark": {
            name: primaryAccuracy(summaries[name]) for name in BENCHMARK_ORDER if name in summaries
        },
    }
    path = outputDir / f"{args.modelName}_all_summary.json"
    atomicWriteJson(path, payload)
    print(f"[done] wrote {path}", flush=True)
    return path


def main(argv: list[str] | None = None) -> int:
    args = parseArgs(argv)
    benchmarks = parseBenchmarks(args.benchmarks)
    gguf = requireExistingPath(args.gguf, "GGUF")
    tokenizerDir = requireExistingPath(args.tokenizerDir, "tokenizer", expectDir=True)
    llamaServer = requireExistingPath(args.llamaServer, "llama-server")
    outputDir = Path(args.outputDir).expanduser().resolve()
    outputDir.mkdir(parents=True, exist_ok=True)
    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be a positive integer")
    if args.parallel <= 0:
        raise ValueError("--parallel must be a positive integer")

    print(
        f"[init] model={args.modelName} thinking={args.thinking} "
        f"benchmarks={','.join(benchmarks)} limit={args.limit}",
        flush=True,
    )
    tokenizer = loadTokenizer(tokenizerDir)
    logPath = outputDir / f"{args.modelName}_llama_server.log"
    proc: subprocess.Popen[Any] | None = None
    started = time.time()
    summaries: dict[str, dict[str, Any]] = {}
    parallelUsed = args.parallel
    try:
        proc, parallelUsed = startServer(llamaServer, gguf, args.port, args.parallel, logPath)
        runners = {
            "humanevalplus": runHumanEvalPlus,
            "math500": runMath500,
            "ifeval": runIfeval,
            "mmlu_pro": runMmluPro,
        }
        for bench in benchmarks:
            print(f"[run] starting {bench}", flush=True)
            if bench in suite.counts:
                if not runIdentity:
                    raise ValueError("launch full suite modes via record.py")
                result = suite.run(sys.modules[__name__], bench, tokenizer, args, outputDir)
                if "part" in result:
                    return 0
                summaries[bench] = result
            else:
                summaries[bench] = runners[bench](tokenizer, args, outputDir)
            acc = primaryAccuracy(summaries[bench])
            print(
                f"[run] finished {bench} accuracy={acc * 100:.2f}% "
                f"avgTokens={summaries[bench].get('avgTokens', 0):.1f}",
                flush=True,
            )
        writeAllSummary(outputDir, args, summaries, time.time() - started, parallelUsed)
        return 0
    except Exception:
        traceback.print_exc()
        if summaries:
            try:
                writeAllSummary(outputDir, args, summaries, time.time() - started, parallelUsed)
            except Exception:
                traceback.print_exc()
        return 1
    finally:
        stopServer(proc)
        logHandle = getattr(proc, "_logHandle", None) if proc is not None else None
        if logHandle is not None:
            try:
                logHandle.close()
            except OSError:
                pass
        print("[server] stopped", flush=True)


if __name__ == "__main__":
    sys.exit(main())
