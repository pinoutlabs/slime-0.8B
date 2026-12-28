# slime-0.8B

slime-0.8B is an open-weights language model from **Pinout Labs**, based on [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B). It supports both thinking and non-thinking chat modes. This release contains checkpoint **J4-B** and is distributed under the Apache License 2.0.

The model uses the `qwen35` architecture and has a native context length of 262,144 tokens. Use a recent version of your inference runtime with Qwen3.5 support.

This repository contains usage instructions, Ollama Modelfiles, and evaluation scripts. Model weights are hosted on Hugging Face.

## Downloads

| Format | Repository |
| --- | --- |
| BF16 safetensors | [pinoutlabs/slime-0.8B](https://huggingface.co/pinoutlabs/slime-0.8B) |
| GGUF: BF16, Q8_0, Q4_K_M | [pinoutlabs/slime-0.8B-GGUF](https://huggingface.co/pinoutlabs/slime-0.8B-GGUF) |
| MLX 4-bit | [pinoutlabs/slime-0.8B-MLX-4bit](https://huggingface.co/pinoutlabs/slime-0.8B-MLX-4bit) |
| MLX 8-bit | [pinoutlabs/slime-0.8B-MLX-8bit](https://huggingface.co/pinoutlabs/slime-0.8B-MLX-8bit) |

## Quickstart

### Transformers

```bash
pip install -U transformers torch accelerate
```

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "pinoutlabs/slime-0.8B"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id, dtype=torch.bfloat16, device_map="auto"
)

messages = [{"role": "user", "content": "What is 17 * 23? Answer briefly."}]
inputs = tokenizer.apply_chat_template(
    messages,
    add_generation_prompt=True,
    enable_thinking=False,  # Set to True for thinking mode.
    tokenize=True,
    return_dict=True,
    return_tensors="pt",
).to(model.device)

with torch.inference_mode():
    output = model.generate(
        **inputs,
        max_new_tokens=32768,
        do_sample=False,
        eos_token_id=[248046, 248044],
        pad_token_id=248044,
    )
print(tokenizer.decode(output[0, inputs["input_ids"].shape[-1]:], skip_special_tokens=True))
```

### vLLM

```bash
pip install -U vllm
vllm serve pinoutlabs/slime-0.8B --dtype bfloat16 --max-model-len 32768
```

### llama.cpp

```bash
llama-cli -hf pinoutlabs/slime-0.8B-GGUF:Q4_K_M -c 8192 --jinja -cnv
```

Or download and run a local file:

```bash
pip install -U huggingface_hub
hf download pinoutlabs/slime-0.8B-GGUF slime-0.8B-Q4_K_M.gguf --local-dir .
llama-cli -m slime-0.8B-Q4_K_M.gguf -c 8192 --jinja -cnv

# Non-thinking
llama-cli -m slime-0.8B-Q4_K_M.gguf -c 8192 --jinja -cnv \
  --chat-template-kwargs '{"enable_thinking":false}'
```

### Ollama

```bash
ollama run hf.co/pinoutlabs/slime-0.8B-GGUF:Q4_K_M --think=false
ollama run hf.co/pinoutlabs/slime-0.8B-GGUF:Q8_0 --think=true
ollama run hf.co/pinoutlabs/slime-0.8B-GGUF:BF16
```

To use the included Modelfiles:

```bash
hf download pinoutlabs/slime-0.8B-GGUF slime-0.8B-Q4_K_M.gguf --local-dir ollama
ollama create slime-0.8b -f ollama/Modelfile.q4_k_m
ollama run slime-0.8b --think=false
```

The other Modelfiles are `ollama/Modelfile.q8_0` and `ollama/Modelfile.bf16`. Download the matching GGUF into the same directory before creating those variants.

### MLX on Apple Silicon

```bash
pip install -U mlx-lm

# 4-bit, non-thinking
mlx_lm.generate --model pinoutlabs/slime-0.8B-MLX-4bit \
  --prompt "What is 17 * 23? Answer briefly." --max-tokens 512 --temp 0 \
  --chat-template-config '{"enable_thinking": false}'

# 8-bit, thinking
mlx_lm.generate --model pinoutlabs/slime-0.8B-MLX-8bit \
  --prompt "What is 17 * 23? Answer briefly." --max-tokens 2048 --temp 0 \
  --chat-template-config '{"enable_thinking": true}'
```

## Benchmarks

All reported scores were measured on the full-precision BF16 GGUF of slime-0.8B (checkpoint J4-B) using greedy decoding with **maxNewTokens=32768**. Quantized formats have not been separately benchmarked here. Entries marked TBD are still pending.

### Non-Thinking

Decoding: greedy, maxNewTokens=32768.

| Benchmark | Score (%) | Decoding |
| --- | ---: | --- |
| HumanEval | 35.37 | greedy, maxNewTokens=32768 |
| HumanEval+ | 31.10 | greedy, maxNewTokens=32768 |
| MBPP | 48.15 | greedy, maxNewTokens=32768 |
| MBPP+ | 40.74 | greedy, maxNewTokens=32768 |
| MATH-500 | 39.60 | greedy, maxNewTokens=32768 |
| GSM8K (strict explicit-answer parse) | 65.73 | greedy, maxNewTokens=32768 |
| IFEval (prompt-level strict) | 51.94 | greedy, maxNewTokens=32768 |
| IFEval (prompt-level loose) | 57.30 | greedy, maxNewTokens=32768 |
| IFEval (instruction-level strict) | 62.59 | greedy, maxNewTokens=32768 |
| IFEval (instruction-level loose) | 67.51 | greedy, maxNewTokens=32768 |
| GPQA-Diamond | 20.20 | greedy, maxNewTokens=32768 |
| MMLU (strict letter parse) | 52.98 | greedy, maxNewTokens=32768 |
| MMLU (with boxed-value mapping) | 53.87 | greedy, maxNewTokens=32768 |
| MMLU-Pro | [TBD — overnight eval running] | greedy, maxNewTokens=32768 |
| LiveCodeBench-v6 | 2.75 | greedy, maxNewTokens=32768 |

### Thinking

Decoding: greedy, maxNewTokens=32768.

| Benchmark | Score (%) | Decoding |
| --- | ---: | --- |
| HumanEval | 37.80 | greedy, maxNewTokens=32768 |
| HumanEval+ | 34.15 | greedy, maxNewTokens=32768 |
| MBPP | 46.30 | greedy, maxNewTokens=32768 |
| MBPP+ | 38.36 | greedy, maxNewTokens=32768 |
| MATH-500 | 42.20 | greedy, maxNewTokens=32768 |
| GSM8K (strict explicit-answer parse) | 60.50 | greedy, maxNewTokens=32768 |
| IFEval (prompt-level strict) | 46.58 | greedy, maxNewTokens=32768 |
| IFEval (prompt-level loose) | 51.57 | greedy, maxNewTokens=32768 |
| GPQA-Diamond | 10.61 | greedy, maxNewTokens=32768 |
| MMLU | [TBD — overnight eval running] | greedy, maxNewTokens=32768 |
| MMLU-Pro | [TBD — overnight eval running] | greedy, maxNewTokens=32768 |
| LiveCodeBench-v6 | 3.32 | greedy, maxNewTokens=32768 |

GSM8K uses a strict explicit-answer parser that recognizes formats such as `#### 42`, boxed numerical answers, and "The answer is 42". The primary MMLU score extracts option letters; the additional MMLU row maps explicitly stated answer values to a unique matching choice.

## Reproducing the benchmarks

See [eval/README.md](eval/README.md).

## Limitations

slime-0.8B is a small model and can produce incorrect answers, faulty code, or repetitive reasoning. It may occasionally continue generating until it reaches the token limit. Verify important outputs and review generated code before running it.

## License

Apache License 2.0. See [LICENSE](LICENSE). The base model is [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B).
