<div align="center">

# slime-0.8B

**A small open-weights model for coding, math and reasoning, by Pinout Labs.**

[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-slime--0.8B-FFD21E)](https://huggingface.co/pinoutlabs/slime-0.8B)
[![GGUF](https://img.shields.io/badge/%F0%9F%A4%97%20GGUF-BF16%20%C2%B7%20Q8__0%20%C2%B7%20Q4__K__M-FFD21E)](https://huggingface.co/pinoutlabs/slime-0.8B-GGUF)
[![Ollama](https://img.shields.io/badge/Ollama-imisbahk%2Fslime-000000)](https://ollama.com/imisbahk/slime)
[![License](https://img.shields.io/badge/License-Apache--2.0-blue)](LICENSE)

</div>

## Model summary

**slime-0.8B** is an open-weights language model from **Pinout Labs**, post-trained from [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) with a focus on coding, math and reasoning. This release is checkpoint **J4-B**, released on 29 December 2026 under the Apache License 2.0.

### Key features

- **Small enough to run locally.** 752M parameters (BF16 safetensors, about 1.5 GB). The Q4_K_M GGUF is about 535 MB.
- **Two modes.** *Thinking* mode writes a reasoning trace inside `<think> ... </think>` before answering. *Non-thinking* mode answers directly. Thinking is on by default.
- **Coding, math and reasoning focus.** Evaluated on HumanEval(+), MBPP(+), LiveCodeBench v6, MATH-500, GSM8K, MMLU, MMLU-Pro, GPQA-Diamond and IFEval.
- **Long native context.** 262,144 tokens, inherited from the base model.
- **Multiple formats.** BF16 safetensors, GGUF (BF16, Q8_0, Q4_K_M) and Ollama. MLX weights for Apple Silicon are coming soon.

### Model details

| | |
| --- | --- |
| Developer | Pinout Labs |
| Base model | [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) |
| Checkpoint | J4-B |
| Parameters | 752,393,024 |
| Architecture | `Qwen3_5ForCausalLM` (GGUF: `qwen35`), 24 layers, hidden size 1024 |
| Context length | 262,144 tokens (native) |
| Precision | BF16 |
| Modes | Thinking (default) and non-thinking |
| License | Apache-2.0 |
| Release date | 29 December 2026 |

## Downloads

| Format | Where |
| --- | --- |
| BF16 safetensors | [pinoutlabs/slime-0.8B](https://huggingface.co/pinoutlabs/slime-0.8B) |
| GGUF: BF16, Q8_0, Q4_K_M | [pinoutlabs/slime-0.8B-GGUF](https://huggingface.co/pinoutlabs/slime-0.8B-GGUF) |
| Ollama | [ollama.com/imisbahk/slime](https://ollama.com/imisbahk/slime) |
| MLX (Apple Silicon) | Coming soon |
| Code, Modelfiles, eval scripts | [github.com/pinoutlabs/slime-0.8B](https://github.com/pinoutlabs/slime-0.8B) |

## Quickstart

Use a recent version of your runtime with Qwen3.5 support.

### Ollama

```bash
ollama run imisbahk/slime            # Q4_K_M (same as :0.8b and :0.8b-q4_k_m)
ollama run imisbahk/slime:0.8b-q8_0   # Q8_0
```

Thinking is on by default. Pass `--think=false` for non-thinking mode, or `--think=true` to be explicit.

To build from the included Modelfiles:

```bash
hf download pinoutlabs/slime-0.8B-GGUF slime-0.8B-Q4_K_M.gguf --local-dir ollama
ollama create slime-0.8b -f ollama/Modelfile.q4_k_m
ollama run slime-0.8b
```

The other Modelfiles are `ollama/Modelfile.q8_0` and `ollama/Modelfile.bf16`. Download the matching GGUF into the same directory before creating those variants.

### llama.cpp

```bash
# Thinking (default)
llama-cli -hf pinoutlabs/slime-0.8B-GGUF:Q4_K_M -c 8192 --jinja -cnv

# Non-thinking
llama-cli -hf pinoutlabs/slime-0.8B-GGUF:Q4_K_M -c 8192 --jinja -cnv \
  --chat-template-kwargs '{"enable_thinking":false}'
```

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

messages = [{"role": "user", "content": "Write a Python function that returns the n-th Fibonacci number."}]
inputs = tokenizer.apply_chat_template(
    messages,
    add_generation_prompt=True,
    enable_thinking=True,  # Set to False for non-thinking mode.
    tokenize=True,
    return_dict=True,
    return_tensors="pt",
).to(model.device)

output = model.generate(
    **inputs,
    max_new_tokens=8192,
    do_sample=True,
    temperature=0.7,
    top_p=0.8,
    top_k=20,
    eos_token_id=[248046, 248044],
    pad_token_id=248044,
)
print(tokenizer.decode(output[0, inputs["input_ids"].shape[-1]:], skip_special_tokens=True))
```

In thinking mode, the output starts with the reasoning trace and ends it with `</think>`; the final answer follows.

### vLLM

```bash
pip install -U vllm
vllm serve pinoutlabs/slime-0.8B --dtype bfloat16 --max-model-len 32768
```

### MLX (Apple Silicon)

Coming soon.

### Recommended sampling

| Parameter | Value |
| --- | ---: |
| temperature | 0.7 |
| top_p | 0.8 |
| top_k | 20 |

These are the defaults in the release Ollama Modelfiles (`num_ctx 8192`). The benchmarks below were run with greedy decoding, not sampling.

## Benchmarks

<div align="center">
<img src="assets/benchmarks.png" alt="slime-0.8B benchmark scores, best of thinking and non-thinking" width="820">
</div>

Each score below is the better of the thinking and non-thinking results for that benchmark. The superscript shows which mode produced it: <sup>T</sup> = thinking, <sup>NT</sup> = non-thinking.

| Benchmark | slime-0.8B |
| --- | ---: |
| HumanEval | 37.80<sup>T</sup> |
| HumanEval+ | 34.15<sup>T</sup> |
| MBPP | 48.15<sup>NT</sup> |
| MBPP+ | 40.74<sup>NT</sup> |
| LiveCodeBench v6 | 3.32<sup>T</sup> |
| MATH-500 | 42.20<sup>T</sup> |
| GSM8K | 65.73<sup>NT</sup> |
| MMLU | 53.87<sup>NT</sup> |
| MMLU-Pro | 29.18<sup>T</sup> |
| GPQA-Diamond | 20.20<sup>NT</sup> |
| IFEval (prompt strict / loose) | 51.94<sup>NT</sup> / 57.30<sup>NT</sup> |

All scores are percentages, measured on the BF16 weights with greedy decoding and up to 32,768 new tokens. Quantized GGUF files were not benchmarked separately.

### Thinking vs non-thinking

| Benchmark | Thinking | Non-thinking |
| --- | ---: | ---: |
| HumanEval | **37.80** | 35.37 |
| HumanEval+ | **34.15** | 31.10 |
| MBPP | 46.30 | **48.15** |
| MBPP+ | 38.36 | **40.74** |
| LiveCodeBench v6 | **3.32** | 2.75 |
| MATH-500 | **42.20** | 39.60 |
| GSM8K | 60.50 | **65.73** |
| MMLU | 50.63 | **53.87** |
| MMLU-Pro | 29.18 | 28.88 |
| GPQA-Diamond | 10.61 | **20.20** |
| IFEval (prompt strict) | 46.58 | **51.94** |
| IFEval (prompt loose) | 51.57 | **57.30** |

**Scoring notes**

- GSM8K uses a strict explicit-answer parser that accepts formats such as `#### 42`, boxed numbers and "The answer is 42".
- The MMLU non-thinking score (53.87) maps explicitly stated answer values to a unique matching choice. With plain option-letter extraction, the non-thinking score is 52.98.
- MMLU-Pro is scored by extracting the letter from "the answer is (X)". Answers with no readable letter count as wrong.
- In thinking mode, some answers reach the 32,768-token limit without finishing; these count as wrong.

### Comparison with small models

<div align="center">
<img src="assets/comparison.png" alt="slime-0.8B compared with Qwen3.5-0.8B, IBM Granite 4.0 350M and Meta MobileLLM-R1.5-950M" width="980">
</div>

| Benchmark | slime-0.8B | Qwen3.5-0.8B | Granite 4.0 350M | MobileLLM-R1.5-950M |
| --- | ---: | ---: | ---: | ---: |
| HumanEval | 37.80<sup>T</sup> | – | 39 | – |
| HumanEval+ | 34.15<sup>T</sup> | – | 37 | – |
| MBPP | 48.15<sup>NT</sup> | – | 48 | – |
| MBPP+ | 40.74<sup>NT</sup> | – | 38 | – |
| LiveCodeBench v6 | 3.32<sup>T</sup> | – | – | 29.1 |
| MATH-500 | 42.20<sup>T</sup> | – | – | 86.6 |
| GSM8K | 65.73<sup>NT</sup> | – | 30.71 | 82.6 |
| MMLU | 53.87<sup>NT</sup> | – | 35.01 | – |
| MMLU-Pro | 29.18<sup>T</sup> | 42.3 | 12.13 | – |
| GPQA-Diamond | 20.20<sup>NT</sup> | 11.9 | 24.11 | – |
| IFEval (prompt strict) | 51.94<sup>NT</sup> | 52.1 | 49.17 | – |

"–" means the score is not published on that model's card.

<small>

- **slime-0.8B:** our runs on the BF16 weights, greedy decoding, max 32,768 new tokens. <sup>T</sup> = thinking, <sup>NT</sup> = non-thinking; each score is the better of the two modes.
- **Qwen3.5-0.8B:** from its [official card](https://huggingface.co/Qwen/Qwen3.5-0.8B), sampling decoding (temperature 1.0). MMLU-Pro 42.3 and GPQA 11.9 are thinking, IFEval 52.1 is non-thinking. Its GPQA is labelled "GPQA"; its IFEval metric is not stated.
- **Granite 4.0 350M:** from [IBM's card](https://huggingface.co/ibm-granite/granite-4.0-350m). MMLU 5-shot, MMLU-Pro 5-shot CoT, GPQA 0-shot CoT on the full GPQA set (not Diamond), GSM8K 8-shot, code pass@1.
- **MobileLLM-R1.5-950M:** from [Meta's card](https://huggingface.co/facebook/MobileLLM-R1.5-950M). LiveCodeBench is average pass@1 over 16 samples; MATH-500 and GSM8K are 0-shot pass@1.

</small>

Reproduction scripts are in [eval/](eval/README.md).

## Repository contents

| Path | Contents |
| --- | --- |
| [`ollama/`](ollama/) | Ollama Modelfiles for BF16, Q8_0 and Q4_K_M |
| [`eval/`](eval/README.md) | Benchmark harness and rescoring scripts |
| [`assets/`](assets/) | Benchmark and comparison charts, and the scripts that generate them |

## Limitations

- **Small model.** slime-0.8B can give incorrect answers, write faulty code, or reason incorrectly while sounding confident. Check important outputs and review generated code before running it.
- **Tool calling is not trained for this release.** Do not rely on it for function calling or agent workflows.
- **Long or looping generations.** The model can sometimes repeat itself and keep generating up to the token limit, especially in thinking mode. Set a sensible `max_new_tokens` for your use case.
- **Hard benchmarks.** Scores on competition-style coding (LiveCodeBench) and graduate-level science (GPQA-Diamond) are low.
- **Quantization.** Benchmarks were run on BF16 weights only; quantized versions may score differently.

## License

Apache License 2.0. See [LICENSE](LICENSE). The base model, [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B), is also Apache-2.0.

## Citation

```bibtex
@misc{slime08b2026,
  title        = {slime-0.8B},
  author       = {{Pinout Labs}},
  year         = {2026},
  howpublished = {\url{https://huggingface.co/pinoutlabs/slime-0.8B}}
}
```
