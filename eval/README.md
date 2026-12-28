# Reproducing slime-0.8B benchmarks

The release benchmarks use the BF16 GGUF, greedy decoding, and `maxNewTokens=32768`. Run thinking and non-thinking modes separately. Use Python 3.11 or newer and a recent llama.cpp build supporting the `qwen35` architecture.

## Setup

From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r eval/requirements.txt huggingface_hub

hf download pinoutlabs/slime-0.8B-GGUF slime-0.8B-BF16.gguf --local-dir eval-work/model
hf download pinoutlabs/slime-0.8B --include 'tokenizer*' 'vocab.json' 'merges.txt' 'chat_template.jinja' 'special_tokens_map.json' 'config.json' --local-dir eval-work/tokenizer

python eval/prepare_data.py --benchmark gsm8k
python eval/prepare_data.py --benchmark mmlu
```

Build `llama-server` from [llama.cpp](https://github.com/ggml-org/llama.cpp) and put it on your PATH, or pass `--llama-server /path/to/llama-server`. The harness starts the server with GPU offloading enabled.

Most datasets are downloaded automatically. GPQA Diamond is gated and is not redistributed here; obtain the original CSV and run:

```bash
python eval/prepare_data.py --benchmark gpqa --gpqa-csv /path/to/gpqa_diamond.csv
```

For LiveCodeBench-v6, install [LiveCodeBench](https://github.com/LiveCodeBench/LiveCodeBench) separately and make `lcb_runner` importable. For IFEval, install the NLTK resources required by `lm-eval`:

```bash
python -m nltk.downloader punkt punkt_tab
```

## Run

```bash
# Non-thinking (default)
python eval/run.py --benchmark gsm8k \
  --gguf eval-work/model/slime-0.8B-BF16.gguf \
  --tokenizer-dir eval-work/tokenizer --no-thinking

# Thinking
python eval/run.py --benchmark gsm8k \
  --gguf eval-work/model/slime-0.8B-BF16.gguf \
  --tokenizer-dir eval-work/tokenizer --thinking
```

Supported benchmarks: `humanevalplus`, `mbpp`, `math500`, `gsm8k`, `ifeval`, `gpqa`, `mmlu`, `mmlupro`, and `livecodebench`. Results are written to `eval-work/results/<mode>/<benchmark>/`. Rerunning into the same output directory resumes saved generations.

Coding benchmarks execute generated code. Run them in an isolated environment.

## Rescoring GSM8K and MMLU

The initial GSM8K harness extracts only `#### <number>`. The reported GSM8K scores use the explicit-answer rescoring script below. It also provides the additional MMLU score that maps answer values to choices.

```bash
python eval/rescore.py gsm8k eval-work/results/slime-0.8B-thinking/gsm8k/slime-0.8B-thinking_gsm8k_predictions.jsonl
python eval/rescore.py mmlu eval-work/results/slime-0.8B-nonthinking/mmlu/slime-0.8B-nonthinking_mmlu32k_predictions.jsonl
```
