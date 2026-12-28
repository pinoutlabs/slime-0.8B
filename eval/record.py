"""Record generations and resume only matching requests."""
import sys, os, json, threading, time, hashlib
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
B = os.environ.get("B", os.path.abspath("eval-work"))
for candidate in (HERE, os.path.join(B, "big-bench"), os.environ.get("J5_HARNESS_DIR", "")):
    if candidate and candidate not in sys.path:
        sys.path.insert(0, candidate)
import run_big_benchmarks as rb

bench = sys.argv[1]
args = sys.argv[2:]
parsed = rb.parseArgs(args)
out = parsed.outputDir
os.makedirs(out, exist_ok=True)
path = os.path.join(out, f"{parsed.modelName}_{bench}_raw_generations.jsonl")
lock = threading.Lock()
local = threading.local()
cache = {}
reusePaths = [path]
reuseFrom = os.environ.get("RECORD_REUSE_JSONL", "")
if reuseFrom:
    reusePaths.append(reuseFrom)
for reusePath in reusePaths:
    if os.path.exists(reusePath):
        for line in open(reusePath):
            try:
                d = json.loads(line)
                if not d.get("error"):
                    cache[d["key"]] = d["generated"]
            except Exception:
                pass

for b in rb.BENCHMARK_MAX_NEW_TOKENS:
    rb.BENCHMARK_MAX_NEW_TOKENS[b] = 32768
rb.COMPLETION_TIMEOUT_S = 7200.0

if os.environ.get("MATH500_SCREEN") == "1":
    sys.path.insert(0, HERE)
    from mathSubset import applyMathScreen
    rb.loadHfSplit = applyMathScreen(rb.loadHfSplit)

sampled = os.environ.get("EVAL_SAMPLED") == "1"
seed = int(os.environ.get("EVAL_SEED", "42"))
sampling = dict(sampled=sampled, seed=seed, temperature=0.0, top_p=1.0)
with open(parsed.gguf, "rb") as modelFile:
    modelDigest = hashlib.file_digest(modelFile, "sha256").hexdigest()
tokenizerHash = hashlib.sha256()
for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "vocab.json", "merges.txt"):
    source = Path(parsed.tokenizerDir) / name
    if source.is_file():
        tokenizerHash.update(source.read_bytes())
tokenizerDigest = tokenizerHash.hexdigest()
if sampled:
    sampling.update(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0,
                    presence_penalty=1.5 if parsed.thinking else 2.0, repeat_penalty=1.0)
    if os.environ.get("EVAL_PROFILE", "general") == "coding":
        if not parsed.thinking:
            raise ValueError("coding profile is for thinking runs")
        sampling.update(temperature=0.6, presence_penalty=0.0)
    originalSession = rb.getSession
    class SamplingSession:
        def __init__(self, s):
            self.s = s
        def post(self, *a, **kw):
            p = dict(kw["json"])
            h = hashlib.sha256(json.dumps(p["prompt"]).encode()).hexdigest()
            p.update({k:v for k,v in sampling.items() if k != "sampled"})
            p["seed"] = (seed * 1000003 + int(h[:8], 16)) % 2147483647
            kw["json"] = p
            return self.s.post(*a, **kw)
    rb.getSession = lambda: SamplingSession(originalSession())

origComplete = rb.completePrompt
origGenerate = rb.generateOne
rb.runIdentity = dict(ggufSha256=modelDigest, tokenizerSha256=tokenizerDigest, sampling=sampling,
                      thinking=parsed.thinking, maxNewTokens=32768, protocol=2)

def complete(promptIds, maxNewTokens):
    data = origComplete(promptIds, maxNewTokens)
    local.raw = data
    return data

def generate(tokenizer, userMessage, maxNewTokens, thinking):
    key = hashlib.sha256(json.dumps([rb.runIdentity, userMessage, maxNewTokens, thinking]).encode()).hexdigest()
    if key in cache:
        return dict(cache[key])
    local.raw = None
    start = time.time()
    try:
        g = origGenerate(tokenizer, userMessage, maxNewTokens, thinking)
    except Exception as e:
        with lock, open(path, "a") as f:
            f.write(json.dumps({"key":key,"userMessage":userMessage,"error":f"{type(e).__name__}: {e}"})+"\n")
        raise
    raw = local.raw or {}
    tokens = raw.get("tokens") or []
    before, marker, after = g["rawText"].rpartition("</think>")
    reasoning = before if marker else g["rawText"] if thinking or "<think>" in g["rawText"] else ""
    reasoning = reasoning.replace("<think>", "")
    def count(text):
        return len(tokenizer.encode(text, add_special_tokens=False)) if text and hasattr(tokenizer, "encode") else 0
    rec = {
        "key": key, "userMessage": userMessage, "maxNewTokens": maxNewTokens,
        "thinking": thinking, "elapsedSeconds": time.time()-start, "generated": g,
        "closedThink": bool(marker) and "<think>" not in after,
        "sampling": sampling, "runIdentity": rb.runIdentity,
        "thinkingTokens": count(reasoning),
        "answerTokens": count(g["gradedText"]), "thinkingText": reasoning, "tokens": tokens,
        "serverMetrics": {k:v for k,v in raw.items() if k not in ("tokens","content","prompt","completion_probabilities","probabilities")},
        "error": None,
    }
    with lock, open(path, "a") as f:
        f.write(json.dumps(rec, ensure_ascii=False)+"\n")
    cache[key] = g
    return g

rb.completePrompt = complete
rb.generateOne = generate
print(f"[launcher] {bench} maxNewTokens=32768 sampled={sampled} seed={seed} cached={len(cache)}", flush=True)
sys.exit(rb.main(args))
