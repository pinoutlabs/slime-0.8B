"""Rescore saved prediction JSONL files without regenerating model outputs."""
import json, re, collections, sys

NUM = r"-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|-?\.\d+"

def to_float(s):
    if s is None: return None
    s = s.strip().replace(",", "").replace("$", "").rstrip(".")
    try: return float(s)
    except: return None

def boxed_all(text):
    """Return list of (start, content) for \boxed{...}."""
    out = []; i = 0
    while True:
        j = text.find("\\boxed", i)
        if j < 0: break
        k = j + 6
        while k < len(text) and text[k] == " ": k += 1
        if k >= len(text) or text[k] != "{":
            i = j + 6; continue
        depth = 1; p = k + 1
        while p < len(text) and depth:
            depth += (text[p] == "{") - (text[p] == "}")
            p += 1
        out.append((j, text[k+1:p-1] if depth == 0 else text[k+1:], p))
        i = p
    return out

def strip_special(t):
    return re.split(r"<\|(?:im_end|endoftext|im_start)\|>", t or "", maxsplit=1)[0]

# ---------------- GSM8K ----------------
def gsm_number_from(s):
    """Pull a single numeric value out of a short answer span."""
    s = s.replace("\\$", "$").replace("\\,", ",").replace("\\!", "")
    s = re.sub(r"\\(?:text|mathrm|mbox)\s*\{([^{}]*)\}", r"\1", s)
    m = re.search(NUM, s)
    return m.group(0) if m else None

def gsm_strict(text):
    """Explicit final-answer declarations only. Returns (value, source) using the LAST declaration."""
    cands = []  # (pos, value, source)
    for m in re.finditer(r"####\s*\$?\s*(" + NUM + ")", text):
        cands.append((m.start(), m.group(1), "####"))
    for (j, content, p) in boxed_all(text):
        v = gsm_number_from(content)
        if v is not None:
            cands.append((j, v, "boxed"))
    for m in re.finditer(r"(?i)(?:final\s+answer|answer)\s*(?:is|:|=)?\s*[:\s]*\(?\s*\$?\s*(" + NUM + ")", text):
        cands.append((m.start(), m.group(1), "answer_is"))
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    if lines:
        m = re.fullmatch(r"\$?\s*(" + NUM + r")\s*\$?\.?\s*(?:####)?", lines[-1])
        if m:
            cands.append((len(text), m.group(1), "final_line_number"))
    if not cands:
        return None, None
    pos, v, src = max(cands, key=lambda c: c[0])
    # If the last declaration is a bare '####' marker preceded by a boxed/answer on the same tail, max pos handles it.
    return v, src

def gsm_flexible(text):
    ms = re.findall(NUM, text.replace("\\,", ","))
    return ms[-1] if ms else None

def gsm_harness(text):
    m = re.search(r"#### (\-?[0-9\.\,]+)", text)
    return m[1].replace(",", "") if m else None

def analyze_gsm(path, thinking):
    rows = [json.loads(l) for l in open(path)]
    n = len(rows)
    res = {"n": n}
    harness_correct = sum(r["correct"] for r in rows)
    res["harness"] = {"nCorrect": harness_correct, "accuracy": harness_correct / n,
                      "unparseable": sum(r["extracted"] is None for r in rows),
                      "hitLimit": sum(r["hitLimit"] for r in rows)}
    un = [r for r in rows if r["extracted"] is None]
    res["unparseable_breakdown"] = {
        "total": len(un),
        "hitLimit": sum(r["hitLimit"] for r in un),
        "finishedCleanly": sum(not r["hitLimit"] for r in un),
        "emptyGradedText": sum(not r["gradedText"].strip() for r in un),
        "neverClosedThink": sum("</think>" not in r["rawText"] for r in un),
    }
    # format classification of clean unparseable, on graded (post-</think>) text
    fmt = collections.Counter()
    for r in un:
        g = r["gradedText"]
        if not g.strip():
            fmt["empty post-</think> answer (hit limit or never closed </think>)" if r["hitLimit"] or "</think>" not in r["rawText"] else "empty post-</think> answer"] += 1
            continue
        tags = []
        if boxed_all(g): tags.append("\\boxed{num}")
        if re.search(r"(?i)(?:final\s+answer|answer)\s*(?:is|:)", g): tags.append("'answer is'")
        if "####" in g: tags.append("bare '####' marker (no number after it)")
        if not tags and re.search(NUM, g): tags.append("plain number only (no marker)")
        if not tags: tags.append("no number at all")
        key = ("hitLimit | " if r["hitLimit"] else "clean | ") + " + ".join(tags)
        fmt[key] += 1
    res["unparseable_format_counts"] = dict(fmt.most_common())

    # numeric-equality check on harness-parsed rows (trailing '.' etc.)
    parsed = [r for r in rows if r["extracted"] is not None]
    res["harness_parsed_rows"] = len(parsed)
    res["harness_parsed_but_wrong_only_due_to_string_compare"] = sum(
        (not r["correct"]) and to_float(r["extracted"]) is not None and to_float(r["extracted"]) == to_float(r["gold"]) for r in parsed)

    per = []
    for r in rows:
        g = r["gradedText"]
        sv, src = gsm_strict(g)
        fv = gsm_flexible(g)
        gold = to_float(r["gold"])
        per.append({"index": r["index"], "gold": r["gold"], "hitLimit": r["hitLimit"], "harnessExtracted": r["extracted"],
                    "harnessCorrect": r["correct"], "strict": sv, "strictSource": src, "flex": fv,
                    "strictCorrect": sv is not None and to_float(sv) == gold,
                    "flexCorrect": fv is not None and to_float(fv) == gold,
                    "tail": g[-220:]})
    sc = sum(p["strictCorrect"] for p in per); fc = sum(p["flexCorrect"] for p in per)
    res["strict_explicit"] = {"nCorrect": sc, "n": n, "accuracy": sc / n,
                              "unparseable": sum(p["strict"] is None for p in per),
                              "sourceOfExtraction": dict(collections.Counter(p["strictSource"] for p in per).most_common()),
                              "unparseableByHitLimit": dict(collections.Counter("hitLimit" if p["hitLimit"] else "clean" for p in per if p["strict"] is None))}
    res["flexible_last_number"] = {"nCorrect": fc, "n": n, "accuracy": fc / n,
                                   "unparseable": sum(p["flex"] is None for p in per)}
    # regression check: rows the harness parsed
    res["strict_changes_on_harness_parsed_rows"] = {
        "harnessParsed": len(parsed),
        "strictDiffersFromHarness": sum(1 for p in per if p["harnessExtracted"] is not None and (p["strict"] is None or to_float(p["strict"]) != to_float(p["harnessExtracted"]))),
        "harnessCorrectNumeric": sum(1 for p in per if p["harnessExtracted"] is not None and to_float(p["harnessExtracted"]) == to_float(p["gold"])),
        "strictCorrectOnHarnessParsed": sum(1 for p in per if p["harnessExtracted"] is not None and p["strictCorrect"]),
    }
    # recovered examples: harness unparseable -> strict parsed
    rec = [p for p in per if p["harnessExtracted"] is None and p["strict"] is not None]
    res["recovered_by_strict"] = {"count": len(rec), "correct": sum(p["strictCorrect"] for p in rec),
                                 "bySource": dict(collections.Counter(p["strictSource"] for p in rec))}
    ex = []
    seen = set()
    for p in rec:
        if p["strictSource"] in seen and len(ex) >= 3: continue
        seen.add(p["strictSource"])
        ex.append({"index": p["index"], "gold": p["gold"], "strict": p["strict"], "source": p["strictSource"], "correct": p["strictCorrect"], "tail": p["tail"]})
        if len(ex) >= 6: break
    res["recovered_examples"] = ex
    res["strict_differs_examples"] = [{"index": p["index"], "gold": p["gold"], "harness": p["harnessExtracted"], "strict": p["strict"], "source": p["strictSource"], "tail": p["tail"]}
                                      for p in per if p["harnessExtracted"] is not None and (p["strict"] is None or to_float(p["strict"]) != to_float(p["harnessExtracted"]))][:8]
    # diagnostic: for rows still strict-unparseable, does the pre-</think> reasoning contain a #### number or boxed?
    still = [r for r, p in zip(rows, per) if p["strict"] is None]
    diag = collections.Counter()
    for r in still:
        raw = strip_special(r["rawText"])
        pre = raw.rsplit("</think>", 1)[0] if "</think>" in raw else raw
        v, s = gsm_strict(pre)
        diag["explicit answer inside reasoning (pre-</think>)" if v is not None else "no explicit answer anywhere"] += 1
    res["still_unparseable_after_strict_diagnostic"] = dict(diag)
    # diagnostic only: strict on full raw text (including reasoning) -- NOT a headline number
    dc = 0; dp = 0
    for r in rows:
        raw = strip_special(r["rawText"])
        v, s = gsm_strict(raw)
        if v is None:
            parts = re.split(r"</think>", raw)
            v = gsm_flexible(parts[-2]) if len(parts) > 1 else None
        if v is not None:
            dp += 1; dc += to_float(v) == to_float(r["gold"])
    res["diagnostic_including_reasoning_before_think_close"] = {"parsed": dp, "nCorrect": dc, "note": "diagnostic only; grades text before </think> when post-</think> answer missing"}
    return res, per

# ---------------- MMLU ----------------
def parse_choices(user):
    body = user[:user.rfind("\n\nAnswer with")]
    idx = body.find("\nA. ")
    block = body[idx+1:]
    parts = re.split(r"\n(?=[A-D]\. )", block)
    ch = {}
    for p in parts:
        m = re.match(r"([A-D])\. (.*)", p, re.S)
        if m: ch[m.group(1)] = m.group(2).strip()
    return ch

SUP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-")
def norm(s):
    s = s.strip()
    s = s.translate(SUP)
    s = s.replace("−", "-").replace("–", "-").replace("—", "-")
    s = re.sub(r"\\(?:text|mathrm|mathbf|textbf|mbox)\s*\{([^{}]*)\}", r"\1", s)
    s = s.replace("\\$", "$").replace("\\%", "%").replace("$", "")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = re.sub(r"\\frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}", r"(\1)/(\2)", s)
    s = re.sub(r"\\frac\s*(\d)\s*(\d)", r"(\1)/(\2)", s)
    s = re.sub(r"\\sqrt\s*\{([^{}]*)\}", r"sqrt(\1)", s)
    s = s.replace("\\sqrt", "sqrt").replace("√", "sqrt")
    s = s.replace("\\times", "x").replace("\\cdot", "x").replace("×", "x").replace("·", "*")
    s = s.replace("\\pi", "pi").replace("π", "pi")
    s = s.replace("\\infty", "inf").replace("∞", "inf").replace("inf", "inf")
    s = s.replace("^", "")
    s = s.replace("{", "").replace("}", "")
    s = s.replace("\\", "")
    s = s.lower()
    s = s.replace(",", "")
    s = re.sub(r"\s+", "", s)
    s = s.strip(".;:!*")
    return s

UNIT_RE = re.compile(r"^(\(?-?[\d./()+x\-]*\d\)?)(.*)$")
def numeric_core(s):
    """Return numeric value if s is a plain number optionally followed by a unit, else None."""
    t = s.replace("(", "").replace(")", "")
    m = re.fullmatch(r"(-?\d+(?:\.\d+)?)(?:/(\d+(?:\.\d+)?))?(.*)", t)
    if not m: return None
    unit = m.group(3)
    if unit and not re.fullmatch(r"[a-z%°/²³0-9]*", unit): return None
    if unit and re.search(r"\d", unit) and not re.fullmatch(r"[a-z%°/²³]*\d?[a-z%°/]*", unit): return None
    v = float(m.group(1))
    if m.group(2): v /= float(m.group(2))
    return v, unit

def choice_match(ans, choices):
    """Map declared answer content to a unique letter, or None."""
    a = norm(ans)
    if not a: return None, "empty"
    # direct normalized equality
    hits = [L for L, c in choices.items() if norm(c) == a]
    if len(hits) == 1: return hits[0], "exact"
    if len(hits) > 1: return None, "ambiguous"
    # numeric core with units
    na = numeric_core(a)
    if na:
        hits = []
        for L, c in choices.items():
            nc = numeric_core(norm(c))
            if nc and abs(nc[0] - na[0]) < 1e-9:
                hits.append(L)
        if len(hits) == 1: return hits[0], "numeric"
        if len(hits) > 1: return None, "ambiguous"
    # textual: choice text contained in declared answer or vice versa (unique, reasonably long)
    hits = []
    for L, c in choices.items():
        nc = norm(c)
        if len(nc) >= 4 and (nc in a or (len(a) >= 4 and a in nc)):
            hits.append(L)
    if len(hits) == 1: return hits[0], "text"
    if len(hits) > 1: return None, "ambiguous"
    return None, "nomatch"

def mmlu_declared(text):
    """Return (kind, content, pos) of the last explicit declaration: boxed or 'answer is'."""
    cands = []
    for (j, content, p) in boxed_all(text):
        cands.append((j, "boxed", content))
    for m in re.finditer(r"(?i)(?:correct\s+|final\s+)?(?:answer|option|choice)\s*(?:is|:|=)?\s*[:\s]*", text):
        tail = text[m.end():].strip()
        if tail and "\\boxed" not in tail[:3]:
            cands.append((m.start(), "answer_phrase", tail.split("\n")[0]))
    if not cands: return None
    return max(cands, key=lambda c: c[0])

def letter_only(s, letters="ABCD"):
    s2 = re.sub(r"\\(?:text|mathrm|mathbf|textbf)\s*\{([^{}]*)\}", r"\1", s)
    m = re.fullmatch(r"[\s$*(\[\"']*([A-Da-d])[\s$*)\].:!\"']*", s2)
    if m and m.group(1).upper() in letters: return m.group(1).upper()
    return None

def analyze_mmlu(path):
    rows = [json.loads(l) for l in open(path)]
    n = len(rows)
    res = {"n": n}
    hc = sum(r["correct"] for r in rows)
    res["harness"] = {"nCorrect": hc, "accuracy": hc / n, "unparseable": sum(r["extracted"] is None for r in rows),
                      "hitLimit": sum(r["hitLimit"] for r in rows)}
    un = [r for r in rows if r["extracted"] is None]
    res["unparseable_breakdown"] = {"total": len(un), "hitLimit": sum(r["hitLimit"] for r in un),
                                    "finishedCleanly": sum(not r["hitLimit"] for r in un)}
    fmt = collections.Counter()
    for r in un:
        g = r["gradedText"]
        b = boxed_all(g)
        if r["hitLimit"]:
            fmt["hitLimit | truncated, no final answer" + (" (has \\boxed)" if b else "")] += 1
            continue
        if b:
            last = b[-1][1]
            if letter_only(last): fmt["clean | boxed letter"] += 1
            elif re.search(r"[A-D]", last) and re.fullmatch(r"[\s,A-Dandor()]+", last): fmt["clean | boxed multiple letters"] += 1
            else: fmt["clean | boxed answer CONTENT (value/text, not letter)"] += 1
        elif re.search(r"(?i)answer\s*(?:is|:)", g):
            fmt["clean | 'answer is' phrase without letter"] += 1
        else:
            fmt["clean | prose answer, no marker"] += 1
    res["unparseable_format_counts"] = dict(fmt.most_common())

    per = []
    for r in rows:
        g = r["gradedText"]
        choices = parse_choices(r["userMessage"])
        base = r["extracted"]
        strict = base
        strict_src = "harness" if base else None
        flex = base
        flex_src = "harness" if base else None
        decl = None
        if base is None:
            decl = mmlu_declared(g)
            # strict: declared content is itself a letter
            if decl:
                L = letter_only(decl[2])
                if L:
                    strict = L; strict_src = decl[1] + "_letter"
            if strict is None:
                # (X) or **X** at very end
                m = re.search(r"(?:\(([A-D])\)|\*\*\(?([A-D])\)?\*\*|\boption\s+\(?([A-D])\)?)\s*[.!]?\s*$", g.strip())
                if m:
                    strict = next(x for x in m.groups() if x); strict_src = "terminal_letter"
            flex = strict; flex_src = strict_src
            if flex is None and decl and not (r["hitLimit"] and decl[1] == "answer_phrase"):
                L, how = choice_match(decl[2], choices)
                if L: flex = L; flex_src = decl[1] + "_content->" + how
                else: flex_src = "declared_" + how
            if flex is None and decl is None and not r["hitLimit"]:
                # prose: last sentence uniquely matches a choice text
                last = [s for s in re.split(r"(?<=[.!?])\s+|\n", g.strip()) if s.strip()]
                if last:
                    L, how = choice_match(last[-1], choices)
                    if L and how in ("text", "exact"):
                        flex = L; flex_src = "final_sentence->" + how
        per.append({"index": r["index"], "category": r["category"], "gold": r["gold"], "hitLimit": r["hitLimit"],
                    "harness": base, "strict": strict, "strictSrc": strict_src, "flex": flex, "flexSrc": flex_src,
                    "decl": decl[2][:80] if decl else None, "choices": choices, "tail": g[-200:]})
    sc = sum(p["strict"] == p["gold"] for p in per); fc = sum(p["flex"] == p["gold"] for p in per)
    res["strict_explicit_letter"] = {"nCorrect": sc, "n": n, "accuracy": sc / n, "unparseable": sum(p["strict"] is None for p in per),
                                     "unparseableByHitLimit": dict(collections.Counter("hitLimit" if p["hitLimit"] else "clean" for p in per if p["strict"] is None))}
    res["flexible_content_mapped"] = {"nCorrect": fc, "n": n, "accuracy": fc / n, "unparseable": sum(p["flex"] is None for p in per),
                                      "unparseableByHitLimit": dict(collections.Counter("hitLimit" if p["hitLimit"] else "clean" for p in per if p["flex"] is None)),
                                      "mappedBy": dict(collections.Counter(p["flexSrc"] for p in per if p["harness"] is None and p["flex"] is not None)),
                                      "remainingUnparseableReasons": dict(collections.Counter(p["flexSrc"] for p in per if p["flex"] is None).most_common())}
    newly = [p for p in per if p["harness"] is None and p["flex"] is not None]
    res["recovered_by_flexible"] = {"count": len(newly), "correct": sum(p["flex"] == p["gold"] for p in newly)}
    res["recovered_examples"] = [{"index": p["index"], "category": p["category"], "gold": p["gold"], "declared": p["decl"], "mapped": p["flex"],
                                  "how": p["flexSrc"], "correct": p["flex"] == p["gold"], "choices": p["choices"], "tail": p["tail"][-140:]}
                                 for p in newly[:8]]
    res["declared_but_unmapped_examples"] = [{"index": p["index"], "gold": p["gold"], "declared": p["decl"], "why": p["flexSrc"], "choices": p["choices"]}
                                             for p in per if p["harness"] is None and p["flex"] is None and p["decl"]][:10]
    res["badChoiceParse"] = sum(len(p["choices"]) != 4 for p in per)
    return res, per

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", choices=["gsm8k", "mmlu"])
    parser.add_argument("predictions", help="Final prediction JSONL written by the evaluation harness")
    args = parser.parse_args()
    if args.benchmark == "gsm8k":
        result, _ = analyze_gsm(args.predictions, True)
        keys = ["n", "harness", "strict_explicit"]
    else:
        result, _ = analyze_mmlu(args.predictions)
        keys = ["n", "harness", "strict_explicit_letter", "flexible_content_mapped"]
    print(json.dumps({k: result[k] for k in keys}, indent=2))
