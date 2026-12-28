"""Letter-only extraction shared by initial MMLU, retries and new MC tasks."""
import re


def prompt(row):
    subject = row["subject"].replace("_", " ")
    choices = "\n".join(f"{letter}. {choice}" for letter, choice in zip("ABCD", row["choices"], strict=True))
    return (f"The following is a multiple choice question about {subject}.\n\n"
            f"{row['question']}\n{choices}\n\n"
            "Answer with the letter of the correct choice (A, B, C, or D) only.\nAnswer:")


def answerText(text, thinking=False):
    text = re.split(r"<\|(?:im_end|endoftext|im_start)\|>", text or "", 1)[0]
    parts = re.split(r"</think>", text, flags=re.I)
    if (thinking and len(parts) == 1) or "<think>" in parts[-1].lower():
        return ""
    # Keep indentation of Python body completions.
    return parts[-1].lstrip("\r\n").rstrip()


def boxedLetter(value):
    value = re.sub(r"\\(?:text|mathrm|mathbf|textbf)\s*\{([^{}]*)\}", r"\1", value)
    match = re.fullmatch(r"[\s$*(\[]*([A-Ja-j])[\s$*)\].:]*", value)
    return match[1].upper() if match else None


def extract(text, letters="ABCD", *, legacy=True):
    text = answerText(text).strip()
    whole = boxedLetter(text)
    if whole and whole in letters:
        return whole, "whole"
    # A terminal box is a declaration, even if it is a number or an invalid
    # option. Never substitute a variable from earlier calculations for it.
    if "\\boxed" in text:
        tail = text.rsplit("\\boxed", 1)[1].lstrip()
        if tail.startswith("{"):
            depth = 1
            for pos, char in enumerate(tail[1:], 1):
                depth += (char == "{") - (char == "}")
                if depth == 0:
                    if not tail[pos + 1:].strip(" \t\r\n.$*!)]\\"):
                        letter = boxedLetter(tail[1:pos])
                        return (letter, "explicit") if letter and letter in letters else (None, None)
                    break

    candidates = []
    patterns = [
        r"\\boxed\s*\{\s*(?:\\(?:text|mathrm|mathbf|textbf)\s*\{)?\s*\(?([A-Ja-j])\)?\s*\}",
        r"(?i:\banswer\b\s*(?:is\b|:)?\s*(?:definitely\s+|option\s+|choice\s+)?)[:\s*$\[(]*([A-Ja-j])\b",
        r"(?m)^[ \t]*[*$(\[]*([A-Ja-j])[\])$*:.\t ]*$",
        r"(?i:\b(?:answer|option|choice)\b[^\n]{0,100}?\bis\s+)\(?([A-J])\b",
    ]
    if legacy:
        patterns.extend([
            r"(?i:\b(?:option|choice))\s*\(?([A-Da-d])\)?[.!\s]*$",
            r"(?i:\boption\s+)([A-D])(?i:\s+is\s+correct\b)",
        ])
    for pattern in patterns:
        for match in re.finditer(pattern, text):
            if match[1] in "Aa" and re.match(r"\s+[a-z]", text[match.end(1):]):
                continue
            candidates.append((match.start(1), match[1].upper()))
    if candidates:
        pos, letter = max(candidates)
        if re.match(r"[)*$\]]*\s*(?:,|/|or\b|and\b)\s*[(\[*$]*[A-J]\b", text[pos + 1:]):
            return None, None
        return (letter, "explicit") if letter in letters else (None, None)
    labels = set(re.findall(r"(?m)(?:^[ \t]*\(?|\*\*|(?i:\bstatement ))([A-J])[.)][ \t]+\S", text))
    if len(labels) == 1:
        label = labels.pop()
        if label in letters:
            return label, "standalone_label"
    return None, None
