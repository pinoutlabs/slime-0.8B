#!/usr/bin/env python3
"""Deterministic stratified MATH-500 screen subset (64 prompts by subject/level)."""

from __future__ import annotations

import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

SCREEN_SIZE = 64
SCREEN_SEED = 42
MATH_REPO = "HuggingFaceH4/MATH-500"
MATH_SPLIT = "test"


def stratumKey(row: Mapping[str, Any]) -> str:
    return f"{row.get('subject', '')}|{row.get('level', '')}"


def rowSortKey(row: Mapping[str, Any], index: int) -> str:
    uniqueId = str(row.get("unique_id") or row.get("uniqueId") or index)
    return hashlib.sha256(f"{SCREEN_SEED}:{uniqueId}:{index}".encode()).hexdigest()


def allocateCounts(stratumSizes: Mapping[str, int], total: int) -> dict[str, int]:
    """Largest-remainder allocation; every non-empty stratum gets at least one item when possible."""
    names = sorted(stratumSizes)
    if not names:
        raise ValueError("MATH-500 screen needs at least one stratum")
    population = sum(stratumSizes[name] for name in names)
    if total <= 0 or total > population:
        raise ValueError(f"screen size {total} is invalid for {population} MATH-500 rows")
    raw = {name: (stratumSizes[name] * total) / population for name in names}
    counts = {name: min(stratumSizes[name], int(raw[name])) for name in names}
    if total >= len(names):
        for name in names:
            if counts[name] == 0 and stratumSizes[name] > 0:
                counts[name] = 1
    leftover = total - sum(counts.values())
    remainders = sorted(
        names,
        key=lambda name: (raw[name] - int(raw[name]), stratumSizes[name], name),
        reverse=True,
    )
    cursor = 0
    while leftover > 0:
        name = remainders[cursor % len(remainders)]
        if counts[name] < stratumSizes[name]:
            counts[name] += 1
            leftover -= 1
        cursor += 1
        if cursor > total * len(names) * 4:
            raise RuntimeError("failed to allocate MATH-500 screen counts")
    while leftover < 0:
        donors = [name for name in names if counts[name] > (1 if total >= len(names) else 0)]
        if not donors:
            raise RuntimeError("failed to shrink MATH-500 screen counts")
        name = min(donors, key=lambda item: (counts[item], item))
        counts[name] -= 1
        leftover += 1
    if sum(counts.values()) != total:
        raise RuntimeError(f"allocated {sum(counts.values())} MATH-500 rows, expected {total}")
    return counts


def selectScreenRows(rows: Sequence[Mapping[str, Any]], *, size: int = SCREEN_SIZE) -> list[dict[str, Any]]:
    grouped: dict[str, list[tuple[int, Mapping[str, Any]]]] = defaultdict(list)
    for index, row in enumerate(rows):
        grouped[stratumKey(row)].append((index, row))
    counts = allocateCounts({name: len(items) for name, items in grouped.items()}, size)
    chosen: list[tuple[int, Mapping[str, Any]]] = []
    for name in sorted(grouped):
        ranked = sorted(grouped[name], key=lambda item: rowSortKey(item[1], item[0]))
        chosen.extend(ranked[: counts[name]])
    chosen.sort(key=lambda item: item[0])
    return [dict(row) for _, row in chosen]


def screenDigest(rows: Sequence[Mapping[str, Any]]) -> str:
    payload = [
        {
            "uniqueId": row.get("unique_id") or row.get("uniqueId"),
            "subject": row.get("subject"),
            "level": row.get("level"),
            "problem": row.get("problem"),
        }
        for row in rows
    ]
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def writeScreenManifest(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "benchmark": "math500",
        "dataset": MATH_REPO,
        "split": MATH_SPLIT,
        "size": len(rows),
        "seed": SCREEN_SEED,
        "stratify": ["subject", "level"],
        "digest": screenDigest(rows),
        "uniqueIds": [row.get("unique_id") or row.get("uniqueId") for row in rows],
        "strata": {},
    }
    for row in rows:
        key = stratumKey(row)
        payload["strata"][key] = payload["strata"].get(key, 0) + 1
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def loadCachedMath500() -> list[dict[str, Any]]:
    from datasets import load_dataset

    dataset = load_dataset(MATH_REPO, split=MATH_SPLIT)
    return [{key: row[key] for key in row} for row in dataset]


def applyMathScreen(loadHfSplit):
    """Wrap harness loadHfSplit so math500 uses the frozen stratified 64-row subset."""

    def wrapped(repo: str, split: str, limit: int | None):
        rows = loadHfSplit(repo, split, None if repo == MATH_REPO else limit)
        if repo != MATH_REPO:
            return rows if limit is None else rows[:limit]
        selected = selectScreenRows(rows, size=SCREEN_SIZE)
        manifest = os.environ.get("MATH500_SCREEN_MANIFEST")
        if manifest:
            writeScreenManifest(Path(manifest), selected)
        print(
            f"[math-screen] selected {len(selected)}/{len(rows)} MATH-500 rows "
            f"digest={screenDigest(selected)}",
            flush=True,
        )
        return selected

    return wrapped


def selfCheck() -> None:
    rows = []
    subjects = ["Algebra", "Geometry", "Number Theory", "Prealgebra"]
    for subjectIndex, subject in enumerate(subjects):
        for level in range(1, 6):
            for item in range(3 + subjectIndex):
                rows.append(
                    {
                        "unique_id": f"{subject}-{level}-{item}",
                        "subject": subject,
                        "level": level,
                        "problem": f"{subject} L{level} #{item}",
                        "answer": "1",
                    }
                )
    selected = selectScreenRows(rows, size=20)
    again = selectScreenRows(rows, size=20)
    assert [row["unique_id"] for row in selected] == [row["unique_id"] for row in again]
    assert len(selected) == 20
    strata = {(row["subject"], row["level"]) for row in selected}
    assert len(strata) == 20
    print("mathSubset self-check ok", screenDigest(selected))


if __name__ == "__main__":
    selfCheck()
