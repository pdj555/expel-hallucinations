"""Scores from graded records. Pure functions, no I/O."""

from __future__ import annotations

import random
from collections.abc import Iterable, Sequence
from typing import Any

from expel.bench import ARMS, Record

ROWS = (*ARMS, "contract_above")  # contract_above: claims under the threshold withheld


def rates(grades: Sequence[str]) -> dict[str, float]:
    n = len(grades)
    correct = grades.count("CORRECT") / n
    wrong = grades.count("INCORRECT") / n
    attempted = correct + wrong
    given = correct / attempted if attempted else 0.0
    f1 = 2 * correct * given / (correct + given) if correct + given else 0.0
    return {"correct": correct, "wrong": wrong, "declined": 1 - attempted, "f1": f1}


def ece(conf: Sequence[float], hit: Sequence[float], bins: int = 10) -> float:
    """Expected calibration error over equal-width confidence bins."""
    groups: dict[int, list[int]] = {}
    for i, c in enumerate(conf):
        groups.setdefault(min(int(c * bins), bins - 1), []).append(i)
    total = 0.0
    for idx in groups.values():
        gap = sum(conf[i] for i in idx) / len(idx) - sum(hit[i] for i in idx) / len(idx)
        total += len(idx) * abs(gap)
    return total / len(conf)


def brier(conf: Sequence[float], hit: Sequence[float]) -> float:
    return sum((c - h) ** 2 for c, h in zip(conf, hit, strict=True)) / len(conf)


def paired_diff(
    a: Sequence[float], b: Sequence[float], reps: int = 4000, seed: int = 0
) -> tuple[float, float, float]:
    """mean(b) - mean(a) with a 95% bootstrap interval, resampling questions."""
    n = len(a)
    d = [y - x for x, y in zip(a, b, strict=True)]
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(d, k=n)) / n for _ in range(reps))
    return sum(d) / n, means[int(0.025 * reps)], means[int(0.975 * reps) - 1]


def summarize(records: Iterable[Record]) -> dict[str, Any]:
    by: dict[int, dict[str, Record]] = {}
    for r in records:
        if r.grade != "ERROR":
            by.setdefault(r.id, {})[r.arm] = r
    paired = sorted(i for i, arms in by.items() if all(a in arms for a in ARMS))
    if not paired:
        raise ValueError("no question has a graded record in every arm")

    grades = {a: [by[i][a].grade for i in paired] for a in ARMS}
    grades["contract_above"] = [by[i]["contract"].grade_above or "ERROR" for i in paired]
    out: dict[str, Any] = {"n": len(paired), "rows": {k: rates(grades[k]) for k in ROWS}}

    def flag(arm: str, grade: str) -> list[float]:
        return [1.0 if g == grade else 0.0 for g in grades[arm]]

    out["vs_plain"] = {
        k: {
            m: paired_diff(flag("plain", g), flag(k, g))
            for m, g in (("wrong", "INCORRECT"), ("correct", "CORRECT"))
        }
        for k in ROWS[1:]
    }

    judged = [
        by[i]["contract"]
        for i in paired
        if by[i]["contract"].confidence is not None
        and by[i]["contract"].grade in ("CORRECT", "INCORRECT")
    ]
    conf = [r.confidence for r in judged]
    hit = [1.0 if r.grade == "CORRECT" else 0.0 for r in judged]
    out["calibration"] = {
        "n": len(judged),
        "ece": ece(conf, hit) if judged else None,
        "brier": brier(conf, hit) if judged else None,
        "mean_confidence": sum(conf) / len(conf) if judged else None,
        "accuracy": sum(hit) / len(hit) if judged else None,
    }
    contract = [by[i]["contract"] for i in paired]
    out["refusals"] = {a: sum(by[i][a].stop_reason == "refusal" for i in paired) for a in ARMS}
    out["contract_failures"] = sum(r.error is not None for r in contract)
    return out
