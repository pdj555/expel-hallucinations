"""Scores from graded records. Pure functions, no I/O."""

from __future__ import annotations

import math
import random
from collections.abc import Iterable, Sequence
from typing import Any

from expel.bench import ARMS, GRADES, Record

ROWS = (*ARMS, "contract_above")  # contract_above: claims under the threshold withheld


def rates(grades: Sequence[str]) -> dict[str, float]:
    if not grades or set(grades) - set(GRADES):
        raise ValueError("rates require valid grades")
    n = len(grades)
    correct = grades.count("CORRECT") / n
    wrong = grades.count("INCORRECT") / n
    attempted = correct + wrong
    given = correct / attempted if attempted else 0.0
    f1 = 2 * correct * given / (correct + given) if correct + given else 0.0
    return {
        "correct": correct,
        "wrong": wrong,
        "declined": grades.count("NOT_ATTEMPTED") / n,
        "f1": f1,
    }


def ece(conf: Sequence[float], hit: Sequence[float], bins: int = 10) -> float:
    """Expected calibration error over equal-width confidence bins."""
    if not conf or bins < 1 or len(conf) != len(hit) or any(not 0 <= c <= 1 for c in conf):
        raise ValueError("expected paired confidence probabilities and outcomes")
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
    if not a or reps < 40:
        raise ValueError("need pairs and at least 40 resamples")
    n = len(a)
    d = [y - x for x, y in zip(a, b, strict=True)]
    if min(d) == max(d):
        return d[0], d[0], d[0]
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(d, k=n)) / n for _ in range(reps))
    return sum(d) / n, means[int(0.025 * reps)], means[int(0.975 * reps) - 1]


def paired_errors(ids: Sequence[int], by: dict[int, dict[str, Record]]) -> dict[str, Any]:
    """Compare wrong answers on the same IDs. Ties do not enter the exact test."""
    permission = {i for i in ids if by[i]["decline"].grade == "INCORRECT"}
    contract = {i for i in ids if by[i]["contract"].grade == "INCORRECT"}
    n = len(permission ^ contract)
    smaller = min(len(permission - contract), len(contract - permission))
    # Two-sided exact McNemar test, conditional on n discordant pairs.
    tail = sum(math.comb(n, k) for k in range(smaller + 1))
    return {
        "n": len(ids),
        "permission_only": sorted(permission - contract),
        "contract_only": sorted(contract - permission),
        "both": len(permission & contract),
        "neither": len(ids) - len(permission | contract),
        "p_exact": min(1.0, 2 * tail / 2**n) if n else None,
    }


def summarize(records: Iterable[Record], *, expected: int | None = None) -> dict[str, Any]:
    by: dict[int, dict[str, Record]] = {}
    for r in records:
        arms = by.setdefault(r.id, {})
        if r.arm not in ARMS or r.arm in arms:
            raise ValueError("unknown or duplicate arm for question")
        arms[r.arm] = r
    paired = sorted(
        i for i, arms in by.items() if all(a in arms and arms[a].complete for a in ARMS)
    )
    if not paired:
        raise ValueError("no question has a graded record in every arm and threshold view")

    if expected is not None and expected < len(by):
        raise ValueError("more questions than expected")
    clean = [i for i in paired if all(r.error is None for r in by[i].values())]
    grades = {a: [by[i][a].grade for i in paired] for a in ARMS}
    contract = [by[i]["contract"] for i in paired]
    grades["contract_above"] = [r.grade_above for r in contract]
    transitions = {before: dict.fromkeys(GRADES, 0) for before in GRADES}
    for before, after in zip(grades["decline"], grades["contract"], strict=True):
        transitions[before][after] += 1
    out: dict[str, Any] = {
        "n": len(paired),
        "permission_to_contract": transitions,
        "paired_errors": paired_errors(paired, by),
        "without_failures": paired_errors(clean, by),
        "expected": len(by) if expected is None else expected,
        "complete": {a: sum(a in row and row[a].complete for row in by.values()) for a in ARMS},
        "counts": {k: {g: grades[k].count(g) for g in GRADES} for k in ROWS},
        "rows": {k: rates(grades[k]) for k in ROWS},
    }

    def flag(arm: str, grade: str) -> list[float]:
        return [float(g == grade) for g in grades[arm]]

    for baseline, variants in (("decline", ROWS[2:]), ("plain", ROWS[1:])):
        out[f"vs_{baseline}"] = {
            k: {
                m: paired_diff(flag(baseline, g), flag(k, g))
                for m, g in (("wrong", "INCORRECT"), ("correct", "CORRECT"))
            }
            for k in variants
        }

    # A grade on a concatenation is not a label for its most confident claim.
    attempted = [r for r in contract if r.grade in ("CORRECT", "INCORRECT")]
    judged = [
        r
        for r in attempted
        if r.confidence is not None
        and sum(s["kind"] in ("inference", "cited") for s in r.spans or []) == 1
    ]
    conf = [r.confidence for r in judged]
    hit = [float(r.grade == "CORRECT") for r in judged]
    out["calibration"] = {
        "n": len(judged),
        "attempted": len(attempted),
        "ece": ece(conf, hit) if judged else None,
        "brier": brier(conf, hit) if judged else None,
        "mean_confidence": sum(conf) / len(conf) if judged else None,
        "accuracy": sum(hit) / len(hit) if judged else None,
    }
    out["refusals"] = {a: sum(by[i][a].stop_reason == "refusal" for i in paired) for a in ARMS}
    out["failures"] = {a: sum(by[i][a].error is not None for i in paired) for a in ARMS}
    out["contract_failures"] = out["failures"]["contract"]
    return out
