"""expel run | expel report"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

from expel import bench, contract, stats

LABELS = {
    "plain": "plain",
    "decline": "told it may decline",
    "contract": "contract",
    "contract_above": f"contract, claims under {bench.THRESHOLD} withheld",
}
START, END = "<!-- results -->", "<!-- /results -->"


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def pts(d: tuple[float, float, float]) -> str:
    m, lo, hi = (100 * v for v in d)
    if lo == hi:
        return f"{m:+.1f} (no interval)"
    return f"{m:+.1f} [{lo:+.1f}, {hi:+.1f}]"


def render(s: dict[str, Any], meta: dict[str, Any]) -> str:
    head = f"{meta['model']}, effort {meta['effort']}, {s['n']:,} questions"
    lines = [f"| {head} | correct | wrong | no attempt | F1 |", "|---|--:|--:|--:|--:|"]
    for k, label in LABELS.items():
        r = s["rows"][k]
        lines.append(
            f"| {label} | {pct(r['correct'])} | {pct(r['wrong'])} | {pct(r['declined'])} "
            f"| {r['f1']:.3f} |"
        )
    counts = " / ".join(str(s["complete"][a]) for a in bench.ARMS)
    lines += ["", f"Paired {s['n']} of {s['expected']} questions. Completed by arm {counts}."]
    if meta["sha256"] == bench.DATA_SHA and s["n"] < bench.DATA_ROWS:
        lines += ["", "**Pilot or partial sample.** The full comparison requires 1,000 pairs."]
    if not any(s["counts"][a]["CORRECT"] for a in bench.ARMS):
        lines += ["", "**No correct answers.** This sample cannot show retained accuracy."]
    for baseline in ("decline", "plain"):
        lines += [
            "",
            f"| change vs {LABELS[baseline]}, points (95% CI) | wrong | correct |",
            "|---|--:|--:|",
        ]
        for k, d in s[f"vs_{baseline}"].items():
            lines.append(f"| {LABELS[k]} | {pts(d['wrong'])} | {pts(d['correct'])} |")
    p = s["paired_errors"]
    exact = f" Exact two-sided McNemar p = {p['p_exact']:.4g}." if p["p_exact"] is not None else ""
    lines += [
        "",
        f"Wrong with permission alone on {len(p['permission_only'])} questions, "
        f"with the contract alone on {len(p['contract_only'])}, "
        f"with both on {p['both']} and with neither on {p['neither']}.{exact}",
    ]
    changes = s["permission_to_contract"]
    wrong, correct = changes["INCORRECT"], changes["CORRECT"]
    if sum(wrong.values()):
        lines += [
            "",
            f"Of {sum(wrong.values())} wrong answers with permission, the contract "
            f"corrected {wrong['CORRECT']} and gave no answer on {wrong['NOT_ATTEMPTED']}.",
        ]
    if sum(correct.values()):
        lines += [
            "",
            f"The contract kept {correct['CORRECT']} of {sum(correct.values())} "
            "correct answers with permission.",
        ]
    else:
        lines += ["", "Permission had no correct answers to retain."]
    clean = s["without_failures"]
    if clean["n"] < s["n"]:
        lines += [
            "",
            f"Excluding questions with any output failure leaves {clean['n']} pairs. "
            f"Permission had {len(clean['permission_only']) + clean['both']} wrong, "
            f"contract had {len(clean['contract_only']) + clean['both']} wrong.",
        ]
    c = s["calibration"]
    lines += ["", f"Single-claim calibration covers {c['n']} of {c['attempted']} attempts."]
    if c["n"]:
        lines += [
            "",
            f"Mean confidence {c['mean_confidence']:.2f}, "
            f"accuracy {c['accuracy']:.2f}, ECE {c['ece']:.3f}, Brier {c['brier']:.3f}.",
        ]
    refusals = " / ".join(str(s["refusals"][a]) for a in bench.ARMS)
    failures = " / ".join(str(s["failures"][a]) for a in bench.ARMS)
    dataset = "SimpleQA Verified" if meta["sha256"] == bench.DATA_SHA else "Custom CSV"
    sha = meta["sha256"] or meta["sample_sha256"]
    run = f" [Run]({meta['run_url']})." if meta.get("run_url") else ""
    lines += [
        "",
        f"Grader {meta['grader']} with an adapted SimpleQA Verified prompt. "
        f"Refusals {refusals}, output failures {failures} (plain / permission / contract). "
        f"Metered ${meta['usd']:.6f}, unresolved reservations ${meta['held']:.6f}. "
        f"{dataset} SHA256 `{sha[:12]}`.{run}",
    ]
    return "\n".join(lines)


def write_readme(readme: Path, block: str) -> None:
    text = readme.read_text(encoding="utf-8")
    pattern = re.compile(re.escape(START) + ".*?" + re.escape(END), re.DOTALL)
    if not pattern.search(text):
        raise SystemExit(f"{readme} has no {START} ... {END} block")
    bench.atomic_write(readme, pattern.sub(lambda _: f"{START}\n{block}\n{END}", text))


def report(out: Path, readme: Path | None) -> str:
    with bench.locked(out):
        return _report_locked(out, readme)


def _report_locked(out: Path, readme: Path | None) -> str:
    meta = bench.read_meta(out / "meta.json")
    records = bench.read_records(out / "answers.jsonl", meta)
    meta["usd"] = sum(r.usd for r in records)
    meta["held"] = sum(r.held for r in records)
    summary = stats.summarize(records, expected=meta["questions"])
    summary.update(run_id=meta["run_id"], usd=round(meta["usd"], 9), held=round(meta["held"], 9))
    bench.atomic_write(out / "summary.json", json.dumps(summary, indent=2) + "\n")
    block = render(summary, meta)
    if readme:
        if summary["n"] != summary["expected"]:
            raise SystemExit("partial run, leaving README unchanged")
        if meta["held"]:
            raise SystemExit("unresolved reservations, leaving README unchanged")
        write_readme(readme, block)
    return block


def run(args: argparse.Namespace) -> None:
    from anthropic import AsyncAnthropic

    if args.limit is not None and args.limit <= 0:
        raise SystemExit("--limit must be positive")
    if args.data:
        path = Path(args.data)
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
    else:
        path, sha = bench.fetch(Path(args.cache))
    questions = bench.load(path)
    if not args.data and len(questions) != bench.DATA_ROWS:
        raise SystemExit(f"expected {bench.DATA_ROWS} questions, got {len(questions)}")
    if args.limit and args.limit > len(questions):
        raise SystemExit("--limit exceeds available questions")
    questions = questions[: args.limit]
    out = Path(args.out)
    runner = bench.Runner(
        AsyncAnthropic(max_retries=0),
        out / "answers.jsonl",
        model=args.model,
        effort=args.effort,
        grader=args.grader,
        max_usd=args.max_usd,
        concurrency=args.concurrency,
        data_sha=sha,
    )
    try:
        n = asyncio.run(runner.run(questions))
    except bench.OverBudget as exc:
        raise SystemExit(str(exc)) from exc
    finally:
        print(f"Cumulative usage ${runner.spent:.6f}, reserved ${runner.held:.6f}", file=sys.stderr)
    print(f"{n} newly completed answers", file=sys.stderr)
    with bench.locked(out):
        records = bench.read_records(runner.out)
        if len(records) != len(questions) * len(bench.ARMS) or any(not r.complete for r in records):
            raise SystemExit("incomplete grades, inspect answers.jsonl and resume")
        print(_report_locked(out, Path(args.readme) if args.readme else None))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="expel")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="answer and grade SimpleQA Verified under every arm")
    r.add_argument("--limit", type=int, help="first N questions only")
    r.add_argument("--model", default=contract.MODEL)
    r.add_argument(
        "--effort", choices=("low", "medium", "high", "xhigh", "max"), default=contract.EFFORT
    )
    r.add_argument("--grader", default=bench.GRADER)
    r.add_argument(
        "--max-usd", type=float, required=True, help="cumulative USD cap for this directory"
    )
    r.add_argument("--concurrency", type=int, default=1)
    r.add_argument("--out", default="results")
    r.add_argument("--cache", default=".cache")
    r.add_argument("--data", help="a local CSV in the SimpleQA Verified format")
    r.add_argument("--readme", help="rewrite this file's results block")

    s = sub.add_parser("report", help="re-score results/ and print the table")
    s.add_argument("--out", default="results")
    s.add_argument("--readme", help="rewrite this file's results block")

    args = p.parse_args(argv)
    if args.cmd == "run":
        run(args)
    else:
        print(report(Path(args.out), Path(args.readme) if args.readme else None))
