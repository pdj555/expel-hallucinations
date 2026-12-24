"""expel run | expel report"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
from datetime import UTC, datetime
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
    return f"{m:+.1f} [{lo:+.1f}, {hi:+.1f}]"


def render(s: dict[str, Any], meta: dict[str, Any]) -> str:
    head = f"{meta['model']}, effort {meta['effort']}, {s['n']:,} questions"
    lines = [f"| {head} | correct | wrong | declined | F1 |", "|---|--:|--:|--:|--:|"]
    for k, label in LABELS.items():
        r = s["rows"][k]
        lines.append(
            f"| {label} | {pct(r['correct'])} | {pct(r['wrong'])} | {pct(r['declined'])} "
            f"| {r['f1']:.3f} |"
        )
    lines += ["", "| change vs plain, points (95% CI) | wrong | correct |", "|---|--:|--:|"]
    for k, d in s["vs_plain"].items():
        lines.append(f"| {LABELS[k]} | {pts(d['wrong'])} | {pts(d['correct'])} |")
    c = s["calibration"]
    if c["n"]:
        lines += [
            "",
            f"Contract confidence on its {c['n']} graded answers: mean {c['mean_confidence']:.2f}, "
            f"accuracy {c['accuracy']:.2f}, ECE {c['ece']:.3f}, Brier {c['brier']:.3f}.",
        ]
    refusals = " / ".join(str(s["refusals"][a]) for a in bench.ARMS)
    run = f" [Run]({meta['run_url']})." if meta.get("run_url") else ""
    lines += [
        "",
        f"Grader {meta['grader']} with the SimpleQA Verified autorater prompt. "
        f"Refusals {refusals}, contract failures {s['contract_failures']}. "
        f"Cost ${meta['usd']:.2f}. Dataset sha256 `{meta['sha256'][:12]}`.{run}",
    ]
    return "\n".join(lines)


def write_readme(readme: Path, block: str) -> None:
    text = readme.read_text(encoding="utf-8")
    pattern = re.compile(re.escape(START) + ".*?" + re.escape(END), re.DOTALL)
    if not pattern.search(text):
        raise SystemExit(f"{readme} has no {START} ... {END} block")
    readme.write_text(pattern.sub(f"{START}\n{block}\n{END}", text), encoding="utf-8")


def report(out: Path, readme: Path | None) -> str:
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    meta["usd"] = bench.total_usd(out / "answers.jsonl")
    summary = stats.summarize(bench.read_records(out / "answers.jsonl"))
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    block = render(summary, meta)
    if readme:
        write_readme(readme, block)
    return block


def run(args: argparse.Namespace) -> None:
    from anthropic import AsyncAnthropic

    path, sha = (Path(args.data), "local") if args.data else bench.fetch(Path(args.cache))
    questions = bench.load(path)
    if not args.data and len(questions) != bench.DATA_ROWS:
        raise SystemExit(f"expected {bench.DATA_ROWS} questions, got {len(questions)}")
    questions = questions[: args.limit] if args.limit else questions
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = {
        "model": args.model,
        "effort": args.effort,
        "grader": args.grader,
        "sha256": sha,
        "questions": len(questions),
        "date": datetime.now(UTC).date().isoformat(),
    }
    if os.environ.get("GITHUB_RUN_ID"):
        meta["run_url"] = (
            f"{os.environ['GITHUB_SERVER_URL']}/{os.environ['GITHUB_REPOSITORY']}"
            f"/actions/runs/{os.environ['GITHUB_RUN_ID']}"
        )
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    runner = bench.Runner(
        AsyncAnthropic(max_retries=8),
        out / "answers.jsonl",
        model=args.model,
        effort=args.effort,
        grader=args.grader,
        max_usd=args.max_usd,
        concurrency=args.concurrency,
    )
    try:
        n = asyncio.run(runner.run(questions))
    finally:
        print(f"spent ${runner.spent:.2f} this run", file=sys.stderr)
    print(f"{n} answers graded", file=sys.stderr)
    print(report(out, Path(args.readme) if args.readme else None))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="expel")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="answer and grade SimpleQA Verified under every arm")
    r.add_argument("--limit", type=int, help="first N questions only")
    r.add_argument("--model", default=contract.MODEL)
    r.add_argument("--effort", default=contract.EFFORT)
    r.add_argument("--grader", default=bench.GRADER)
    r.add_argument("--max-usd", type=float, default=60.0, help="stop starting calls past this")
    r.add_argument("--concurrency", type=int, default=8)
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
