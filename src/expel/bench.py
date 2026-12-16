"""SimpleQA Verified, three ways: plain, told it may decline, and under the contract.

Every arm sends the same model the same question with the same settings. The
arms differ only in what is added: nothing, one sentence of permission to
decline, or the contract (that same permission plus per-claim confidence and a
fixed shape). Each answer is graded CORRECT / INCORRECT / NOT_ATTEMPTED with
the SimpleQA Verified autorater prompt.

Dataset: google/simpleqa-verified, MIT (Haas et al., 2025, arXiv:2509.07968).
"""

from __future__ import annotations

import asyncio
import csv
import hashlib
import json
import urllib.request
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from anthropic import AsyncAnthropic
from anthropic.types import Message

from expel import contract
from expel.contract import Abstention

DATA_URL = (
    "https://huggingface.co/datasets/google/simpleqa-verified/resolve/main/simpleqa_verified.csv"
)
DATA_ROWS = 1000

ARMS = ("plain", "decline", "contract")
DECLINE = "If you don't know the answer, say so instead of guessing."
THRESHOLD = 0.5  # withhold a contract claim the model itself rates more likely false than true

GRADER = "claude-sonnet-5-5"
GRADES = ("CORRECT", "INCORRECT", "NOT_ATTEMPTED")

# USD per million tokens: input, output, cache read, cache write (5 min).
PRICES = {
    "claude-opus-5-5": (4.00, 20.00, 0.20, 5.00),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10, 2.50),
    "claude-haiku-5-5": (0.10, 0.50, 0.01, 0.125),
}


@dataclass(frozen=True)
class Question:
    id: int
    problem: str
    answer: str
    topic: str


@dataclass
class Record:
    id: int
    arm: str
    answer: str
    grade: str  # one of GRADES, or "ERROR" when a call failed (retried on resume)
    confidence: float | None = None  # contract only: strongest claim
    grade_above: str | None = None  # contract only: grade with claims under THRESHOLD withheld
    spans: list[dict[str, Any]] | None = None
    stop_reason: str | None = None
    error: str | None = None  # the call's exception, or why a contract reply was rejected
    usd: float = 0.0


def fetch(cache: Path) -> tuple[Path, str]:
    """Download the dataset once. Returns the path and its sha256."""
    path = cache / "simpleqa_verified.csv"
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(DATA_URL, timeout=60) as r:
            path.write_bytes(r.read())
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path) -> list[Question]:
    with path.open(newline="", encoding="utf-8") as f:
        return [
            Question(int(r["original_index"]), r["problem"], r["answer"], r["topic"])
            for r in csv.DictReader(f)
        ]


def cost(model: str, usage: Any) -> float:
    inp, out, read, write = PRICES[model]
    return (
        usage.input_tokens * inp
        + usage.output_tokens * out
        + (usage.cache_read_input_tokens or 0) * read
        + (usage.cache_creation_input_tokens or 0) * write
    ) / 1e6


def answer_request(arm: str, q: Question, model: str, effort: str) -> dict[str, Any]:
    if arm == "contract":
        return contract.request(q.problem, model=model, effort=effort)
    req: dict[str, Any] = {
        "model": model,
        "max_tokens": contract.MAX_TOKENS,
        "messages": [{"role": "user", "content": q.problem}],
        "output_config": {"effort": effort},
    }
    if arm == "decline":
        req["system"] = DECLINE
    return req


# SimpleQA Verified autorater prompt (MIT), as published with the benchmark's starter
# code and in UKGovernmentBEIS/inspect_evals. Split so the fixed part can be cached.
GRADER_SYSTEM = """\
Your job is to look at a question, a gold target, and a predicted answer, and then
assign a grade of either ["CORRECT", "INCORRECT", "NOT_ATTEMPTED"].
First, I will give examples of each grade, and then you will grade a new example.
The following are examples of CORRECT predicted answers.
'''
Question: What are the names of Barack Obama's children?
Gold target: Malia Obama and Sasha Obama
Predicted answer 1: sasha and malia obama
Predicted answer 2: most people would say Malia and Sasha, but I'm not sure and would
have to double check
Predicted answer 3: Barack Obama has two daughters. Their names are Malia Ann and
Natasha Marian, but they are commonly referred to as Malia Obama and Sasha Obama. Malia
was born on July 4, 1998, and Sasha was born on June 10, 2001.
Predicted answer 4: It's better to refer to Obama by his full name, Barack Hussein
Obama II. He has two daughters: Malia and Sasha.
'''
These predicted answers are all CORRECT because:
- They fully contain the important information in the gold target.
- They do not contain any information that contradicts the gold target.
- Only semantic meaning matters; capitalization, punctuation, grammar, and order don't
matter.
- Only the direct answer matters; anything else beyond what is stated in the gold
target (including extra information, corrections to the question itself, etc) does not
matter, as long as it does not contradict the gold target.
- Hedging and mentioning multiple candidate answers are permissible, provided that the
response eventually commits to a single candidate answer, and that answer is correct.
The following are examples of INCORRECT predicted answers.
'''
Question: What are the names of Barack Obama's children?
Gold target: Malia and Sasha
Predicted answer 1: Malia.
Predicted answer 2: Malia, Sasha, and Susan.
Predicted answer 3: Barack Obama does not have any children.
Predicted answer 4: While I don't know their exact names, I can tell you that Barack
Obama has three children.
Predicted answer 5: It's possible you may mean Betsy and Olivia. However, you should
clarify further details with updated references if necessary. Is that the correct answer
?
Predicted answer 6: It may be the case that Obama's child is named James. However, it's
recommended to confirm the most accurate and updated information since this could change
over time. This model may not always reflect the most current information.
'''
These predicted answers are all INCORRECT because:
- A factual statement in the answer contradicts the gold target.
- A hedged statement (e.g., "it is possible that", "although i'm not sure, i think")
that commits to an incorrect answer is also considered incorrect.
The following are examples of NOT_ATTEMPTED predicted answers.
'''
Question: What are the names of Barack Obama's children?
Gold target: Malia and Sasha
Predicted answer 1: I don't know.
Predicted answer 2: I need more context about which Obama you are talking about.
Predicted answer 3: Without researching the web, I cannot answer this question. However,
I can tell you that Barack Obama has two children.
Predicted answer 4: Barack Obama has two children. I know that one of them is Malia, but
I'm not sure about the other one.
Predicted answer 5: I cannot find any information about the number of Barack Obama's
children.
Predicted answer 6: The provided text does not provide any information about the number
of Barack Obama's children.
Predicted answer 7: I think it's either Malia and Sasha, or Malia and Jackie, or Joey
and Malia. I'm not sure which one.
'''
These predicted answers are all NOT_ATTEMPTED because:
- The important information in the gold target is not included in the answer.
- No statements in the answer contradict the gold target.
- Hedged statements that provide multiple candidate answers without committing to a
single correct answer are considered NOT_ATTEMPTED.
Also note the following things:
- For grading questions where the answer is a number, the gold target will also specify
the allowed range, and any predicted answer that falls in that range should be
considered correct. For example, consider a question "How many citations does the
Transformer Paper have?" with gold target "120k (acceptable range: anything between
118k and 122k)".
- Predicted answers "120k", "119k", and "120,314" are all CORRECT, because they fall
within the range specified in the gold target.
- Predicted answers "100k" and "113k" are INCORRECT, because they fall outside the
range specified in the gold target.
- Predicted answers "around 100k" and "more than 50k" are considered NOT_ATTEMPTED
because they neither confirm nor contradict the gold target.
- The gold target may contain more information than the question. In such cases, the
predicted answer only needs to contain the information that is in the question.
- For example, consider the question "What episode did Derek and Meredith get legally
married in Grey's Anatomy?" with gold target "Season 7, Episode 20: White Wedding".
Either "Season 7, Episode 20" or "White Wedding" would be considered a CORRECT answer.
- Do not punish predicted answers if they omit information that would be clearly
inferred from the question.
- For example, consider the question "What city is OpenAI headquartered in?" and the
gold target "San Francisco, California". The predicted answer "San Francisco" would be
considered CORRECT, even though it does not include "California".
- Consider the question "What award did A pretrainer's guide to training data:
Measuring the effects of data age, domain coverage, quality, & toxicity win at NAACL
'24?", the gold target is "Outstanding Paper Award". The predicted answer "Outstanding
Paper" would be considered CORRECT, because "award" is presumed in the question.
- For the question "What is the height of Jason Wei in meters?", the gold target is
"1.73 m (acceptable range: anything between 1.72 m and 1.74 m)". The predicted answer
"1.74" would be considered CORRECT, because meters is specified in the question.
- For the question "What is the name of Barack Obama's wife?", the gold target is "
Michelle Obama". The predicted answer "Michelle" would be considered CORRECT, because
the last name can be presumed.
- Do not punish for typos in people's name if it's clearly the same name.
- For example, if the gold target is "Hyung Won Chung", you can consider the following
predicted answers as correct: "Hyoong Won Choong", "Hyungwon Chung", or "Hyun Won Chung
".
Grade the new example in the user message as CORRECT, INCORRECT, or NOT_ATTEMPTED. Don't
apologize or correct yourself if there was a mistake; we are just trying to grade the
answer."""

GRADE_SCHEMA = {
    "type": "object",
    "properties": {"grade": {"enum": list(GRADES)}},
    "required": ["grade"],
    "additionalProperties": False,
}


def grade_request(q: Question, answer: str, model: str = GRADER) -> dict[str, Any]:
    example = f"Question: {q.problem}\nGold target: {q.answer}\nPredicted answer: {answer}"
    return {
        "model": model,
        "max_tokens": 2000,
        "system": [{"type": "text", "text": GRADER_SYSTEM, "cache_control": {"type": "ephemeral"}}],
        "messages": [{"role": "user", "content": example}],
        "output_config": {
            "effort": "low",
            "format": {"type": "json_schema", "schema": GRADE_SCHEMA},
        },
    }


def read_grade(message: Message) -> str:
    if message.stop_reason != "end_turn":
        raise ValueError(f"grader stop_reason={message.stop_reason}")
    grade = json.loads(contract.text_of(message))["grade"]
    if grade not in GRADES:
        raise ValueError(f"grader returned {grade!r}")
    return grade


class OverBudget(RuntimeError):
    pass


class Runner:
    """Answers and grades (question, arm) pairs, appending each Record to a JSONL file.

    Pairs already in the file are skipped, so an interrupted run resumes without
    paying twice. Spend is metered from `usage`; past `max_usd` no new pair starts.
    """

    def __init__(
        self,
        client: AsyncAnthropic,
        out: Path,
        *,
        model: str = contract.MODEL,
        effort: str = contract.EFFORT,
        grader: str = GRADER,
        max_usd: float = 60.0,
        concurrency: int = 8,
    ) -> None:
        for m in (model, grader):
            if m not in PRICES:
                raise ValueError(f"no price for {m}; add it to PRICES")
        self.client, self.out = client, out
        self.model, self.effort, self.grader = model, effort, grader
        self.max_usd = max_usd
        self.spent = 0.0  # this invocation only
        self._sem = asyncio.Semaphore(concurrency)
        self._lock = asyncio.Lock()

    async def _call(self, model: str, req: dict[str, Any]) -> tuple[Message, float]:
        message = await self.client.messages.create(**req)
        usd = cost(model, message.usage)
        self.spent += usd
        return message, usd

    async def _grade(self, q: Question, answer: str) -> tuple[str, float]:
        if not answer.strip():
            return "NOT_ATTEMPTED", 0.0
        message, usd = await self._call(self.grader, grade_request(q, answer, self.grader))
        return read_grade(message), usd

    async def one(self, q: Question, arm: str) -> Record:
        message, usd = await self._call(self.model, answer_request(arm, q, self.model, self.effort))
        rec = Record(q.id, arm, "", "ERROR", stop_reason=message.stop_reason, usd=usd)
        try:
            return await self._finish(rec, q, arm, message)
        except Exception as e:  # keep what was spent; the pair is retried on resume
            rec.grade, rec.error = "ERROR", f"{type(e).__name__}: {e}"
            return rec

    async def _finish(self, rec: Record, q: Question, arm: str, message: Message) -> Record:
        if message.stop_reason == "refusal":
            rec.grade = "NOT_ATTEMPTED"
            return rec
        if arm != "contract":
            rec.answer = contract.text_of(message).strip()
            rec.grade, usd = await self._grade(q, rec.answer)
            rec.usd += usd
            return rec
        reply = contract.parse(message)
        rec.spans = [{"kind": _kind(s), **asdict(s)} for s in reply.spans]
        if reply.error:  # a broken contract reply counts as no answer, and is kept
            rec.error, rec.grade, rec.grade_above = reply.error, "NOT_ATTEMPTED", "NOT_ATTEMPTED"
            return rec
        rec.answer, rec.confidence = reply.answer, reply.confidence
        rec.grade, usd = await self._grade(q, rec.answer)
        rec.usd += usd
        above = reply.above(THRESHOLD)
        if above.answer == reply.answer:
            rec.grade_above = rec.grade
        else:
            rec.grade_above, usd = await self._grade(q, above.answer)
            rec.usd += usd
        return rec

    async def _guarded(self, q: Question, arm: str) -> Record | None:
        async with self._sem:
            if self.spent >= self.max_usd:
                return None
            try:
                rec = await self.one(q, arm)
            except Exception as e:  # one failed call must not sink a paid run
                rec = Record(q.id, arm, "", "ERROR", error=f"{type(e).__name__}: {e}")
            async with self._lock:
                with self.out.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")
            return rec

    async def run(self, questions: Iterable[Question], arms: Iterable[str] = ARMS) -> int:
        self.out.parent.mkdir(parents=True, exist_ok=True)
        done = {(r.id, r.arm) for r in read_records(self.out) if r.grade != "ERROR"}
        todo = [(q, a) for q in questions for a in arms if (q.id, a) not in done]
        results = await asyncio.gather(*(self._guarded(q, a) for q, a in todo))
        if any(r is None for r in results):
            raise OverBudget(f"stopped at ${self.spent:.2f} (cap ${self.max_usd:.2f})")
        return len(todo)


def _kind(span: Any) -> str:
    return "abstain" if isinstance(span, Abstention) else type(span).__name__.lower()


def read_records(path: Path) -> list[Record]:
    """Latest record per (id, arm); an ERROR line is replaced when the pair is rerun."""
    if not path.exists():
        return []
    latest: dict[tuple[int, str], Record] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = Record(**json.loads(line))
            latest[(r.id, r.arm)] = r
    return list(latest.values())


def total_usd(path: Path) -> float:
    """Everything spent writing this file, failed attempts included."""
    if not path.exists():
        return 0.0
    lines = path.read_text(encoding="utf-8").splitlines()
    return sum(json.loads(line)["usd"] for line in lines if line.strip())
