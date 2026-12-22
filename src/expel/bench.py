"""SimpleQA Verified, three ways: plain, told it may decline, and under the contract.

Every arm sends the same model the same question with the same settings. The
arms differ only in what is added: nothing, one sentence of permission to
decline, or the contract (that same permission plus per-claim confidence and a
fixed shape). Each answer is graded CORRECT / INCORRECT / NOT_ATTEMPTED with
an adaptation of the SimpleQA Verified autorater prompt.

Dataset: google/simpleqa-verified, MIT (Haas et al., 2025, arXiv:2509.07968).
"""

from __future__ import annotations

import asyncio
import csv
import hashlib
import json
import math
import os
import tempfile
import urllib.request
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

from anthropic import AsyncAnthropic
from anthropic.types import Message, Usage

from expel import contract
from expel.contract import Abstention

DATA_REV = "0dc97e0d28d8233463e005cdc4475cc2a13ba2dc"
DATA_SHA = "b5db21155444763543fe31b67e7cf28ce2bb225742a5b889421c5f182e2f92f5"
DATA_URL = f"https://huggingface.co/datasets/google/simpleqa-verified/resolve/{DATA_REV}/simpleqa_verified.csv"
DATA_ROWS = 1000

ARMS = ("plain", "decline", "contract")
DECLINE = contract.DECLINE
THRESHOLD = 0.5  # withhold a contract claim the model itself rates more likely false than true

GRADER = "claude-sonnet-5-6"
GRADE_TOKENS = 2000
GRADE_EFFORT = "low"
GRADES = ("CORRECT", "INCORRECT", "NOT_ATTEMPTED")

# USD per million tokens: input, output, cache read, cache write (5 min).
PRICES = {
    "claude-opus-5-6": (4.00, 20.00, 0.20, 5.00),
    "claude-sonnet-5-6": (2.00, 10.00, 0.10, 2.50),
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
    usd: float = 0.0  # cumulative over all attempts for this pair
    held: float = 0.0  # in flight or unknown usage
    calls: list[dict[str, Any]] = field(default_factory=list)
    raw: str | None = None
    run_id: str = ""

    @property
    def complete(self) -> bool:
        return self.grade in GRADES and (self.arm != "contract" or self.grade_above in GRADES)


def fetch(cache: Path) -> tuple[Path, str]:
    """Download the dataset once. Returns the path and its sha256."""
    path = cache / "simpleqa_verified.csv"
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(DATA_URL, timeout=60) as r:
            data = r.read()
        if hashlib.sha256(data).hexdigest() != DATA_SHA:
            raise ValueError("unexpected SimpleQA Verified download")
        path.write_bytes(data)
    if hashlib.sha256(path.read_bytes()).hexdigest() != DATA_SHA:
        raise ValueError("cached CSV does not match the pinned SimpleQA Verified revision")
    return path, DATA_SHA


def load(path: Path) -> list[Question]:
    with path.open(newline="", encoding="utf-8") as f:
        questions = [
            Question(int(r["original_index"]), r["problem"], r["answer"], r["topic"])
            for r in csv.DictReader(f)
        ]

    if not questions or len({q.id for q in questions}) != len(questions):
        raise ValueError("expected a nonempty CSV with unique question ids")
    if any(not q.problem.strip() or not q.answer.strip() for q in questions):
        raise ValueError("empty question or gold answer")
    return questions


def cost(model: str, usage: Any) -> float:
    inp, out, read, write = PRICES[model]
    if usage.service_tier not in (None, "standard") or usage.speed not in (None, "standard"):
        raise ValueError("unexpected billing tier")
    hour = getattr(getattr(usage, "cache_creation", None), "ephemeral_1h_input_tokens", 0)
    counts = (
        usage.input_tokens,
        usage.output_tokens,
        usage.cache_read_input_tokens or 0,
        usage.cache_creation_input_tokens or 0,
        hour,
    )
    if any(type(n) is not int or n < 0 for n in counts) or hour > counts[3]:
        raise ValueError("invalid usage")
    if usage.cache_creation and hour + usage.cache_creation.ephemeral_5m_input_tokens != counts[3]:
        raise ValueError("cache counts disagree")
    if model == "claude-haiku-5-5" and counts[0] + counts[2] + counts[3] > 100_000:
        raise ValueError("unexpected long-context billing")
    return (
        usage.input_tokens * inp
        + usage.output_tokens * out
        + (usage.cache_read_input_tokens or 0) * read
        + (usage.cache_creation_input_tokens or 0) * write
        + hour * (2 * inp - write)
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


# Adapted from the SimpleQA Verified autorater (MIT). Separate system prefix
# for caching, user example, and constrained grade rather than free text.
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
    "properties": {"grade": {"type": "string", "enum": list(GRADES)}},
    "required": ["grade"],
    "additionalProperties": False,
}


def grade_request(q: Question, answer: str, model: str = GRADER) -> dict[str, Any]:
    example = f"Question: {q.problem}\nGold target: {q.answer}\nPredicted answer: {answer}"
    return {
        "model": model,
        "max_tokens": GRADE_TOKENS,
        "system": [{"type": "text", "text": GRADER_SYSTEM, "cache_control": {"type": "ephemeral"}}],
        "messages": [{"role": "user", "content": example}],
        "output_config": {
            "effort": GRADE_EFFORT,
            "format": {"type": "json_schema", "schema": GRADE_SCHEMA},
        },
    }


def read_grade(message: Message) -> str:
    if message.stop_reason != "end_turn":
        raise ValueError(f"grader stop_reason={message.stop_reason}")
    obj = contract.decode(contract.text_of(message))
    if set(obj) != {"grade"} or obj["grade"] not in GRADES:
        raise ValueError("invalid grader output")
    return obj["grade"]


class OverBudget(RuntimeError):
    pass


def reserve(req: dict[str, Any]) -> float:
    """Conservative local estimate for these text-only requests, not a provider quota."""
    # Allow one input token per serialized byte plus framing and schema overhead.
    tokens = len(json.dumps(req).encode()) + 1024
    if tokens > 100_000:
        raise ValueError("request outside the supported short-input price bracket")
    _, output, _, write = PRICES[req["model"]]
    return (tokens * write + req["max_tokens"] * output) / 1e6


def fingerprint(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


class CheckpointError(RuntimeError):
    """Persistence failed. Stop before any further requests."""


@contextmanager
def locked(directory: Path) -> Iterator[None]:
    import fcntl

    fd = os.open(directory, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


def atomic_write(path: Path, text: str) -> None:
    """Publish a complete file only after the new contents are durable."""
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            if path.exists():
                os.fchmod(f.fileno(), path.stat().st_mode & 0o777)
            f.write(text.encode("utf-8"))
            f.flush()
            os.fsync(f.fileno())
            f.close()
            os.replace(tmp, path)
            fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        finally:
            tmp.unlink(missing_ok=True)


def manifest(out: Path, spec: dict[str, Any]) -> dict[str, Any]:
    """Fail closed before appending to an unknown or incompatible run."""
    path = out.with_name("meta.json")
    run_id = fingerprint(spec)
    if path.exists():
        saved = read_meta(path)
        if saved["run_id"] != run_id:
            raise ValueError("run settings or inputs changed, use a new --out directory")
        return saved
    seal = out.with_name("ledger.sha256")
    if seal.exists() or (out.exists() and out.stat().st_size):
        raise ValueError("cannot resume answers without meta.json")
    meta = {**spec, "run_id": run_id, "date": datetime.now(UTC).date().isoformat()}
    if os.environ.get("GITHUB_RUN_ID"):
        meta["run_url"] = (
            f"{os.environ['GITHUB_SERVER_URL']}/{os.environ['GITHUB_REPOSITORY']}"
            f"/actions/runs/{os.environ['GITHUB_RUN_ID']}"
        )
    out.touch()
    atomic_write(seal, hashlib.sha256().hexdigest() + "\n")
    atomic_write(path, json.dumps(meta, indent=2) + "\n")
    return meta


def read_meta(path: Path) -> dict[str, Any]:
    meta = json.loads(path.read_text(encoding="utf-8"))
    spec = {k: v for k, v in meta.items() if k not in ("run_id", "date", "run_url")}
    if meta.get("run_id") != fingerprint(spec):
        raise ValueError("missing or inconsistent run metadata")
    return meta


def prepare_answer(rec: Record) -> str:
    """Extract gradeable text and return the threshold view. Keep unusable outputs."""
    if rec.raw is None:
        raise ValueError("missing answer")
    if rec.stop_reason != "end_turn":
        if rec.stop_reason != "refusal":
            rec.error = f"stop_reason={rec.stop_reason}"
        rec.grade = "NOT_ATTEMPTED"
        if rec.arm == "contract":
            rec.grade_above = rec.grade
        return ""

    if rec.arm == "contract":
        try:
            reply = contract.Reply(contract.parse_spans(rec.raw))
        except contract.ContractError as exc:
            rec.error = str(exc)
            rec.grade = rec.grade_above = "NOT_ATTEMPTED"
            return ""
        rec.spans = [{"kind": _kind(s), **asdict(s)} for s in reply.spans]
        rec.answer, rec.confidence = reply.answer, reply.confidence
        return reply.above(THRESHOLD).answer
    rec.answer = rec.raw.strip()
    if not rec.answer:
        rec.error = "empty answer"
        rec.grade = "NOT_ATTEMPTED"
    return ""


class Runner:
    """Checkpoint before every paid request. A retry reuses every completed stage."""

    def __init__(
        self,
        client: AsyncAnthropic,
        out: Path,
        *,
        model: str = contract.MODEL,
        effort: str = contract.EFFORT,
        grader: str = GRADER,
        max_usd: float = 60.0,
        concurrency: int = 1,
        data_sha: str | None = None,
    ) -> None:
        for m in (model, grader):
            if m not in PRICES:
                raise ValueError(f"no price for {m}")
        if not math.isfinite(max_usd) or max_usd <= 0 or concurrency < 1:
            raise ValueError("budget and concurrency must be positive and finite")
        if getattr(client, "max_retries", 0) != 0:
            raise ValueError("disable automatic retries for metered runs")
        self.client, self.out = client, out
        self.model, self.effort, self.grader = model, effort, grader
        self.max_usd, self.data_sha = max_usd, data_sha
        self.spent = self.held = 0.0
        self._active = 0
        self._blocked = False
        self._sem = asyncio.Semaphore(concurrency)
        self._funds = asyncio.Condition()

    def _checkpoint_state(self) -> tuple[tuple[int, ...], ...]:
        # Catch changes between writes without rehashing the entire growing
        # ledger each time. The directory lock still requires cooperating writers.
        paths = self.out, self.out.with_name("ledger.sha256"), self.out.with_name("meta.json")
        return tuple(
            (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
            for s in (path.stat() for path in paths)
        )

    def _save(self, rec: Record) -> None:
        # Never dispatch until both the line and its digest are durable. A crash
        # between writes leaves a mismatch, which must be inspected before resume.
        try:
            if self._checkpoint_state() != self._checkpoint:
                raise ValueError("checkpoint changed during run")
            line = (json.dumps(asdict(rec), allow_nan=False) + "\n").encode()
            with os.fdopen(os.open(self.out, os.O_WRONLY | os.O_APPEND), "ab") as f:
                f.write(line)
                f.flush()
                os.fsync(f.fileno())
            self._digest.update(line)
            atomic_write(self.out.with_name("ledger.sha256"), self._digest.hexdigest() + "\n")
            self._checkpoint = self._checkpoint_state()
        except Exception as exc:
            self._blocked = True
            raise CheckpointError("checkpoint failed, inspect the ledger") from exc

    async def _call(self, rec: Record, stage: str, req: dict[str, Any]) -> Message:
        req = dict(req, inference_geo="global", service_tier="standard_only")
        amount = reserve(req)
        async with self._funds:
            while round(self.spent + self.held + amount, 9) > self.max_usd:
                if not self._active:
                    self._blocked = True
                    break
                await self._funds.wait()
            if self._blocked:
                raise OverBudget
            self.held = round(self.held + amount, 9)
            rec.held = round(rec.held + amount, 9)
            call = dict(stage=stage, model=req["model"], reserve=amount, cap=self.max_usd)
            rec.calls.append(call)
            self._save(rec)
            self._active += 1
        try:
            msg = await self.client.messages.create(**req)
            try:
                call.update(id=msg.id, returned_model=msg.model, stop=msg.stop_reason)
                if msg.usage is None:
                    raise ValueError("missing usage")
                call["usage"] = msg.usage.model_dump(exclude_none=True)
                if msg.model != req["model"]:
                    raise ValueError("unexpected returned model")
                usd = cost(req["model"], msg.usage)
            except Exception:
                self._blocked = True
                call["blocked"] = "unverified billing"
                raise
            self.held = round(self.held - amount, 9)
            rec.held = round(rec.held - amount, 9)
            self.spent = round(self.spent + usd, 9)
            rec.usd = round(rec.usd + usd, 9)
            call["usd"] = usd
            if usd > amount:
                self._blocked = True
                call["blocked"] = "usage outside reservation"
                raise ValueError(call["blocked"])
            if stage != "answer" and msg.stop_reason != "refusal":
                call["text"] = contract.text_of(msg)
            return msg
        finally:
            async with self._funds:
                self._active -= 1
                self._funds.notify_all()

    async def _grade(self, rec: Record, q: Question, text: str, stage: str) -> str:
        if not text:
            return "NOT_ATTEMPTED"
        # The answer (or first grade) must survive waiting for another reservation.
        self._save(rec)
        msg = await self._call(rec, stage, grade_request(q, text, self.grader))
        return read_grade(msg)

    async def _finish(self, rec: Record, q: Question) -> None:
        if rec.raw is None:
            req = answer_request(rec.arm, q, self.model, self.effort)
            msg = await self._call(rec, "answer", req)
            rec.stop_reason = msg.stop_reason
            # A refusal can follow partial text. Never grade or publish that prefix.
            rec.raw = "" if rec.stop_reason == "refusal" else contract.text_of(msg)
        above = prepare_answer(rec)
        if rec.complete:
            return
        if rec.grade == "ERROR":
            rec.grade = await self._grade(rec, q, rec.answer, "grade")
        if rec.arm == "contract":
            rec.grade_above = (
                rec.grade
                if above == rec.answer
                else await self._grade(rec, q, above, "grade_above")
            )

    async def _guarded(self, rec: Record, q: Question) -> None:
        async with self._sem:
            if self._blocked:
                return
            rec.error = None
            try:
                await self._finish(rec, q)
            except CheckpointError:
                raise
            except OverBudget:
                if not rec.calls:
                    return
            except Exception as exc:
                # Never persist SDK exception bodies, which can contain credentials.
                stage = rec.calls[-1]["stage"] if rec.calls else "request"
                rec.error = (
                    f"{'grader' if stage.startswith('grade') else stage}: {type(exc).__name__}"
                )
            self._save(rec)

    async def run(self, questions: Iterable[Question], arms: Iterable[str] = ARMS) -> int:
        self.out.parent.mkdir(parents=True, exist_ok=True)
        with locked(self.out.parent):
            self._blocked = False
            self._digest = hashlib.sha256()
            return await self._run(list(questions), list(arms))

    async def _run(self, questions: list[Question], arms: list[str]) -> int:
        ids = [q.id for q in questions]
        if not ids or len(set(ids)) != len(ids):
            raise ValueError("expected unique question ids")
        if not arms or set(arms) - set(ARMS) or len(set(arms)) != len(arms):
            raise ValueError("invalid arms")
        if self.out.name in {"ledger.sha256", "meta.json", "summary.json"}:
            raise ValueError("reserved output name")
        spec = dict(
            ledger=self.out.name,
            model=self.model,
            grader=self.grader,
            effort=self.effort,
            threshold=THRESHOLD,
            questions=len(ids),
            ids=ids,
            arms=arms,
            sha256=self.data_sha,
            sample_sha256=fingerprint([asdict(q) for q in questions]),
            sdk=version("anthropic"),
            prices=PRICES,
            protocol=fingerprint([Path(p).read_text() for p in (__file__, contract.__file__)]),
            answer_tokens=contract.MAX_TOKENS,
            grade_tokens=GRADE_TOKENS,
            grade_effort=GRADE_EFFORT,
        )
        meta = manifest(self.out, spec)
        records = {(r.id, r.arm): r for r in read_records(self.out, meta, digest=self._digest)}
        self._checkpoint = self._checkpoint_state()
        self.spent = round(sum(r.usd for r in records.values()), 9)
        self.held = round(sum(r.held for r in records.values()), 9)
        if any(c.get("blocked") for r in records.values() for c in r.calls):
            raise ValueError("billing discrepancy, reconcile before starting a new run")
        if round(self.spent + self.held, 9) > self.max_usd:
            raise OverBudget("prior usage and reservations exceed this cap")
        todo = []
        for q in questions:
            for arm in arms:
                rec = records.get((q.id, arm)) or Record(
                    q.id, arm, "", "ERROR", run_id=meta["run_id"]
                )
                if not rec.complete:
                    todo.append((rec, q))
        tasks = [asyncio.create_task(self._guarded(r, q)) for r, q in todo]
        try:
            await asyncio.gather(*tasks)
        except BaseException:
            # No worker may outlive the directory lock.
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
        if self._blocked:
            raise OverBudget(
                f"stopped before further calls at cap ${self.max_usd:.6f} or unexpected usage/model"
            )
        return sum(r.complete for r, _ in todo)


def _kind(span: Any) -> str:
    return "abstain" if isinstance(span, Abstention) else type(span).__name__.lower()


def read_records(
    path: Path, meta: dict[str, Any] | None = None, *, digest: Any = None
) -> list[Record]:
    """Each snapshot is cumulative. Keep the latest per question and arm."""
    seal = path.with_name("ledger.sha256")
    manifest_path = path.with_name("meta.json")
    if meta is None and (manifest_path.exists() or seal.exists()):
        meta = read_meta(manifest_path)
    if meta and (meta["ledger"] != path.name or not seal.exists() or not path.exists()):
        raise ValueError("missing or mismatched ledger")
    if not path.exists():
        return []
    if digest is None:
        digest = hashlib.sha256()
    latest: dict[tuple[int, str], Record] = {}
    with path.open("rb") as f:
        for line in f:
            digest.update(line)
            if not line.endswith(b"\n"):
                raise ValueError("incomplete checkpoint, inspect the last line before resuming")
            r = Record(**json.loads(line))
            if meta and (
                r.run_id != meta["run_id"] or r.id not in meta["ids"] or r.arm not in meta["arms"]
            ):
                raise ValueError("record does not belong to this run")
            latest[(r.id, r.arm)] = r
    if meta:
        for r in latest.values():
            _check_spend(r)
        if digest.hexdigest() != seal.read_text().strip():
            raise ValueError("ledger digest mismatch, inspect before resuming")
    return list(latest.values())


def _check_spend(rec: Record) -> None:
    """Never restore a budget from a stale total or a missing usage entry."""
    spent = held = 0.0
    for call in rec.calls:
        if "usd" in call:
            amount = cost(call["model"], Usage.model_validate(call["usage"]))
            if call["usd"] != amount:
                raise ValueError("call cost disagrees with token usage")
            spent += amount
        else:
            if not math.isfinite(call["reserve"]) or call["reserve"] <= 0:
                raise ValueError("invalid reservation")
            held += call["reserve"]
    if round(spent, 9) != rec.usd or round(held, 9) != rec.held:
        raise ValueError("checkpoint totals disagree with call history")


def total_usd(path: Path) -> float:
    return round(sum(r.usd for r in read_records(path)), 9)
