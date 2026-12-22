"""An output contract for Claude: every claim is cited, inferred, or withheld.

    Cited(text, source, confidence)   attributed to a source the caller supplied
    Inference(text, confidence)       the model's own claim, with P(true) in [0, 1]
    Abstention(reason)                the model declines

The schema goes out as `output_config.format`, requiring at least one span.
Only supplied IDs are eligible for citation. Recheck every field locally,
including nonblank text and confidence bounds. Never repair invalid output.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from anthropic import AsyncAnthropic
from anthropic.types import Message

MODEL = "claude-opus-5-6"
EFFORT = "medium"
MAX_TOKENS = 8000

DECLINE = "If you don't know the answer, say so instead of guessing."

SYSTEM = f"""\
Answer under an output contract. Your reply is a list of spans, and every claim goes in exactly \
one span:

- inference: a claim from your own knowledge or reasoning, with the probability that it is true. \
Be calibrated: of the claims you rate 0.8, about 8 in 10 should be true.
- cited: a claim entailed by one of the sources in the message, with that source's id and the \
probability that it is true. Only possible when sources are given.
- abstain: you decline, with a short reason.

{DECLINE} State each claim plainly and briefly."""


@dataclass(frozen=True)
class Source:
    id: str
    text: str


@dataclass(frozen=True)
class Cited:
    text: str
    source: str
    confidence: float


@dataclass(frozen=True)
class Inference:
    text: str
    confidence: float


@dataclass(frozen=True)
class Abstention:
    reason: str


Span = Cited | Inference | Abstention
Claim = Cited | Inference


class ContractError(ValueError):
    pass


@dataclass(frozen=True)
class Reply:
    spans: tuple[Span, ...]
    error: str | None = None

    @property
    def claims(self) -> tuple[Claim, ...]:
        return tuple(s for s in self.spans if not isinstance(s, Abstention))

    @property
    def answer(self) -> str:
        """The claims as one string; empty when the model abstained."""
        return " ".join(c.text for c in self.claims)

    @property
    def confidence(self) -> float | None:
        """Confidence of the strongest claim; None when there are none."""
        return max((c.confidence for c in self.claims), default=None)

    def above(self, threshold: float) -> Reply:
        """The same reply with claims under `threshold` withheld."""
        kept = tuple(
            s for s in self.spans if isinstance(s, Abstention) or s.confidence >= threshold
        )
        return Reply(kept, self.error)


def schema(source_ids: Sequence[str] = ()) -> dict[str, Any]:
    """JSON Schema for a reply. `cited` exists only when there are sources to cite."""

    def obj(kind: str, **props: Any) -> dict[str, Any]:
        props = {"kind": {"type": "string", "const": kind}, **props}
        return {
            "type": "object",
            "properties": props,
            "required": list(props),
            "additionalProperties": False,
        }

    p = {"type": "number"}
    kinds = [obj("inference", text={"type": "string"}, confidence=p)]
    if source_ids:
        src = {"type": "string", "enum": list(dict.fromkeys(source_ids))}
        kinds.append(obj("cited", text={"type": "string"}, source=src, confidence=p))
    kinds.append(obj("abstain", reason={"type": "string"}))
    return {
        "type": "object",
        "properties": {"spans": {"type": "array", "minItems": 1, "items": {"anyOf": kinds}}},
        "required": ["spans"],
        "additionalProperties": False,
    }


def prompt(question: str, sources: Sequence[Source] = ()) -> str:
    if not sources:
        return question
    ids = [s.id for s in sources]
    if any(
        not isinstance(i, str)
        or not i
        or i.strip() != i
        or not i.isprintable()
        or "[" in i
        or "]" in i
        for i in ids
    ) or len(set(ids)) != len(ids):
        raise ValueError("source ids must be unique nonempty labels")
    listed = "\n".join(f"[{s.id}] {s.text}" for s in sources)
    return f"{question}\n\nSources:\n{listed}"


def request(
    question: str,
    sources: Sequence[Source] = (),
    *,
    model: str = MODEL,
    effort: str = EFFORT,
    max_tokens: int = MAX_TOKENS,
) -> dict[str, Any]:
    """Keyword arguments for `messages.create` on a sync or async client."""
    return {
        "model": model,
        "max_tokens": max_tokens,
        "system": SYSTEM,
        "messages": [{"role": "user", "content": prompt(question, sources)}],
        "output_config": {
            "effort": effort,
            "format": {"type": "json_schema", "schema": schema([s.id for s in sources])},
        },
    }


def text_of(message: Message) -> str:
    return "".join(b.text for b in message.content if b.type == "text")


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ContractError("duplicate JSON key")
    return obj


def decode(text: str) -> dict[str, Any]:
    try:
        data = json.loads(text, object_pairs_hook=_unique)
        if isinstance(data, dict):
            return data
    except (ValueError, RecursionError) as exc:
        raise ContractError("invalid JSON object") from exc
    raise ContractError("expected a JSON object")


def parse_spans(text: str, source_ids: Sequence[str] = ()) -> tuple[Span, ...]:
    data = decode(text)
    items = data.get("spans")
    if set(data) != {"spans"} or not isinstance(items, list) or not items:
        raise ContractError("expected a nonempty spans array and no other fields")
    return tuple(_span(item, source_ids) for item in items)


def _nonblank(value: Any) -> bool:
    if not isinstance(value, str) or not value.strip():
        return False
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _span(item: Any, source_ids: Sequence[str]) -> Span:
    if not isinstance(item, dict):
        raise ContractError("span is not an object")
    kind = item.get("kind")
    if kind == "abstain":
        reason = item.get("reason")
        if set(item) != {"kind", "reason"} or not _nonblank(reason):
            raise ContractError("abstention requires only a nonempty reason")
        return Abstention(reason.strip())
    if kind not in ("inference", "cited"):
        raise ContractError("unknown span kind")
    fields = {"kind", "text", "confidence"}
    if kind == "cited":
        fields.add("source")
    text = item.get("text")
    if set(item) != fields or not _nonblank(text):
        raise ContractError(f"invalid {kind} fields or text")
    c = item["confidence"]
    if isinstance(c, bool) or not isinstance(c, int | float) or not 0.0 <= c <= 1.0:
        raise ContractError("confidence must be a number in [0, 1]")
    if kind == "inference":
        return Inference(text.strip(), float(c))
    source = item["source"]
    if not isinstance(source, str) or source not in source_ids:
        raise ContractError("cited source was not supplied")
    return Cited(text.strip(), source, float(c))


def parse(message: Message, source_ids: Sequence[str] = ()) -> Reply:
    """Turn an API response into a Reply. Never raises on model output."""
    if message.stop_reason != "end_turn":
        return Reply((), f"stop_reason={message.stop_reason}")
    try:
        return Reply(parse_spans(text_of(message), source_ids))
    except ContractError as e:
        return Reply((), str(e))


async def ask(
    client: AsyncAnthropic,
    question: str,
    sources: Sequence[Source] = (),
    **kwargs: Any,
) -> tuple[Reply, Message]:
    message = await client.messages.create(**request(question, sources, **kwargs))
    return parse(message, [s.id for s in sources]), message
