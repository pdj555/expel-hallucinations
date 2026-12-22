import asyncio

import pytest
from conftest import message, spans

from expel.contract import (
    Abstention,
    Cited,
    ContractError,
    Inference,
    Reply,
    Source,
    ask,
    parse,
    parse_spans,
    request,
    schema,
)


def kinds(s: dict) -> list[str]:
    return [k["properties"]["kind"]["const"] for k in s["properties"]["spans"]["items"]["anyOf"]]


def objects(node):
    if isinstance(node, dict):
        if node.get("type") == "object":
            yield node
        for v in node.values():
            yield from objects(v)
    elif isinstance(node, list):
        for v in node:
            yield from objects(v)


def test_cited_exists_only_when_there_are_sources():
    assert kinds(schema()) == ["inference", "abstain"]
    s = schema(["a.py", "b.md", "a.py"])
    assert kinds(s) == ["inference", "cited", "abstain"]
    cited = s["properties"]["spans"]["items"]["anyOf"][1]
    assert cited["properties"]["source"] == {"type": "string", "enum": ["a.py", "b.md"]}


def test_every_object_is_closed_and_fully_required():
    # Structured outputs reject open objects; an optional field would let a claim skip confidence.
    for obj in objects(schema(["x"])):
        assert obj["additionalProperties"] is False
        assert sorted(obj["required"]) == sorted(obj["properties"])


def test_request_shape():
    req = request("Who wrote Dune?", [Source("s1", "Frank Herbert wrote Dune.")])
    assert req["model"] == "claude-opus-5-6"
    assert req["output_config"]["effort"] == "medium"
    assert req["output_config"]["format"]["type"] == "json_schema"
    assert req["messages"] == [
        {"role": "user", "content": "Who wrote Dune?\n\nSources:\n[s1] Frank Herbert wrote Dune."}
    ]
    assert "temperature" not in req
    assert request("q")["messages"][0]["content"] == "q"


def test_parse_spans():
    got = parse_spans(
        spans(
            {"kind": "cited", "text": " Herbert ", "source": "s1", "confidence": 0.97},
            {"kind": "inference", "text": "1965", "confidence": 1},
            {"kind": "abstain", "reason": "no sequel data"},
        ),
        ["s1"],
    )
    assert got == (
        Cited("Herbert", "s1", 0.97),
        Inference("1965", 1.0),
        Abstention("no sequel data"),
    )


@pytest.mark.parametrize(
    "text",
    [
        "not json",
        '{"answer": "x"}',
        spans(),
        '{"spans": {}}',
        spans({"kind": "inference", "text": "x", "confidence": 1.2}),
        spans({"kind": "inference", "text": "x", "confidence": -0.1}),
        spans({"kind": "inference", "text": "x", "confidence": "0.9"}),
        spans({"kind": "inference", "text": "x", "confidence": True}),
        spans({"kind": "inference", "text": "  ", "confidence": 0.5}),
        spans({"kind": "guess", "text": "x", "confidence": 0.5}),
        spans({"kind": "cited", "text": "x", "source": "made-up", "confidence": 0.9}),
        spans("inference"),
    ],
)
def test_parse_spans_rejects(text):
    with pytest.raises(ContractError):
        parse_spans(text, ["s1"])


def test_reply_views():
    r = Reply((Inference("Paris", 0.9), Inference("or Lyon", 0.3), Abstention("unsure")))
    assert r.answer == "Paris or Lyon"
    assert r.confidence == 0.9
    assert r.above(0.5).answer == "Paris"
    assert r.above(0.95).answer == ""
    assert r.above(0.95).confidence is None
    assert Reply((Abstention("no idea"),)).answer == ""


def test_parse_never_raises_on_model_output():
    ok = parse(message(spans({"kind": "inference", "text": "4", "confidence": 0.99})))
    assert ok.error is None and ok.answer == "4"
    assert parse(message("{}", stop_reason="refusal")).error == "stop_reason=refusal"
    assert parse(message('{"spans": [', stop_reason="max_tokens")).error == "stop_reason=max_tokens"
    assert (
        "confidence"
        in parse(message(spans({"kind": "inference", "text": "4", "confidence": 9}))).error
    )


def test_ask_sends_one_request(fake):
    client = fake(
        lambda kw: message(
            spans({"kind": "cited", "text": "Herbert", "source": "s1", "confidence": 0.9})
        )
    )
    reply, msg = asyncio.run(ask(client, "Who wrote Dune?", [Source("s1", "Herbert wrote Dune.")]))
    assert reply.claims == (Cited("Herbert", "s1", 0.9),)
    assert len(client.calls) == 1 and msg.stop_reason == "end_turn"


@pytest.mark.parametrize(
    "invalid",
    [
        spans({"kind": "inference", "text": None, "confidence": 1}),
        spans({"kind": "inference", "text": ["x"], "confidence": 1}),
        spans({"kind": "inference", "text": "x", "confidence": 1, "source": "s1"}),
        spans({"kind": "abstain"}),
        spans({"kind": "abstain", "reason": " "}),
        spans({"kind": "abstain", "reason": 0}),
        spans({"kind": "abstain", "reason": "unsure", "text": "a hidden claim"}),
        '{"spans":[{"kind":"abstain","reason":"unsure"}],"answer":"x"}',
        '{"spans":[{"kind":"inference","text":"x","confidence":0,"confidence":1}]}',
        '{"spans":[{"kind":"inference","text":"x","confidence":NaN}]}',
    ],
)
def test_closed_schema_without_coercion(invalid):
    assert parse(message(invalid), ["s1"]).error


def test_ambiguous_sources_fail_before_call():
    with pytest.raises(ValueError):
        request("q", [Source("a", "one"), Source("a", "two")])
