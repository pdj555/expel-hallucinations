"""Regression checks for validation, grading and spending across restarts."""

import asyncio

import pytest
from conftest import message, spans
from test_bench import ANSWERS, GRADES, QS, scripted

from expel import bench, contract, stats


def test_unknown_fields_rejected():
    assert contract.parse(message(spans({"kind": "abstain", "reason": "?", "text": "x"}))).error


def test_api_refusal_covers_both_views(tmp_path, fake):
    client = fake(lambda kw: message('{"spans":[]}', stop_reason="refusal"))
    path = tmp_path / "answers.jsonl"
    asyncio.run(bench.Runner(client, path).run(QS[:1], ["contract"]))
    (row,) = bench.read_records(path)
    assert row.grade == row.grade_above == "NOT_ATTEMPTED" and row.error is None
    assert len(client.calls) == 1


def test_missing_filtered_grade_excludes_pair():
    rows = [bench.Record(1, arm, "x", "INCORRECT") for arm in bench.ARMS]
    with pytest.raises(ValueError):
        stats.summarize(rows)


def test_no_dispatch_for_tiny_cap(tmp_path, fake):
    client = fake(scripted(ANSWERS, GRADES))
    path = tmp_path / "answers.jsonl"
    with pytest.raises(bench.OverBudget):
        asyncio.run(bench.Runner(client, path, max_usd=0.01).run(QS[:1], ["plain"]))
    assert not client.calls


def test_failed_grader_billed_once_per_attempt(tmp_path, fake):
    client = fake(lambda kw: message("{}", model=kw["model"], tokens=1000))
    path = tmp_path / "answers.jsonl"
    for _ in range(2):
        asyncio.run(bench.Runner(client, path).run(QS[:1], ["plain"]))
    assert len(client.calls) == 3
    assert bench.total_usd(path) == pytest.approx(0.048)


def test_schema_demands_at_least_one_span():
    assert (
        contract.request("q")["output_config"]["format"]["schema"]["properties"]["spans"].get(
            "minItems"
        )
        == 1
    )


def test_blank_end_turn_is_output_failure(tmp_path, fake):
    path = tmp_path / "answers.jsonl"
    asyncio.run(bench.Runner(fake(lambda kw: message("  ")), path).run(QS[:1], ["plain"]))
    (row,) = bench.read_records(path)
    assert row.grade == "NOT_ATTEMPTED" and row.error


def test_lone_surrogate_is_not_a_claim():
    invalid = spans({"kind": "inference", "text": "\ud800", "confidence": 0.8})
    assert contract.parse(message(invalid)).error


@pytest.mark.parametrize("damage", ["lost_file", "lost_tail", "stale_line"])
def test_checkpoint_loss_blocks_spending(damage, tmp_path, fake):
    client = fake(scripted(ANSWERS, GRADES))
    path = tmp_path / "answers.jsonl"
    asyncio.run(bench.Runner(client, path).run(QS[:2], ["plain"]))
    lines = path.read_bytes().splitlines(keepends=True)
    if damage == "lost_file":
        path.unlink()
    elif damage == "lost_tail":
        path.write_bytes(b"".join(lines[:1]))
    else:
        with path.open("ab") as f:
            f.write(lines[0])
    client.calls.clear()
    with pytest.raises(ValueError):
        asyncio.run(bench.Runner(client, path).run(QS[:2], ["plain"]))
    assert not client.calls


@pytest.mark.parametrize("fault", ["model", "overrun", "bad_usage", "wrong_tier"])
def test_billing_fault_survives_resume(fault, tmp_path, fake):
    def respond(kw):
        if len(client.calls) > 1:
            return scripted(ANSWERS, GRADES)(kw)
        msg = message("Paris.", model=kw["model"])
        if fault == "model":
            msg.model = bench.GRADER
        elif fault == "overrun":
            msg.usage.output_tokens = 100_000
        elif fault == "wrong_tier":
            msg.usage.service_tier = "priority"
        else:
            msg.usage.input_tokens = -1
        return msg

    client = fake(respond)
    path = tmp_path / "answers.jsonl"
    for _ in range(2):
        with pytest.raises((bench.OverBudget, ValueError)):
            asyncio.run(bench.Runner(client, path).run(QS[:2], ["plain"]))
        assert len(client.calls) == 1
