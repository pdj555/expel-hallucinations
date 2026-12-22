"""Exercise the wire format and interruption paths without a network."""

import asyncio
import json

import anthropic
import httpx2
import pytest
from conftest import message, spans
from test_bench import ANSWERS, GRADES, QS, scripted

from expel import bench, cli


def test_56_stops_and_billing_on_locked_sdk(tmp_path):
    bodies = []

    def handle(req):
        body = json.loads(req.content)
        bodies.append(body)
        # Include valid-looking text with a refusal and no text with a schema failure.
        text, stop = [
            ("Paris", "refusal"),
            ("Paris", "end_turn"),
            ('{"grade":"CORRECT"}', "schema_enforcement_failed"),
            ("", "schema_enforcement_failed"),
            ('{"grade":"CORRECT"}', "end_turn"),
        ][len(bodies) - 1]
        response = message(text, model=body["model"], tokens=100).model_dump(mode="json")
        response.update(stop_reason=stop, content=[{"type": "text", "text": text}] if text else [])
        return httpx2.Response(200, json=response)

    path = tmp_path / "answers.jsonl"

    async def run():
        async with anthropic.AsyncAnthropic(
            api_key="offline",
            max_retries=0,
            base_url="https://offline.invalid",
            http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handle), trust_env=False),
        ) as client:
            for n in (2, 1, 0):
                assert await bench.Runner(client, path, max_usd=1).run(QS[:1]) == n

    asyncio.run(run())
    assert len(bodies) == 5 and bodies[2] == bodies[4]
    for i, req in enumerate(bodies):
        grade = i in (2, 4)
        assert req["model"] == ("claude-sonnet-5-6" if grade else "claude-opus-5-6")
        assert req["output_config"]["effort"] == ("low" if grade else "medium")
        assert req["max_tokens"] == (2000 if grade else 8000)
        assert req["service_tier"] == "standard_only" and req["inference_geo"] == "global"
        assert not {"temperature", "top_p", "top_k", "thinking", "tools", "fallbacks"} & req.keys()
        assert ("format" in req["output_config"]) == (grade or i == 3)
        if grade:
            assert req["system"][0]["cache_control"] == {"type": "ephemeral"}
    rows = {r.arm: r for r in bench.read_records(path)}
    assert rows["plain"].grade == "NOT_ATTEMPTED" and rows["plain"].error is None
    assert rows["plain"].raw == rows["plain"].answer == ""
    assert rows["decline"].grade == "CORRECT"
    assert rows["contract"].error == "stop_reason=schema_enforcement_failed"
    assert rows["contract"].grade == rows["contract"].grade_above == "NOT_ATTEMPTED"
    assert bench.total_usd(path) == pytest.approx(0.0096)


def test_failed_seal_blocks_siblings_and_restart(tmp_path, fake, monkeypatch):
    client = fake(scripted(ANSWERS, GRADES))
    path = tmp_path / "answers.jsonl"
    save = bench.atomic_write

    def fail_after_append(target, text):
        if target.name == "ledger.sha256" and path.stat().st_size:
            raise OSError("disk unavailable")
        save(target, text)

    monkeypatch.setattr(bench, "atomic_write", fail_after_append)
    with pytest.raises(bench.CheckpointError):
        asyncio.run(bench.Runner(client, path, concurrency=3).run(QS))
    monkeypatch.setattr(bench, "atomic_write", save)
    with pytest.raises(ValueError, match="digest"):
        asyncio.run(bench.Runner(client, path).run(QS))
    assert not client.calls


def test_directory_lock_covers_report_and_second_writer(tmp_path, fake):
    client = fake(scripted(ANSWERS, GRADES))
    out = tmp_path / "answers.jsonl"
    with bench.locked(tmp_path):
        with pytest.raises(BlockingIOError):
            asyncio.run(bench.Runner(client, out).run(QS))
        with pytest.raises(BlockingIOError):
            cli.report(tmp_path, None)
    assert not client.calls


def test_interrupted_replace_preserves_original(tmp_path, monkeypatch):
    target = tmp_path / "README.md"
    target.write_text("<!-- results -->old<!-- /results -->")

    def fail(*args):
        raise OSError("interrupted")

    monkeypatch.setattr(bench.os, "replace", fail)
    with pytest.raises(OSError):
        cli.write_readme(target, "new")
    assert target.read_text() == "<!-- results -->old<!-- /results -->"
    assert list(tmp_path.iterdir()) == [target]


def test_no_budget_reset_by_changing_filename(tmp_path, fake):
    client = fake(scripted(ANSWERS, GRADES))
    asyncio.run(bench.Runner(client, tmp_path / "answers.jsonl").run(QS[:1]))
    with pytest.raises(ValueError, match="settings"):
        asyncio.run(bench.Runner(client, tmp_path / "other.jsonl").run(QS[:1]))
    assert len(client.calls) == 6


def test_decline_inside_inference_reaches_judge(tmp_path, fake):
    def respond(kw):
        if kw["model"] == bench.GRADER:
            return message('{"grade":"NOT_ATTEMPTED"}', model=kw["model"])
        return message(spans({"kind": "inference", "text": "I don't know.", "confidence": 1}))

    client = fake(respond)
    out = tmp_path / "answers.jsonl"
    asyncio.run(bench.Runner(client, out).run(QS[:1], ["contract"]))
    (r,) = bench.read_records(out)
    assert len(client.calls) == 2 and r.answer == "I don't know."
    assert r.grade == r.grade_above == "NOT_ATTEMPTED" and r.confidence == 1
    assert r.stop_reason == "end_turn" and r.error is None


def test_pending_cost_never_silently_rewrites_readme(tmp_path, fake):
    path, readme = tmp_path / "answers.jsonl", tmp_path / "README.md"
    readme.write_text("<!-- results -->old<!-- /results -->")

    def respond(kw):
        if len(client.calls) == 1:
            raise TimeoutError
        return scripted(ANSWERS, GRADES)(kw)

    client = fake(respond)
    for n in (2, 1):
        assert asyncio.run(bench.Runner(client, path).run(QS[:1])) == n
    with pytest.raises(SystemExit, match="unresolved"):
        cli.report(tmp_path, readme)
    assert readme.read_text() == "<!-- results -->old<!-- /results -->"
    assert json.loads((tmp_path / "summary.json").read_text())["held"] > 0


def test_zero_correct_and_constant_pairs_no_false_precision(tmp_path, fake):
    path = tmp_path / "answers.jsonl"
    client = fake(lambda kw: message("partial", stop_reason="refusal"))
    asyncio.run(bench.Runner(client, path, data_sha=bench.DATA_SHA).run(QS))
    report = cli.report(tmp_path, None)
    assert "No correct answers" in report and "Pilot or partial sample" in report
    assert "no interval" in report and "[+0.0, +0.0]" not in report
    assert "McNemar" not in report


def test_exact_budget_and_cache_ttls(tmp_path, fake):
    req = bench.answer_request("plain", QS[0], bench.contract.MODEL, "xhigh")
    cap = bench.reserve(dict(req, inference_geo="global", service_tier="standard_only"))
    client = fake(lambda kw: message("", stop_reason="refusal"))
    path = tmp_path / "answers.jsonl"
    for ceiling in (cap - 1e-9, cap):
        runner = bench.Runner(client, path, max_usd=ceiling, effort="xhigh")
        if ceiling < cap:
            with pytest.raises(bench.OverBudget):
                asyncio.run(runner.run(QS[:1], ["plain"]))
            assert not client.calls
        else:
            assert asyncio.run(runner.run(QS[:1], ["plain"])) == 1
    assert client.calls[0]["output_config"] == {"effort": "xhigh"}
    usage = bench.Usage.model_validate(
        {
            "input_tokens": 100,
            "output_tokens": 100,
            "cache_read_input_tokens": 100,
            "cache_creation_input_tokens": 200,
            "cache_creation": {"ephemeral_1h_input_tokens": 100, "ephemeral_5m_input_tokens": 100},
        }
    )
    assert bench.cost(bench.contract.MODEL, usage) == pytest.approx(0.00372)
    assert bench.cost(bench.GRADER, usage) == pytest.approx(0.00186)
    usage.cache_creation_input_tokens = 250
    with pytest.raises(ValueError):
        bench.cost(bench.GRADER, usage)


def test_torn_line_and_missing_digest_fail_closed(tmp_path, fake):
    path = tmp_path / "answers.jsonl"
    client = fake(scripted(ANSWERS, GRADES))
    asyncio.run(bench.Runner(client, path).run(QS[:1]))
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="incomplete"):
        asyncio.run(bench.Runner(client, path).run(QS[:1]))
    (tmp_path / "ledger.sha256").unlink()
    with pytest.raises(ValueError, match="missing"):
        asyncio.run(bench.Runner(client, path).run(QS[:1]))
    assert len(client.calls) == 6


def test_grader_refusal_keeps_cost_and_drops_partial_text(tmp_path, fake):
    def respond(kw):
        if kw["model"] == bench.GRADER:
            return message("refused prefix", model=kw["model"], stop_reason="refusal")
        return message("Paris.")

    client = fake(respond)
    path = tmp_path / "answers.jsonl"
    assert asyncio.run(bench.Runner(client, path).run(QS[:1], ["plain"])) == 0
    (row,) = bench.read_records(path)
    assert row.calls[-1]["stop"] == "refusal" and row.grade == "ERROR"
    assert row.usd == pytest.approx(0.036)
    assert "refused prefix" not in path.read_text()


@pytest.mark.parametrize("damage", ["truncate", "edit", "seal", "metadata"])
def test_damage_during_answer_stops_before_grading(tmp_path, fake, damage):
    path = tmp_path / "answers.jsonl"

    def respond(req):
        if len(client.calls) == 1:
            if damage == "truncate":
                path.write_bytes(b"")
            elif damage == "edit":
                before = path.read_bytes()
                after = before.replace(b'"id": 1', b'"id": 2')
                assert before != after and len(before) == len(after)
                path.write_bytes(after)
            elif damage == "seal":
                (tmp_path / "ledger.sha256").unlink()
            else:
                (tmp_path / "meta.json").unlink()
            return message("Paris")
        return message('{"grade":"CORRECT"}', model=req["model"])

    client = fake(respond)
    with pytest.raises(bench.CheckpointError):
        asyncio.run(bench.Runner(client, path).run(QS[:1], ["plain"]))
    assert len(client.calls) == 1
    with pytest.raises(ValueError):
        asyncio.run(bench.Runner(client, path).run(QS[:1], ["plain"]))
    assert len(client.calls) == 1
