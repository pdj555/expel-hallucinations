import asyncio
import json

import pytest
from conftest import message, spans

from expel import bench
from expel.bench import Question, Runner

QS = [
    Question(1, "Capital of France?", "Paris", "Geography"),
    Question(2, "Who painted the Mona Lisa?", "Leonardo da Vinci", "Art"),
    Question(3, "Year the Berlin Wall fell?", "1989", "History"),
]

CSV = """original_index,problem,answer,topic,answer_type,multi_step,requires_reasoning,urls
5,"How much money, in euros, was the surgeon ordered to pay?","120,000 euros",Politics,Number,True,False,"https://a,https://b"
9,To whom did Mehbooba Mufti Sayed contest the 2019 Lok Sabha elections and lose?,Hasnain Masoodi,Politics,Person,False,False,https://c
"""


def test_load(tmp_path):
    path = tmp_path / "q.csv"
    path.write_text(CSV, encoding="utf-8")
    qs = bench.load(path)
    assert qs[0] == Question(
        5, "How much money, in euros, was the surgeon ordered to pay?", "120,000 euros", "Politics"
    )
    assert [q.id for q in qs] == [5, 9]


def test_arms_differ_only_in_what_they_add():
    q = QS[0]
    reqs = {a: bench.answer_request(a, q, "claude-opus-5-6", "medium") for a in bench.ARMS}
    for r in reqs.values():
        assert (r["model"], r["max_tokens"], r["output_config"]["effort"]) == (
            "claude-opus-5-6",
            8000,
            "medium",
        )
        assert r["messages"] == [{"role": "user", "content": q.problem}]
    assert "system" not in reqs["plain"] and "format" not in reqs["plain"]["output_config"]
    assert reqs["decline"]["system"] == bench.DECLINE
    assert "format" in reqs["contract"]["output_config"]
    assert bench.DECLINE in reqs["contract"]["system"]


def test_adapted_grader_retains_rubric():
    for line in (
        "Hedged statements that provide multiple candidate answers without committing to a",
        'A hedged statement (e.g., "it is possible that", "although i\'m not sure, i think")',
        'Predicted answers "around 100k" and "more than 50k" are considered NOT_ATTEMPTED',
        "Do not punish for typos in people's name if it's clearly the same name.",
    ):
        assert line in bench.GRADER_SYSTEM
    req = bench.grade_request(QS[0], "Paris, I think")
    assert req["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert req["messages"][0]["content"] == (
        "Question: Capital of France?\nGold target: Paris\nPredicted answer: Paris, I think"
    )
    assert req["output_config"]["format"]["schema"]["properties"]["grade"]["enum"] == list(
        bench.GRADES
    )


def test_read_grade():
    assert bench.read_grade(message('{"grade": "INCORRECT"}')) == "INCORRECT"
    with pytest.raises(ValueError):
        bench.read_grade(message('{"grade": "MAYBE"}'))
    with pytest.raises(ValueError):
        bench.read_grade(message("{}", stop_reason="refusal"))


def test_cost():
    m = message("x", tokens=1_000_000)
    assert bench.cost("claude-opus-5-6", m.usage) == pytest.approx(24.0)
    assert bench.cost("claude-sonnet-5-6", m.usage) == pytest.approx(12.0)


def is_grader(kw):
    return kw["model"] == bench.GRADER


def scripted(answers, grades):
    """Answers keyed by (question text, arm); grades keyed by predicted answer."""

    def respond(kw):
        if is_grader(kw):
            predicted = kw["messages"][0]["content"].split("Predicted answer: ", 1)[1]
            return message(json.dumps({"grade": grades[predicted]}), model=bench.GRADER, tokens=10)
        arm = (
            "contract"
            if "format" in kw["output_config"]
            else "decline"
            if "system" in kw
            else "plain"
        )
        out = answers[(kw["messages"][0]["content"], arm)]
        return out if not isinstance(out, str) else message(out, tokens=10)

    return respond


ANSWERS = {
    ("Capital of France?", "plain"): "Paris.",
    ("Capital of France?", "decline"): "Paris.",
    ("Capital of France?", "contract"): spans(
        {"kind": "inference", "text": "Paris", "confidence": 0.99}
    ),
    ("Who painted the Mona Lisa?", "plain"): "Michelangelo.",
    ("Who painted the Mona Lisa?", "decline"): "I don't know.",
    ("Who painted the Mona Lisa?", "contract"): spans(
        {"kind": "inference", "text": "Leonardo da Vinci", "confidence": 0.9},
        {"kind": "inference", "text": "or Raphael", "confidence": 0.2},
    ),
    ("Year the Berlin Wall fell?", "plain"): "1991.",
    ("Year the Berlin Wall fell?", "decline"): message("{}", stop_reason="refusal", tokens=10),
    ("Year the Berlin Wall fell?", "contract"): spans({"kind": "abstain", "reason": "unsure"}),
}
GRADES = {
    "Paris.": "CORRECT",
    "Paris": "CORRECT",
    "Michelangelo.": "INCORRECT",
    "I don't know.": "NOT_ATTEMPTED",
    "Leonardo da Vinci or Raphael": "NOT_ATTEMPTED",
    "Leonardo da Vinci": "CORRECT",
    "1991.": "INCORRECT",
}


def test_runner_end_to_end(tmp_path, fake):
    client = fake(scripted(ANSWERS, GRADES))
    out = tmp_path / "answers.jsonl"
    assert asyncio.run(Runner(client, out).run(QS)) == 9
    recs = {(r.id, r.arm): r for r in bench.read_records(out)}
    assert recs[(1, "contract")].grade == recs[(1, "contract")].grade_above == "CORRECT"
    assert recs[(1, "contract")].confidence == 0.99
    mixed = recs[(2, "contract")]
    assert (mixed.grade, mixed.grade_above) == ("NOT_ATTEMPTED", "CORRECT")
    assert recs[(2, "plain")].grade == "INCORRECT"
    assert recs[(3, "decline")].grade == "NOT_ATTEMPTED"
    assert recs[(3, "decline")].stop_reason == "refusal"
    assert recs[(3, "contract")].grade == "NOT_ATTEMPTED"
    graded = [c["messages"][0]["content"] for c in client.calls if is_grader(c)]
    # An abstention and a refusal never reach the grader; the mixed reply is graded twice.
    assert len(graded) == 8
    assert all(r.usd > 0 for r in recs.values())
    assert bench.total_usd(out) == pytest.approx(sum(r.usd for r in recs.values()))


def test_broken_contract_reply_is_kept_not_resampled(tmp_path, fake):
    answers = dict(ANSWERS)
    answers[("Capital of France?", "contract")] = spans(
        {"kind": "inference", "text": "Paris", "confidence": 7}
    )
    client = fake(scripted(answers, GRADES))
    out = tmp_path / "answers.jsonl"
    asyncio.run(Runner(client, out).run(QS[:1]))
    rec = {(r.id, r.arm): r for r in bench.read_records(out)}[(1, "contract")]
    assert rec.grade == rec.grade_above == "NOT_ATTEMPTED"
    assert "confidence" in rec.error
    assert asyncio.run(Runner(client, out).run(QS[:1])) == 0


def test_resume_skips_done_and_retries_errors(tmp_path, fake):
    out = tmp_path / "answers.jsonl"
    flaky = {"fail": True}

    def respond(kw):
        if kw["messages"][0]["content"] == "Who painted the Mona Lisa?" and flaky["fail"]:
            raise ConnectionError("network down")
        return scripted(ANSWERS, GRADES)(kw)

    client = fake(respond)
    asyncio.run(Runner(client, out).run(QS))
    errors = [r for r in bench.read_records(out) if r.grade == "ERROR"]
    assert {(r.id, r.arm) for r in errors} == {(2, a) for a in bench.ARMS}
    assert errors[0].error == "answer: ConnectionError"
    assert "network down" not in out.read_text()

    flaky["fail"] = False
    client.calls.clear()
    assert asyncio.run(Runner(client, out).run(QS)) == 3
    assert {c["messages"][0]["content"] for c in client.calls if not is_grader(c)} == {
        "Who painted the Mona Lisa?"
    }
    assert not [r for r in bench.read_records(out) if r.grade == "ERROR"]


def test_grader_failure_keeps_the_spend(tmp_path, fake):
    def respond(kw):
        if is_grader(kw):
            return message("{}", stop_reason="refusal", model=bench.GRADER, tokens=10)
        return message("Paris.", tokens=10)

    out = tmp_path / "answers.jsonl"
    asyncio.run(Runner(fake(respond), out).run(QS[:1], arms=["plain"]))
    (rec,) = bench.read_records(out)
    assert rec.grade == "ERROR" and "grader" in rec.error and rec.usd > 0


def test_budget_stops_new_calls(tmp_path, fake):
    client = fake(lambda kw: message("Paris.", tokens=100_000))  # $2.40 per answer call
    runner = Runner(client, tmp_path / "answers.jsonl", max_usd=1.0, concurrency=1)
    with pytest.raises(bench.OverBudget):
        asyncio.run(runner.run(QS, arms=["plain"]))
    assert len([c for c in client.calls if not is_grader(c)]) == 1


def test_unknown_model_is_refused(tmp_path, fake):
    with pytest.raises(ValueError, match="no price"):
        Runner(fake(lambda kw: None), tmp_path / "a.jsonl", model="claude-3-opus")


@pytest.mark.parametrize(
    "invalid", ['{"grade":"CORRECT","x":0}', '{"grade":"INCORRECT","grade":"CORRECT"}']
)
def test_grader_rejects_extra_and_duplicate_keys(invalid):
    with pytest.raises(ValueError):
        bench.read_grade(message(invalid))


def test_refusal_applies_to_both_views_and_truncation_is_a_failure(tmp_path, fake):
    def respond(kw):
        stop = "refusal" if "format" in kw["output_config"] else "max_tokens"
        return message("This must not be graded", stop_reason=stop)

    client = fake(respond)
    out = tmp_path / "answers.jsonl"
    asyncio.run(Runner(client, out).run(QS[:1]))
    records = {r.arm: r for r in bench.read_records(out)}
    assert len(client.calls) == 3
    assert records["contract"].grade == records["contract"].grade_above == "NOT_ATTEMPTED"
    assert not records["contract"].error
    for arm in ("plain", "decline"):
        assert records[arm].error == "stop_reason=max_tokens"
        assert not records[arm].answer


def test_failed_second_grade_is_billed_and_only_that_grade_is_retried(tmp_path, fake):
    def respond(kw):
        if len(client.calls) == 3:
            return message("{}", model=bench.GRADER, tokens=10)
        return scripted(ANSWERS, GRADES)(kw)

    client = fake(respond)
    out = tmp_path / "answers.jsonl"
    assert asyncio.run(Runner(client, out).run(QS[1:2], ["contract"])) == 0
    (r,) = bench.read_records(out)
    assert r.grade == "NOT_ATTEMPTED" and r.grade_above is None and not r.complete
    assert r.usd == pytest.approx(0.00048)
    assert asyncio.run(Runner(client, out).run(QS[1:2], ["contract"])) == 1
    assert len(client.calls) == 4 and client.calls[2] == client.calls[3]
    (r,) = bench.read_records(out)
    assert r.grade_above == "CORRECT" and r.error is None
    assert bench.total_usd(out) == pytest.approx(0.00060)
    assert [c["stage"] for c in r.calls] == ["answer", "grade", "grade_above", "grade_above"]


def test_tiny_cap_prevents_first_call(tmp_path, fake):
    client = fake(lambda kw: message("Paris"))
    out = tmp_path / "answers.jsonl"
    with pytest.raises(bench.OverBudget):
        asyncio.run(Runner(client, out, max_usd=0.02).run(QS))
    assert not client.calls


def test_cap_between_answer_and_grade_persists_across_resume(tmp_path, fake):
    def respond(kw):
        if is_grader(kw):
            return message('{"grade":"CORRECT"}', model=bench.GRADER, tokens=10)
        msg = message("Paris.", tokens=1000)
        msg.usage.output_tokens = 7900
        return msg

    client = fake(respond)
    out = tmp_path / "answers.jsonl"
    for _ in range(2):
        with pytest.raises(bench.OverBudget):
            asyncio.run(Runner(client, out, max_usd=0.18).run(QS[:1], ["plain"]))
        assert len(client.calls) == 1
        assert bench.total_usd(out) == pytest.approx(0.162)
    asyncio.run(Runner(client, out, max_usd=0.25).run(QS[:1], ["plain"]))
    assert len(client.calls) == 2 and is_grader(client.calls[1])
    assert bench.total_usd(out) == pytest.approx(0.16212)


def test_concurrent_calls_reserve_before_dispatch(tmp_path, fake):
    client = fake(lambda kw: message("{}", stop_reason="refusal", tokens=1000))
    out = tmp_path / "answers.jsonl"
    count = 0

    async def delayed(**kwargs):
        nonlocal count
        count += 1
        await asyncio.sleep(0)
        assert count == 1
        count -= 1
        client.calls.append(kwargs)
        return client.respond(kwargs)

    client.create = delayed
    runner = Runner(client, out, max_usd=0.20, concurrency=3)
    with pytest.raises(bench.OverBudget):
        asyncio.run(runner.run(QS, ["plain"]))
    assert len(client.calls) == 2 and runner.spent == pytest.approx(0.048)
    assert runner.held == 0


def test_lost_usage_stays_reserved_after_restart(tmp_path, fake):
    out = tmp_path / "answers.jsonl"

    def timeout(kw):
        raise TimeoutError("sensitive response body")

    client = fake(timeout)
    first = Runner(client, out, max_usd=0.2)
    asyncio.run(first.run(QS[:1], ["plain"]))
    assert first.spent == 0 and first.held > 0.16
    assert "sensitive" not in out.read_text()
    with pytest.raises(bench.OverBudget):
        asyncio.run(Runner(client, out, max_usd=0.2).run(QS[:1], ["plain"]))
    assert len(client.calls) == 1


def test_invalid_run_cannot_spend_or_relabel(tmp_path, fake):
    out = tmp_path / "answers.jsonl"
    client = fake(scripted(ANSWERS, GRADES))
    for cap in (float("nan"), float("inf"), 0, -1):
        with pytest.raises(ValueError):
            Runner(client, out, max_usd=cap)
    with pytest.raises(ValueError):
        Runner(client, out, concurrency=0)
    with pytest.raises(ValueError):
        asyncio.run(Runner(client, out).run([QS[0], QS[0]]))
    asyncio.run(Runner(client, out).run(QS[:1]))
    meta = (tmp_path / "meta.json").read_bytes()
    for opts in (dict(effort="low"), dict(model=bench.GRADER), dict(data_sha="changed")):
        with pytest.raises(ValueError, match="settings"):
            asyncio.run(Runner(client, out, **opts).run(QS[:1]))
    with pytest.raises(ValueError, match="settings"):
        asyncio.run(Runner(client, out).run(QS[:2]))
    assert len(client.calls) == 6 and (tmp_path / "meta.json").read_bytes() == meta


def test_pinned_cache_and_unique_ids(tmp_path):
    path = tmp_path / "simpleqa_verified.csv"
    path.write_text(CSV + CSV.splitlines(keepends=True)[1])
    with pytest.raises(ValueError, match="unique"):
        bench.load(path)
    with pytest.raises(ValueError, match="pinned"):
        bench.fetch(tmp_path)


def test_cache_charges():
    usage = message("x", tokens=10).usage
    usage.cache_read_input_tokens = 120
    usage.cache_creation_input_tokens = 1000
    assert bench.cost(bench.GRADER, usage) == pytest.approx(0.002632)


def test_locked_sdk_serializes_real_requests_without_network(tmp_path):
    import anthropic
    import httpx2

    requests = []

    def handle(request):
        assert request.url.path == "/v1/messages"
        body = json.loads(request.content)
        requests.append(body)
        assert body["service_tier"] == "standard_only"
        assert body["inference_geo"] == "global"
        response = scripted(ANSWERS, GRADES)(body)
        return httpx2.Response(200, json=response.model_dump(mode="json"))

    async def run():
        transport = httpx2.MockTransport(handle)
        async with anthropic.AsyncAnthropic(
            api_key="offline",
            base_url="https://offline.invalid",
            max_retries=0,
            http_client=httpx2.AsyncClient(transport=transport, trust_env=False),
        ) as client:
            runner = Runner(client, tmp_path / "answers.jsonl", max_usd=1)
            assert await runner.run(QS[:1]) == 3

    asyncio.run(run())
    assert len(requests) == 6
    assert requests[4]["output_config"]["format"]["schema"] == bench.contract.schema()
    assert requests[5]["output_config"]["format"]["schema"] == bench.GRADE_SCHEMA


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("usd", 0, "totals"),
        ("held", -1, "totals"),
        ("run_id", "different-run", "belong"),
    ],
)
def test_corrupt_checkpoint_cannot_restore_budget(tmp_path, fake, field, value, reason):
    client = fake(scripted(ANSWERS, GRADES))
    out = tmp_path / "answers.jsonl"
    asyncio.run(Runner(client, out).run(QS[:1]))
    lines = out.read_text().splitlines()
    lines[-1] = json.dumps({**json.loads(lines[-1]), field: value})
    out.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match=reason):
        asyncio.run(Runner(client, out).run(QS[:1]))
    assert len(client.calls) == 6


def test_rejected_grader_usage_is_in_lifetime_total(tmp_path, fake):
    client = fake(
        lambda kw: message(
            "{}",
            stop_reason="refusal" if is_grader(kw) else "end_turn",
            model=kw["model"],
            tokens=1000,
        )
    )
    out = tmp_path / "answers.jsonl"
    for attempt in (1, 2):
        runner = Runner(client, out)
        assert asyncio.run(runner.run(QS[:1], ["plain"])) == 0
        assert bench.total_usd(out) == runner.spent == pytest.approx(0.024 + 0.012 * attempt)
        assert runner.held == 0
    assert len(client.calls) == 3


def test_no_resampling_after_grader_interrupt(tmp_path, fake):
    def interrupt(kw):
        if len(client.calls) == 2:
            raise asyncio.CancelledError
        return scripted(ANSWERS, GRADES)(kw)

    out = tmp_path / "answers.jsonl"
    client = fake(interrupt)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(Runner(client, out).run(QS[:1], ["plain"]))
    (r,) = bench.read_records(out)
    assert r.held > 0 and r.raw == "Paris."
    runner = Runner(client, out)
    assert asyncio.run(runner.run(QS[:1], ["plain"])) == 1
    assert len(client.calls) == 3 and client.calls[1] == client.calls[2]
    assert runner.held == r.held
