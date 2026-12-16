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
    reqs = {a: bench.answer_request(a, q, "claude-opus-5-5", "medium") for a in bench.ARMS}
    for r in reqs.values():
        assert (r["model"], r["max_tokens"], r["output_config"]["effort"]) == (
            "claude-opus-5-5",
            8000,
            "medium",
        )
        assert r["messages"] == [{"role": "user", "content": q.problem}]
    assert "system" not in reqs["plain"] and "format" not in reqs["plain"]["output_config"]
    assert reqs["decline"]["system"] == bench.DECLINE
    assert "format" in reqs["contract"]["output_config"]
    # The contract carries the same permission to decline, so the arms isolate structure.
    assert (
        "If you don't know the answer, abstain instead of guessing." in reqs["contract"]["system"]
    )


def test_grader_prompt_is_the_published_one():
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
    assert bench.cost("claude-opus-5-5", m.usage) == pytest.approx(24.0)
    assert bench.cost("claude-sonnet-5-5", m.usage) == pytest.approx(12.0)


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
    assert errors[0].error == "ConnectionError: network down"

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
