import pytest

from expel.bench import Record
from expel.stats import brier, ece, paired_diff, rates, summarize


def test_rates():
    r = rates(["CORRECT", "CORRECT", "INCORRECT", "NOT_ATTEMPTED"])
    assert r["correct"] == 0.5 and r["wrong"] == 0.25 and r["declined"] == 0.25
    # F1 is SimpleQA's: harmonic mean of correct and correct-given-attempted (0.5 and 2/3).
    assert r["f1"] == pytest.approx(2 * 0.5 * (2 / 3) / (0.5 + 2 / 3))
    assert rates(["NOT_ATTEMPTED"]) == {"correct": 0.0, "wrong": 0.0, "declined": 1.0, "f1": 0.0}


def test_ece():
    assert ece([0.8] * 5, [1, 1, 1, 1, 0]) == pytest.approx(0.0)
    assert ece([1.0, 1.0], [0, 0]) == pytest.approx(1.0)
    # Two bins: 0.95 vs 0.5 accuracy (gap 0.45), 0.25 vs 0.5 accuracy (gap 0.25).
    assert ece([0.95, 0.95, 0.25, 0.25], [1, 0, 1, 0]) == pytest.approx(0.35)


def test_brier():
    assert brier([1.0, 0.0], [1, 0]) == 0.0
    assert brier([0.5, 0.5], [1, 0]) == 0.25


def test_paired_diff():
    a = [1.0] * 50 + [0.0] * 50
    assert paired_diff(a, a) == (0.0, 0.0, 0.0)
    b = [0.0] * 30 + [1.0] * 20 + [0.0] * 50  # 30 fewer
    m, lo, hi = paired_diff(a, b)
    assert m == pytest.approx(-0.3)
    assert lo < m < hi < 0
    assert paired_diff(a, b) == (m, lo, hi)  # seeded


def rec(i, arm, grade, conf=None, above=None, **kw):
    if conf is not None:
        kw.setdefault("spans", [{"kind": "inference", "text": "x", "confidence": conf}])
    return Record(i, arm, "x", grade, confidence=conf, grade_above=above, **kw)


def test_summarize():
    records = [
        rec(1, "plain", "CORRECT"),
        rec(1, "decline", "CORRECT"),
        rec(1, "contract", "CORRECT", 0.9, "CORRECT"),
        rec(2, "plain", "INCORRECT"),
        rec(2, "decline", "NOT_ATTEMPTED", stop_reason="refusal"),
        rec(2, "contract", "INCORRECT", 0.3, "NOT_ATTEMPTED"),
        rec(3, "plain", "INCORRECT"),
        rec(3, "decline", "INCORRECT"),
        rec(3, "contract", "NOT_ATTEMPTED", above="NOT_ATTEMPTED", error="confidence 7"),
        # Question 4 is missing an arm, so it is not in the paired set.
        rec(4, "plain", "CORRECT"),
        rec(4, "decline", "CORRECT"),
        rec(4, "contract", "ERROR"),
    ]
    s = summarize(records)
    assert s["n"] == 3
    assert s["rows"]["plain"]["wrong"] == pytest.approx(2 / 3)
    assert s["rows"]["contract"]["wrong"] == pytest.approx(1 / 3)
    assert s["rows"]["contract_above"]["wrong"] == 0.0
    assert s["rows"]["contract_above"]["declined"] == pytest.approx(2 / 3)
    assert s["vs_plain"]["contract_above"]["wrong"][0] == pytest.approx(-2 / 3)
    cal = s["calibration"]
    assert cal["n"] == 2
    assert cal["brier"] == pytest.approx(((0.9 - 1) ** 2 + 0.3**2) / 2)
    assert s["refusals"] == {"plain": 0, "decline": 1, "contract": 0}
    assert s["contract_failures"] == 1


def test_summarize_needs_paired_records():
    with pytest.raises(ValueError):
        summarize([rec(1, "plain", "CORRECT")])


def test_missing_threshold_does_not_turn_a_wrong_answer_into_a_decline():
    records = [
        rec(1, "plain", "INCORRECT"),
        rec(1, "decline", "INCORRECT"),
        rec(1, "contract", "INCORRECT", 0.9),
    ]
    with pytest.raises(ValueError, match="threshold"):
        summarize(records)
    with pytest.raises(ValueError):
        rates(["ERROR"])
    records += [
        rec(2, "contract", "CORRECT", 0.7, "CORRECT"),
        rec(2, "plain", "CORRECT"),
        rec(2, "decline", "INCORRECT"),
    ]
    s = summarize(records, expected=3)
    assert s["n"] == 1 and s["expected"] == 3
    assert s["complete"] == {"plain": 2, "decline": 2, "contract": 1}
    assert s["rows"]["contract_above"]["declined"] == 0
    assert s["vs_decline"]["contract"]["wrong"] == (-1, -1, -1)
    assert s["vs_plain"]["contract"]["wrong"] == (0, 0, 0)


def test_pairs_align_by_id_and_multiclaim_answer_has_no_claim_label():
    rows = [
        rec(2, "plain", "INCORRECT"),
        rec(1, "plain", "CORRECT"),
        rec(1, "decline", "INCORRECT"),
        rec(2, "decline", "CORRECT"),
        rec(2, "contract", "CORRECT", 0.9, "CORRECT"),
        rec(
            1,
            "contract",
            "INCORRECT",
            1.0,
            "CORRECT",
            spans=[{"kind": "inference"}, {"kind": "inference"}],
        ),
    ]
    s = summarize(rows)
    assert s["vs_decline"]["contract"]["wrong"] == (0, 0, 0)
    assert s["vs_plain"]["contract"]["wrong"] == (0, -1, 1)
    assert s["calibration"]["attempted"] == 2
    assert s["calibration"]["n"] == 1
    assert s["calibration"]["brier"] == pytest.approx(0.01)
    with pytest.raises(ValueError, match="duplicate"):
        summarize([*rows, rows[-1]])


def test_equal_accuracy_can_hide_lost_correct_answers():
    pairs = [
        ("CORRECT", "CORRECT"),
        ("CORRECT", "NOT_ATTEMPTED"),
        ("INCORRECT", "CORRECT"),
        ("INCORRECT", "NOT_ATTEMPTED"),
    ]
    records = []
    for i, (before, after) in enumerate(pairs):
        records.extend(
            [
                rec(i, "plain", before),
                rec(i, "decline", before),
                rec(i, "contract", after, above=after),
            ]
        )
    s = summarize(reversed(records))
    assert s["vs_decline"]["contract"]["correct"][0] == 0
    assert s["permission_to_contract"]["CORRECT"]["CORRECT"] == 1
    assert s["permission_to_contract"]["CORRECT"]["NOT_ATTEMPTED"] == 1
    assert s["permission_to_contract"]["INCORRECT"]["CORRECT"] == 1
    assert s["permission_to_contract"]["INCORRECT"]["NOT_ATTEMPTED"] == 1


def test_paired_errors_and_sensitivity_use_question_ids():
    # Synthetic cases. Only one of the four disagreements involves an output failure.
    cases = [
        (11, "INCORRECT", "CORRECT", None),
        (17, "INCORRECT", "NOT_ATTEMPTED", None),
        (21, "INCORRECT", "NOT_ATTEMPTED", None),
        (23, "NOT_ATTEMPTED", "INCORRECT", "truncated"),
        (32, "INCORRECT", "INCORRECT", None),
        (33, "CORRECT", "CORRECT", None),
    ]
    rows = []
    for qid, before, after, failure in cases:
        rows.extend(
            [
                rec(qid, "plain", "CORRECT"),
                rec(qid, "decline", before, error=failure),
                rec(qid, "contract", after, above=after),
            ]
        )
    s = summarize(reversed(rows))
    assert s["paired_errors"] == {
        "n": 6,
        "permission_only": [11, 17, 21],
        "contract_only": [23],
        "both": 1,
        "neither": 1,
        "p_exact": 0.625,
    }
    assert s["without_failures"] == {
        **s["paired_errors"],
        "n": 5,
        "contract_only": [],
        "p_exact": 0.25,
    }
