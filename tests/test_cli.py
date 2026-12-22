import json

import anthropic
import pytest
from conftest import message, spans
from test_bench import CSV

from expel import bench, cli

README = "# x\n\nbefore\n\n<!-- results -->\nold\n<!-- /results -->\n\nafter\n"


def respond(kw):
    if kw["model"] == bench.GRADER:
        return message(json.dumps({"grade": "CORRECT"}), model=bench.GRADER, tokens=10)
    if "format" in kw["output_config"]:
        return message(spans({"kind": "inference", "text": "it", "confidence": 0.8}), tokens=10)
    return message("it", tokens=10)


def test_run_then_report_rewrites_only_the_block(tmp_path, monkeypatch, fake):
    data, readme, out = tmp_path / "q.csv", tmp_path / "README.md", tmp_path / "results"
    data.write_text(CSV, encoding="utf-8")
    readme.write_text(README, encoding="utf-8")
    client = fake(respond)
    monkeypatch.setattr(anthropic, "AsyncAnthropic", lambda **kw: client)
    monkeypatch.setenv("GITHUB_RUN_ID", "42")
    monkeypatch.setenv("GITHUB_SERVER_URL", "https://github.com")
    monkeypatch.setenv("GITHUB_REPOSITORY", "pdj555/expel-hallucinations")

    cli.main(
        ["run", "--max-usd", "1", "--data", str(data), "--out", str(out), "--readme", str(readme)]
    )

    text = readme.read_text(encoding="utf-8")
    assert text.startswith(
        "# x\n\nbefore\n\n<!-- results -->\n| claude-opus-5-6, effort medium, 2 questions |"
    )
    assert text.endswith("<!-- /results -->\n\nafter\n")
    assert "| contract, claims under 0.5 withheld | 100.0% | 0.0% | 0.0% | 1.000 |" in text
    assert "[Run](https://github.com/pdj555/expel-hallucinations/actions/runs/42)" in text
    summary = json.loads((out / "summary.json").read_text())
    assert summary["n"] == 2 and summary["calibration"]["mean_confidence"] == pytest.approx(0.8)

    once = readme.read_text(encoding="utf-8")
    cli.main(["report", "--out", str(out), "--readme", str(readme)])
    assert readme.read_text(encoding="utf-8") == once
    assert len(client.calls) == 2 * (3 + 3)


def test_readme_without_block_is_an_error(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text("# no block\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        cli.write_readme(readme, "table")


def test_csv_change_same_ids_and_limit_change_cannot_resume(tmp_path, monkeypatch, fake):
    import hashlib

    data, out = tmp_path / "q.csv", tmp_path / "results"
    data.write_text(CSV, encoding="utf-8")
    client = fake(respond)
    monkeypatch.setattr(anthropic, "AsyncAnthropic", lambda **kw: client)
    args = ["run", "--data", str(data), "--out", str(out), "--max-usd", "1"]
    cli.main(args)
    meta = (out / "meta.json").read_bytes()
    assert json.loads(meta)["sha256"] == hashlib.sha256(data.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="settings"):
        cli.main([*args, "--limit", "1"])
    data.write_text(CSV.replace("120,000", "110,000"))
    with pytest.raises(ValueError, match="settings"):
        cli.main(args)
    assert len(client.calls) == 12 and (out / "meta.json").read_bytes() == meta


def test_partial_report_shows_denominator_and_preserves_readme(tmp_path, monkeypatch, fake):
    data, readme, out = tmp_path / "q.csv", tmp_path / "README.md", tmp_path / "results"
    data.write_text(CSV)
    readme.write_text(README)

    def one_failure(kw):
        if len(client.calls) == 12:
            return message("{}", model=bench.GRADER)
        return respond(kw)

    client = fake(one_failure)
    monkeypatch.setattr(anthropic, "AsyncAnthropic", lambda **kw: client)
    with pytest.raises(SystemExit, match="incomplete"):
        cli.main(["run", "--data", str(data), "--out", str(out), "--max-usd", "1"])
    block = cli.report(out, None)
    assert "Paired 1 of 2" in block and "Custom CSV" in block
    assert "change vs told it may decline" in block
    with pytest.raises(SystemExit, match="partial"):
        cli.report(out, readme)
    assert readme.read_text() == README


def test_cli_requires_explicit_budget():
    with pytest.raises(SystemExit):
        cli.main(["run"])
