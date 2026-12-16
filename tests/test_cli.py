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

    cli.main(["run", "--data", str(data), "--out", str(out), "--readme", str(readme)])

    text = readme.read_text(encoding="utf-8")
    assert text.startswith(
        "# x\n\nbefore\n\n<!-- results -->\n| claude-opus-5-5, effort medium, 2 questions |"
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
