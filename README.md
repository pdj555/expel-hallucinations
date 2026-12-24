# expel-hallucinations

An output contract for Claude. Every claim in a reply is cited to a supplied source, stated as an inference with the probability it is true, or withheld. Structured outputs enforce the shape; nothing is repaired after the fact.

Does the contract cut confident wrong answers by more than simply telling the model it may decline? Three arms on [SimpleQA Verified](https://huggingface.co/datasets/google/simpleqa-verified), same model, effort, and token budget:

- **plain**: the question alone.
- **told it may decline**: one system sentence, "If you don't know the answer, say so instead of guessing."
- **contract**: the span schema, with the same permission.

## Results

<!-- results -->
No run yet.
<!-- /results -->

## Use

```python
from anthropic import AsyncAnthropic
from expel.contract import Source, ask

reply, _ = await ask(AsyncAnthropic(), "Who wrote it?", [Source("s1", "...")])
reply.spans  # Cited | Inference | Abstention
reply.above(0.5)  # claims under 0.5 withheld
reply.error  # set on a contract failure, never raised
```

## Reproduce

```sh
uv sync
ant auth login   # or set ANTHROPIC_API_KEY
uv run expel run --limit 6   # smoke test
uv run expel run             # 1,000 questions x 3 arms, stops starting calls at --max-usd 60
```

Runs resume: the same command calls only what is missing or failed. `uv run expel report --readme README.md` rescores `results/` and rewrites the table.

## Method

- Data: SimpleQA Verified, 1,000 questions (Google DeepMind, MIT). The file's sha256 is recorded with every run.
- Grading: the benchmark's published autorater prompt, run by Claude Sonnet 5.5, labels each answer correct, incorrect, or not attempted. API refusals count as not attempted.
- Intervals: paired bootstrap over questions, 4,000 resamples. Only questions graded in every arm are scored.
- Calibration: the contract's highest claim confidence against whether its answer was graded correct.
- The 0.5 withholding threshold was fixed before any run.

v0.1 scored 51 hand-written questions, and its contract raised wrong answers from 7.8% to 16.0%. v0.2 replaces them with a public benchmark and adds the arm that separates the contract from permission to decline.
