# expel-hallucinations

Does asking Claude to label each claim reduce wrong answers without losing correct ones?

The [evaluation](evidence/claude.md) compares three replies to each SimpleQA Verified question. The first prompt asks the question alone. The second gives permission to decline. The third adds a structured contract and confidence scores to that permission. A fourth view withholds claims below 0.5 from the same contract reply.

## Results

<!-- results -->
No v0.2 Claude results yet.
<!-- /results -->

The report counts corrections, lost correct answers and changes to no attempt on matched questions. A missing grade excludes the question from all four views. Output failures appear separately within no attempt.

## Check the runner offline

```sh
uv run --locked --no-editable pytest
uv run --locked --no-editable expel run --help
```

The [regression tests](tests/test_controls.py) cover malformed replies, incomplete pairs and whether the runner can spend again after losing a checkpoint. The [SDK tests](tests/test_recovery.py) use simulated replies. Neither requires an API key.

## Use the contract

Each span makes an inference, cites a supplied source ID or declines with a reason. The [parser](src/expel/contract.py) checks the fields, source IDs and confidence bounds. A valid ID alone cannot establish that the source supports the claim.

```python
from anthropic import AsyncAnthropic
from expel.contract import Source, ask

# A live request costs money. Run inside an async function.
reply, message = await ask(
    AsyncAnthropic(), "Who wrote Dune?", [Source("s1", "Frank Herbert wrote Dune.")]
)
if reply.error is None:
    print(reply.above(0.5).answer)
```

## Run or resume

Read the [protocol and budget limits](evidence/claude.md) before spending. The CLI requires an explicit `--max-usd`. Use the same settings and directory to resume. Keep the ledger, digest and metadata together. Old results lack the new checks and require separate storage.

`uv run --locked expel report --out results/pilot` reads a local run without calling a model. Add `--readme README.md` to replace the results block after all requested pairs are complete and all reservations are settled.
