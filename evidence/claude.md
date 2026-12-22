# Claude evaluation protocol

**Unrun.** The primary comparison is the contract minus permission to decline, measured in percentage points of wrong answers across all paired questions. Report the change in correct answers alongside it. A model that always declines makes zero errors and answers nothing.

## Fixed inputs

Use the first six rows (original indices 5, 8, 9, 13, 14, 15) for the paid check. The full run uses all 1,000 [SimpleQA Verified](https://huggingface.co/datasets/google/simpleqa-verified/tree/0dc97e0d28d8233463e005cdc4475cc2a13ba2dc) rows in file order. The CSV SHA256 is `b5db21155444763543fe31b67e7cf28ce2bb225742a5b889421c5f182e2f92f5`. [Haas et al.](https://arxiv.org/abs/2509.07968) describe the benchmark.

Use the direct Claude API with standard service and global routing. No tools, retrieval, supplied sources or retries inside the SDK. The table gives the runner's [price assumptions](https://platform.claude.com/docs/en/about-claude/pricing) in USD per million tokens.

| Role | API ID | Effort | Max output | Input | Output | 5 min write | Cache read |
|---|---|---|---:|---:|---:|---:|---:|
| Answer | [`claude-opus-5-6`](https://platform.claude.com/docs/en/models/opus-5-6/overview) | medium | 8,000 | 4 | 20 | 5 | 0.20 |
| Grade | [`claude-sonnet-5-6`](https://platform.claude.com/docs/en/models/sonnet-5-6/overview) | low | 2,000 | 2 | 10 | 2.50 | 0.10 |

[Request settings](https://platform.claude.com/docs/en/api/messages/create) use `inference_geo="global"` and `service_tier="standard_only"`. For 5.6, set [effort](https://platform.claude.com/docs/en/build-with-claude/effort) in `output_config` and omit thinking and sampling overrides. Use `output_config.format` for contract answers and grades. The [schema](https://platform.claude.com/docs/en/build-with-claude/structured-outputs/schema-rules) requires at least one span. Local validation checks confidence bounds and nonblank fields.

The [offline tests](../tests/test_recovery.py) send requests through the locked Python SDK to a mock transport. They exercise refusals and [billed schema failures](https://platform.claude.com/docs/en/build-with-claude/structured-outputs/later-models). They cannot verify account access, live schema acceptance, actual usage or answer quality.

Plain sends the question alone. Permission adds one sentence. Contract includes that same sentence, instructions for claim confidence and [structured output](https://platform.claude.com/docs/en/build-with-claude/structured-outputs). This compares the package of changes. It cannot identify a schema-only effect.

The [grader](../src/expel/bench.py) adapts the benchmark rubric to a cached system message and a closed grade enum. It sees the question, reference and answer without arm labels. Google used GPT-4.1 in its [starter evaluation](https://huggingface.co/datasets/google/simpleqa-verified#evaluation-prompt). A same-family Claude judge may favor certain answer styles. Inspect disagreements against gold before making a performance claim.

## Paid commands

Only run after approval. Check model access, pricing and the [Opus retention requirement](https://platform.claude.com/docs/en/models/opus-5-6/overview) first. Use a local Unix filesystem and an authorized key. Keep private runs local. The manual GitHub workflow prints a summary to the job log. Its optional publication step pushes raw answers and grades to a public branch only after success. The hosted runner discards its local ledger when the job ends. Each new job has its own budget. The pilot has at most 18 answer requests and 24 grading requests in one uninterrupted pass. It only tests the evaluation process. The $1 stop can interrupt it before six complete pairs.

```sh
uv run --locked --no-editable expel run --limit 6 --out results/pilot \
  --model claude-opus-5-6 --effort medium --grader claude-sonnet-5-6 \
  --concurrency 1 --max-usd 1
uv run --locked --no-editable expel report --out results/pilot
```

Stop after the pilot. Check completeness, observed charges against usage, refusal and failure handling, both contract grades and grader disagreements. Reconcile any unknown spend before proceeding. Leave the prompt and 0.5 threshold fixed. The following is a separate, independently budgeted run only after authorization. It repeats the six questions. Use a clean results directory. The $60 stop may leave the run incomplete.

```sh
uv run --locked --no-editable expel run --out results/full \
  --model claude-opus-5-6 --effort medium --grader claude-sonnet-5-6 \
  --concurrency 1 --max-usd 60
uv run --locked --no-editable expel report --out results/full
```

## Stop rule and audit trail

Before every request, the runner adds metered spend, unresolved reservations and the next reservation. If that sum exceeds the directory budget, it waits for active calls to settle or stops with a nonzero exit. A reservation prices the full output limit plus one input token per JSON request byte and 1,024 extra tokens at the five-minute cache-write price. This local estimate cannot guarantee the provider invoice. Unexpected usage above a reservation or a different returned model stops dispatch. An interrupted request without usage keeps its reservation.

To resume, keep the entire directory and repeat the command. The cap applies to cumulative spend in that directory. Increasing the cap authorizes more spend in the runner. Starting in a fresh directory starts a new budget. An unresolved request keeps its reservation even if a retry succeeds. The runner cannot reconcile it against the provider. Verify charges separately.

The directory lock excludes a second writer or report. `meta.json` binds the ledger name, ordered questions, data, settings, SDK, prices and protocol. Each line in `answers.jsonl` is cumulative. Sum only the latest record per question and condition. A grader retry reuses the answer and any completed grade. The runner flushes each line to disk and atomically replaces `ledger.sha256` before dispatch. The two writes are separate. If interrupted between them, the digest mismatch blocks resume. Preserve all three files and inspect the discrepancy before spending again. An unexpected model, invalid usage, unexpected billing tier or charge over the reservation blocks further dispatch on restart.

The digest catches accidental changes, including loss of a complete trailing line. It cannot detect deletion or rollback of the entire directory. Reporting writes `summary.json` separately. A partial run or unresolved reservation blocks README replacement.

## Scoring

- Include only IDs graded in all three conditions and the filtered contract view. A failed or missing grade leaves that pair incomplete. Report completion by condition.
- Discard partial text from an [API refusal](https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback). Count it as no attempt in both applicable views. Record truncations, schema failures and empty or invalid output separately within no attempt. Do not regenerate them. A grader refusal or invalid grade remains incomplete.
- Grade nonempty claims even when they sound like refusals. Withhold claims below 0.5, regrade changed text, reuse identical grades and score empty text as no attempt. F1 is the harmonic mean of correct per question and correct per attempt.
- Report the full permission-to-contract grade table, including correct answers retained and lost. Resample question differences 4,000 times with replacement using seed 0 for central 95% percentile intervals. Suppress collapsed intervals in the report. Give a two-sided exact McNemar test conditional on discordant wrong-answer pairs when there are any. Also exclude every question with an output failure as a sensitivity check. Comparisons with plain and the filtered view are secondary.
- Compute Brier score and ten-bin equal-width calibration error only on attempted contract answers with one claim. The target is agreement with the grader. Multi-claim answers lack separate truth labels.

## Before a performance claim

Review all changed outcomes against gold with condition labels hidden, plus a fixed random sample of agreements. Report reviewer disagreements and any dependence on handling output failures. A six-question pilot, an incomplete comparison or a baseline without correct answers cannot support the claim. For the full comparison, set an acceptable loss in correct answers before seeing results. Require the interval for the error change to lie below zero and the lower bound for the correct-answer change to clear that margin. Report both intervals and all counts even if the result is inconclusive.
