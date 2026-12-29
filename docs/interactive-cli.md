# Interactive CLI

The primary MedLens interface is a plain-text terminal session. Enter an English
biomedical question, watch stage messages, then read source findings, citations
and ranked articles. See the [Windows preview](windows-local-runtime.md) for
Vulkan and CPU or the [Apple Silicon MVP](mvp.md) for MLX. The CLI works
without running the MedLens HTTP API.

## Start

On Windows follow the [PowerShell setup and CLI steps](windows-setup.md).
On Apple Silicon follow the [macOS installation](../README.md#installation) and run

```sh
.venv/bin/medlens
```

From a checkout, `.venv/bin/python scripts/medlens_cli.py` is equivalent. Help and
an idle session do not load models. Accepted research jobs require the prepared
BGE assets. Generating findings also requires the local Qwen tokenizer and model.

The interface is Russian and accepts English biomedical research questions.
Use `--plan-only --question "Top 5 lifestyle habits to improve sleep"` to print
the [local plan](question-planning.md) as JSON. This needs no model files or
network connection. Exit code 0 means ready and 2 means clarification is needed,
the request is unsupported or input is invalid. Interactive mode prompts again
when a question needs clarification. Submit the full revised question.

The preview includes [planned PubMed terms](pubmed-search-plan.md). Use
`--limit 10` to see a typical broad question split into seven topic matches
and three review matches. A `--pubmed-query` override uses one search. The
same flags work with `--plan-only` for offline inspection.

Source text and quotations remain in their original language. Each accepted job searches PubMed
anew and can reuse unchanged passage vectors. The application records
`medlens-mvp-source-findings-v7` for MLX and `medlens-llama-source-findings-v5`
for llama.cpp. Exact quotations are selected by
`source-findings-task-scoped-v5-h4a-task-aware-specific-comparison`. A second
call to the same runtime prepares a [partial English summary](local-synthesis.md).
In HTML exports, follow a citation ID to its quotation. If a finding fails
the [scope checks](claim-verification.md), read the reason and any remaining
observations. Use `/evidence` to see passages excluded from the answer.
When scope exclusions apply, HTML exports omit the full evidence transcript.

```text
Вопрос> How does NLRP3 inflammasome activation contribute to pancreatic beta-cell dysfunction in type 2 diabetes?
```

The CLI prints the request ID, stage changes, execution and answer statuses,
source-findings cards with citations/cautions, and ranked PubMed articles. It
returns to `Вопрос>` only after the job and cleanup finish. Rejected input or a
recoverable job failure allows another question.

## Commands

| Command | Action |
| --- | --- |
| `/help` | Show the short command reference. |
| `/evidence` | Inspect [study passages](study-evidence.md), each sentence's section, character offsets, automatic labels and missing information. |
| `/export [PATH]` | Export that job as public `.html` or `.json`; omit the path for HTML in its job directory. |
| `/quit` | Exit while idle; `/exit` is an alias. |

Blank lines are ignored. Commands needing a result explain when none exists.
An invalid question does not erase the last result available for evidence/export.

## Search settings

Defaults are up to 100 PubMed candidates, top-10 Dense-ranked articles and
source-findings generation. The [selection summary](evidence-ranking.md)
distinguishes the ranked shortlist from the PMIDs that supplied excerpts.
It labels suggested topics, missing matches and article omissions.
Use `--backend` to select the local runtime.

```sh
.venv/bin/medlens --limit 30 --top-k 5
.venv/bin/medlens --search-only
.venv/bin/medlens --question 'How does NLRP3 inflammasome activation contribute to pancreatic beta-cell dysfunction in type 2 diabetes?' --limit 10
```

`--question` processes one question and exits. `--limit` accepts 1–300 and
`--top-k` 1–10. `--search-only` returns articles/evidence without Qwen inference.
`--pubmed-query 'EXPRESSION'` submits that exact candidate-search expression for
the session; the original question still drives ranking and findings.

`--root` selects the project/resources. `--storage-dir` selects job storage
(default `ROOT/results/cli-requests`); `--cache` selects the embedding cache
(default `ROOT/.cache/embeddings/bge-input-v1`). They must be disjoint. Settings
remain fixed within the session; one service runs one accepted job at a time.

## Export and local artifacts

```text
Вопрос> /export
Вопрос> /export "/tmp/MedLens report.html"
Вопрос> /export /tmp/medlens-result.json
```

The default export is `results/cli-requests/REQUEST_ID/report-public.html`. HTML
contains the displayed result and all selected evidence; it is standalone. JSON
contains the public envelope, including source spans/versions, statuses and
timings. Choose an existing directory and quote paths containing spaces.
Existing files are never overwritten.

Exports use the same public projection as the API. They do not copy private
`run/report.html`, model prompts/calls, runtime paths or raw exceptions. Private
run artifacts stay in the job directory. `job.json` preserves the public result.
Terminal controls are escaped for display; stored quotations are not rewritten.

## Completion and exit

End of input at the prompt and `/quit` exit 0. Ctrl+C exits 130. During an
active request it asks the supervisor to stop the worker and its model
processes, then waits for cleanup. A cancelled job records `interrupted`.
Repeated Ctrl+C is ignored during cleanup. Closing an HTTP client still
leaves its accepted job running. Interrupted work is never resumed automatically.

For interactive input, the request budget begins before validation/admission
after the question is entered; time spent typing is excluded. A one-shot request
starts its clock at CLI invocation. The shared 180-second policy reserves
175 seconds for work, three for stopping and reaping the request processes
and two for delivery. The CLI records delivery after printing/flushing the
terminal result. Slow terminal output still needs an observed full-request
measurement; work-budget enforcement alone is not a latency pass.

For `--question`, a successful job exits 0, invalid input or answer-validation
failure exits 2, other job failure exits 1, and interruption exits 130. Partial
findings and insufficient evidence can be successful executions: read answer
status separately. Uncertain cleanup/storage stops admission instead of
starting another job. A deadline failure exits 1 in one-shot mode and reports
`search_timeout`. A timeout during synthesis can retain the partial quotation
display. See [request reliability](request-reliability.md).

Nonempty source-findings displays remain `partial`. Exact quotations do not
prove support for the requested comparison or completeness. Independent semantic
and clinical validation remain absent; the [known limits](biomedical-quality-improvement.md)
and human-reference gates are unchanged.

## Historical CLI integration evidence

The original CLI record predates the unified source-findings-only policy.
Its test counts and smoke requests describe that feature snapshot, not current
final acceptance. The [integration record](experiments/interactive-cli.json) binds the implementation
and local smoke artifacts. The full suite passed **535 tests with 9 optional
native skips (544 total)**, including **23 new CLI tests**. These cover the input
loop, recoverable failures, exit codes, stage-complete versus actual cleanup,
Ctrl+C and repeated SIGINT during drain, safe rendering and public exports.
An isolated Python launch with site packages disabled reached the prompt and
exited without importing FastAPI, numpy, torch, transformers or MLX.

A real terminal session retrieved ten fresh PubMed articles, displayed a partial
source-findings answer and evidence, exported HTML/JSON, rejected a query without
searchable terms, and refused to overwrite an export. A separate real Ctrl+C
check waited for the accepted Qwen job to finish with runtime cleanup confirmed
before exiting 130. Repeated-signal behavior is covered by the deterministic worker test.
A one-shot search-only request also completed without loading Qwen. These are
functional checks, not a new answer-quality evaluation or latency benchmark.
