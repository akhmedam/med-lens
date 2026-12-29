# Supported MVP

This page and [ADR 0007](adr/0007-unified-mvp-policy.md) define the supported
application. Older experiment reports preserve their original models, options
and measurements; they do not select the current application policy.

| Decision | Supported application |
| --- | --- |
| Interface | Plain-text `medlens` CLI; optional loopback `medlens-api` |
| Platform | macOS on Apple Silicon; Python 3.11 |
| Question scope | English biomedical research questions |
| Acquisition | Fresh bounded PubMed title/abstract search for every request |
| Candidates and display | Default 100 candidates and top-10 articles; request limits 1–300 and 1–10 |
| Ranking | Pinned BGE-base-en-v1.5 on MPS; maximum-window cosine similarity per article |
| Answer format | Partial English synthesis plus exact study-context and finding quotations |
| Application / selector policy | `medlens-mvp-source-findings-v7` / `source-findings-task-scoped-v5-h4a-task-aware-specific-comparison` |
| Request budget | 180 s total (175 s work + 3 s cleanup + 2 s delivery), starting before validation/admission |
| Generator | Pinned Qwen3.5-4B four-bit artifact in the isolated MLX runtime |
| Reranking and fallback | No additional reranker; no automatic model/backend or stale-source fallback |
| Verification | [Exact quotation binding and limited scope checks](claim-verification.md) with no independent scientific review |

## Run

Follow [README installation](../README.md#installation), then start the session:

```sh
.venv/bin/medlens
```

For one question instead of a session:

```sh
.venv/bin/medlens --question 'How does NLRP3 inflammasome activation contribute to pancreatic beta-cell dysfunction in type 2 diabetes?'
```

`/help`, `/evidence`, `/export [PATH]` and `/quit` are the terminal commands.
`--search-only` disables Qwen generation and retains articles and selected
fragments. The [CLI guide](interactive-cli.md) describes bounded search settings,
public HTML/JSON export, exit codes and graceful shutdown. The
[API guide](local-api.md) documents the same workflow over local HTTP.

The public CLI fixes the answer style and model. API
`answer_style`, if supplied, must equal `source-findings`; `draft` is rejected.
This is one supported answer format, not an automatic choice between pipelines.

## What the result means

Each request searches PubMed again. The original question drives ranking and
source selection. A transparent lexical planner removes recorded question
scaffolding for candidate acquisition; an explicit `--pubmed-query` expression
is submitted unchanged. Language and topic are not classified, and no automatic
translation is performed. Nonempty results do not establish relevance or
exhaustive coverage of PubMed.

Unchanged passage inputs reuse verified cached BGE vectors. New or changed
inputs are encoded. Requests retain source snapshots and exact text versions;
an upstream failure is not replaced with an older successful collection.

The [evidence ranking](evidence-ranking.md) selects up to three focused
sources or five overview and list sources. The ranked display retains up to
ten articles. [Study passages](study-evidence.md) group source sentences and
mark missing details. Qwen selects exact sentence IDs and applicability in one bounded
call over up to three articles with up to two fragments each. The selector
also requires recognized primary-null
findings and applies bounded postselection endpoint checks. These vetoes preserve
uncertainty and do not certify clinical support. Program checks exclude recognized
scope mismatches and objective- or
procedure-only findings; they do not establish positive scientific support.
A second call to the loaded model produces a [local summary](local-synthesis.md).
Cards retain source titles, study context, findings, citations and applicability
cautions. A nonempty answer remains `partial`: exact quotation identity does
not certify support for the question or completeness. `independent_validation`
and semantic-support verification remain false. Empty evidence and scope
exclusions produce an explicit insufficient-evidence result; malformed output
is withheld. Execution status and answer status are separate.

One application instance accepts one job at a time. Each request runs in a fresh
POSIX process group or Windows Job Object, with sequential BGE and Qwen phases. Work stops at the shared
175-second boundary. Up to three seconds remain for process termination/reaping
and two for terminal delivery. Admission waits for confirmed cleanup and stops
if cleanup is uncertain. CLI Ctrl+C requests cancellation and waits for cleanup.
An API server shutdown waits for the active job under its existing deadline.
Public reports exclude raw prompts, runtime paths and diagnostic exceptions.
Private run artifacts remain local.

A deadline failure has execution status `failed`. A saved quotation selection
may survive a timeout during synthesis. A deadline failure cannot count as a
scientifically appropriate abstention. The enforced work/cleanup boundaries do
not establish a client-latency SLA: HTTP polling, response receipt and CLI output
are measured explicitly. See [request reliability](request-reliability.md).

## Quality objective and separate acceptance requirements

Under the [2026-11-16 quality-policy amendment](usefulness-research.md#acceptance-criteria),
the quality objective is **the best measured quality among the sequentially tested
justified hypotheses**. Report useful-selection counts and denominators, explicit
unknowns, null effects, regressions and failures. There is **no minimum useful
percentage or count for MVP readiness**; this change does not establish readiness.

The current limits are **50% unnecessary abstentions among reference-confirmed
answerable queries** and **180 seconds per full request**, including network,
model loading, delivery and cleanup. Policy v3 increases the request limit from
60 to 180 seconds. Earlier evaluations retain their original timing criteria. A zero
answerability denominator is not an automatic pass. Unknowns remain distinct;
the source-quality facets and existing critical scope-error blocker are unchanged.
The [human-confirmation record](human-confirmation.md) labels its original useful
floor as historical. Frozen plans, results and reviews are not rewritten.

The original human source-reference form remains blank and preserved. A separate
prior AI-origin reference contains 208 article/query judgments. Those judgments
do not automatically cover newly fetched text versions. The owner has also
delegated the later actual-output review to AI; neither source nor output
judgments are represented as human-authored or independently human-validated.

The candidate must be frozen before its live confirmation pass. Reconcile changed
source items against the reference before reviewing actual outputs, and reassess
answerability when the reviewed source pool changes. Preserve the true AI
provenance of any updated reference and output review. Request isolation now
enforces the shared budget described above; actual complete-request observations
and failure counts remain separate acceptance evidence. Engineering checks do
not infer semantic grades.

The [actual AI confirmation](request-quality-validation.md) is now complete.
Its overall gate failed; timing and cleanup passed. The preserved source-only
reference and separate actual-output review keep uncertainty and acquisition
failures explicit. This result does not approve release.

The subsequent [sequential usefulness study and new twenty-query AI diagnostic](usefulness-research.md)
retained H6 as the best measured development compromise. New source-only
answerability was frozen before output review. Useful selections were 6/20
(1 unknown); unnecessary abstentions were 5/16 (31.25%, bounds 31.25–35.29%).
All twenty full CLI requests and cleanup checks passed, with maximum 41.44 s.
Four confirmed comparison/outcome errors and two uncertain scope cases keep
release unaccepted. Code was not tuned on these new outputs; the next behavior
change would need a separately unused confirmation round.

## Research and remaining work

`scripts/ask_live.py` and `scripts/ask.py` remain research/replay tools with
explicit experimental options. For their older prose draft/review path, pass
`--answer-style draft` explicitly. Their `--answer-model`, `--engine`, CPU BGE
and reranking choices are not supported application options. Frozen 9B scripts
and historical benchmark records are not silently converted to the MVP policy.

Windows/Linux, CUDA, CPU-only Qwen, other model/backend profiles, PMC full text,
a larger measured Medium corpus, ANN infrastructure and a web interface are
outside this MVP. Their existing experiments remain available as research.

Known selection omissions, false abstentions, uncertain source applicability and
unreliable semantic-relation judgments remain limitations. Exact citations do
not resolve missing adult eligibility, broader study populations, inconsistent
source descriptions or whether a placebo arm represents withdrawal of an
existing regimen. The tuned development AI
assessment is not an independent human reference. Final source-bound quality
assessment, disclosed reference coverage and unresolved defects remain release
conditions; changing the interface does not satisfy them. Clean model setup
and dependency/CI checks remain separate release work.

The [final confirmation](final-validation.md) passed 12 operational cases but did
not accept semantic quality for release. AI diagnostics identified concrete
scope mismatches; finalized independent references are still absent. The held-out
outputs have now been observed. Future behavior changes require another untouched
confirmation set. Parent RSS growth over this short series is also disclosed;
long-session retention must be investigated independently of native cleanup.
