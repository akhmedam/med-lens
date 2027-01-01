# Local research API

The loopback API uses the same local pipeline as the CLI. BGE ranks fresh PubMed
titles and abstracts. Qwen3.5-4B selects quotations and summarizes admitted results.
Submission returns an ID immediately and
clients poll progress and the structured result. One job may run at a time.
The [Apple Silicon MVP](mvp.md) uses `medlens-mvp-source-findings-v7`.
The [Windows preview](windows-local-runtime.md) uses
`medlens-llama-source-findings-v5`. Both use selector
`source-findings-task-scoped-v5-h4a-task-aware-specific-comparison`.

## Start

On Windows follow the [PowerShell setup and API steps](windows-setup.md).
On Apple Silicon follow the [macOS installation](../README.md#installation) and run

```sh
.venv/bin/medlens-api
```

From the checkout, `.venv/bin/python scripts/serve_api.py` is equivalent. The
default address is `http://127.0.0.1:8000`. `--port`, loopback `--host ::1`,
`--root`, `--storage-dir` and `--cache` configure the local service. It starts one
server process without a multiworker/reload option. Public deployment is outside
this MVP.

Startup and health do not load models. Health describes admission, not asset or
scientific readiness: missing dependencies/assets cause an explicit job setup
failure. There is no model, inference-backend or answer-format fallback.

## Submit and poll

```sh
curl -sS http://127.0.0.1:8000/health

curl -sS http://127.0.0.1:8000/v1/requests \
  -H 'Content-Type: application/json' \
  -d '{"question":"How does NLRP3 inflammasome activation contribute to pancreatic beta-cell dysfunction in type 2 diabetes?","limit":10}'

# Replace REQUEST_ID with the returned request_id.
curl -sS http://127.0.0.1:8000/v1/requests/REQUEST_ID
```

POST returns `202 Accepted`, `request_id` and a `Location`/`links.self` polling
URL. Pending jobs have `result: null`. Use `status` and `stage` for progress. Poll
until `succeeded`, `failed` or `interrupted`. Results include ranked `articles`,
selected `evidence`, cited source findings, fresh-search metadata, query
transformations, timings and the unchanged question.

After PubMed retrieval, a running job can also include `search_progress`.
Its `queries` follow the admitted `search_plan.queries` order. Each successful
query reports its own match and return counts. A failed query has only a
status. The number of distinct records can be smaller than the sum of
returned counts when queries overlap.

```json
{
  "fetched_article_count": 7,
  "queries": [
    {"status": "complete", "total_count": 81, "returned_count": 7},
    {"status": "failed"}
  ]
}
```

Missing progress means the counts are unknown. Fast jobs may finish between
polls. The final `result.search` replaces this snapshot when available.
A stopped or timed-out request can retain counts without article records.
Use only the final result for answer text, source identity and citations.

| Endpoint | Behavior |
| --- | --- |
| `GET /` | [English browser workspace](interactive-web.md). Its packaged assets use the same local origin. |
| `GET /health` | `200` for ready/busy; `503` for stopping/unavailable/closed; no model load. |
| `POST /v1/plan` | `200` returns the [local question plan](question-planning.md) with a `search_plan`. Accepts `question` and optional `limit` and `pubmed_query`. No job or PubMed request. |
| `POST /v1/requests` | `202` accepts one job with its `research_plan` and `search_plan`. `409 service_busy` rejects concurrent work without queueing. |
| `GET /v1/requests/{request_id}` | `200` returns current/persisted job; `404` for an unknown or invalid ID. |
| `GET /v1/requests/{request_id}/articles/{pmid}` | `200` returns a saved article. Unknown jobs and PMIDs outside the final answer context return `404`. Unavailable or unverifiable data returns `409`. |
| `POST /v1/requests/{request_id}/cancel` | Send `X-MedLens-Action: cancel`. Returns `202` when signalled, `409` when the request can no longer be cancelled, `404` for an unknown request. |
| `GET /openapi.json` | Machine-readable request and response schemas. |

Inputs are strict: unknown fields and numeric strings are rejected. JSON must
be UTF-8 with unique keys, finite numbers and a maximum size of 256 KiB.

| Field | Default and limits |
| --- | --- |
| `question` | Required, nonempty single-line research question, at most 8000 characters; kept unchanged. English biomedical questions are the supported scope. |
| `pubmed_query` | Optional exact PubMed expression, at most 4000 characters. |
| `limit` | Integer 1–300, default 100 fresh candidates. |
| `top_k` | Integer 1–10, default 10 Dense-ranked articles. |
| `generate` | Boolean, default true. False returns search/evidence without Qwen inference. |
| `answer_style` | Optional constant `source-findings`; omitted means the same policy. `draft` and other values are rejected. |

The server derives the plan from the question. Clients cannot supply a plan or
select a backend. Older jobs return `research_plan: null`. MedLens performs no
automatic translation. An explicit PubMed expression is submitted unchanged
once the question passes the local scope check.

The [search plan](pubmed-search-plan.md) contains `queries` and a shared
`budget`. It is null for a non-ready preview and for jobs predating this
field. After retrieval, `result.search.search_plan` also includes individual
match counts, translations and timing. For multiple queries, read
`fetched_article_count` for the combined window. There is no aggregate
`total_pubmed_matches` or `query_translation` for overlapping searches.

Read [source status and coverage](source-integrity.md) in `result.search`.
Each query reports its one-based `query_index` and execution status. Successful
queries distinguish `limit_reached` from `truncated`. Each entry in `sources`
has a PMID, `occurrences` with original ranks, version identifiers, editorial
flags, eligibility and links for inspection. The ranked `result.articles` list
can be shorter than this inventory.

A job can succeed with `coverage.status` set to `partial`. In that case
`fresh_search_complete` is false and `result.answer.warnings` includes
`incomplete_pubmed_search`. A `linked_correction` warning identifies a corrected
article in the answer context by PMID. Display these warnings with the answer.
Coverage and answer status are independent. Older reports can lack the new fields.

Use [`result.selection`](evidence-ranking.md) to display the shortlist and
topic gaps. Join `candidates` to `result.search.sources` by PMID for the study
design labels, publication date, publication status, editorial flags and
original query ranks. `selected_pmids` preserves selection order. The
`context_pmids` list names articles with excerpts. Each omitted candidate
has an `omission_reason`. Read the claims for the actual citations.
System suggestions carry `topic_origin: suggested` and unknown completeness.
An older report may omit `selection`.

[`result.study_evidence`](study-evidence.md) groups complete sentences by
`context_pmids`. Each study has its own `text_version_id`, `missing_fields`,
`has_result` and `passages`. Resolve a passage using its `section_index`
and half-open character offsets. Labels mark possible wording in that
sentence. These excerpts can survive generation failure. Read
`answer.claims` separately for the quotations actually selected by Qwen.
Historical jobs may omit the entire object.

For `POST /v1/requests`, a detected ambiguity or unsupported request returns
`422 ambiguous_question` or `422 unsupported_question`. Use `error.message`
and `error.details.reason` to prompt for a complete revised question. No job
is created. The preview endpoint returns the same reason in its plan with HTTP 200.

Invalid parameters return `422 invalid_request`, malformed JSON `400`, unsupported
content type `415`, and an oversized body `413`. These failures allocate no job.
An HTTP body that exceeds its ingress budget returns `408 request_timeout`
before admission.
`409` includes `Retry-After`; retry explicitly after the active job ends. A
stopping or unavailable service rejects new work with `503`.

Historical persisted jobs remain readable with their original request metadata,
including earlier draft jobs. Their absent MVP policy remains unknown; read-only
compatibility does not permit new draft requests or relabel old outputs.

## Inspect a saved article

After an answer-mode job finishes, use a PMID from
`result.selection.context_pmids` to read its primary abstract locally.
Both the request and result must enable generation. A search-only job
may also prepare context IDs for ranking and export. The article route
returns `404 unknown_article` for all such jobs, for excluded records and
for papers omitted from the final context. Retrieval and generation never
run on this route. The response has `Cache-Control: no-store`.

```sh
curl -sS http://127.0.0.1:8000/v1/requests/REQUEST_ID/articles/PMID
```

The service checks the dataset checksums, identity, snapshot and text
version against the saved search. The response contains `pmid`,
`text_version_id`, `title`, `doi`, `copyright` and ordered `sections`.
An absent or ambiguous DOI is null. A missing primary abstract has no
sections. Use the job's source records for publication metadata and exclusion
reasons, including when a full abstract is outside the available context.

Each section has a zero-based `index`, optional `label`, XML `source_path`
and original `text`. Citation offsets are half-open Unicode code point
ranges in the parser's whitespace-normalized text. Verify the article,
version, section index, path and exact quote, then map boundaries back
to the original spacing. Searching for the first occurrence of the words
can select the wrong passage. A missing or altered dataset or a pending
job returns `409 article_unavailable`.

## Results and errors

Job `status` tracks execution. `result.status` preserves pipeline status, while
`result.answer.status` describes the source-finding outcome. A successful job may
contain a `partial` quotation display, an insufficient-evidence answer or a
search-only result. A selector validation failure produces a failed job with
`answer_validation_failed`; available articles/evidence remain in `result`.

Read [`result.answer.synthesis`](local-synthesis.md) separately. For a
`partial` summary, map each `quote_ids` entry to `answer.claims[].citations[].quote_id`.
The `unavailable` and `insufficient_evidence` synthesis states preserve
the earlier quotations. The object is absent for search-only requests,
empty selections and older reports.

Read [`answer.verification`](claim-verification.md) for citation status and
excluded result IDs. In a partial synthesis, `summary` can be JSON `null`.
Render the retained `findings` and the reasons in `synthesis.withheld`.
Never promote an excluded study passage from the evidence view into an answer.

An admitted job exceeding the deadline fails with `search_timeout`.
Its answer is `not_completed` unless the worker already saved a verified
quotation selection before synthesis. In that case the job can retain those
`partial` quotations with an unavailable summary. Always show the job error.

Cards retain study context, findings, source titles, citations and applicability
cautions. Nonempty answers remain `partial`; quote identity does not certify
semantic support or completeness. `independent_validation` remains false. The
[known quality limits](biomedical-quality-improvement.md) and independent-human
reference gates are unchanged by successful HTTP execution.

Errors use stable `code`, `message` and `stage`. Expected source/model failures
retain available partial results. Raw exceptions, model prompts/calls, private
provenance and filesystem/runtime paths are excluded from public JSON. Full
`run.json`, source snapshots and diagnostic `report.html` stay local under
`results/api-requests/{request_id}/run/`; HTTP does not serve those files.
`job.json` is the atomic public envelope. Storage and embedding cache roots must
be disjoint.

## Lifetime and shutdown

The request clock starts at HTTP ingress, before body validation and admission.
The 180-second policy allocates 175 seconds to work, three to cleanup and two to
terminal delivery. The supervisor owns a Windows Job Object or POSIX process
group per accepted job, including the pipeline and its local inference child.
At the work deadline it stops the processes and verifies cleanup before
accepting another request.
A pipeline `complete` checkpoint can precede cleanup; health and status remain
available while the parent supervises the job.

Empty/search-only jobs need no Qwen load. Each worker has its own PubMed client
and request limiter; the parent also spaces sequential workers. This is not an
IP-wide coordinator. Unchanged passage vectors persist in the immutable disk
cache, while BGE/Qwen process memory ends with the request. Completed public
result payloads are read from disk on demand.

The public envelope records `timing.terminal_after_cleanup_seconds` and cleanup
confirmation. A separate `delivery_observation` records a completed terminal ASGI
body send; it does not establish remote client receipt or polling delay. Measure
those at the client for complete-request acceptance. See
[request reliability](request-reliability.md) for timing boundaries and limits.

Closing an HTTP connection does not cancel an accepted job. Ctrl+C stops
admission and waits for the current job and runtime cleanup. Uncertain cleanup
or storage failure makes the service unavailable. Completed jobs remain readable
after restart; abrupt termination does not resume unfinished jobs automatically.
Cancellation only signals the active job with that ID. A successful response
includes `cancellation_requested: true`. Continue polling the original ID.
If normal completion won the race, the final record may still be successful.
The service retains the slot through worker cleanup. Separate application
processes do not coordinate admission.

The page uses relative same-origin requests. Browser requests with a foreign
origin are rejected. The cancellation action requires an explicit header.
The page does not load external scripts, fonts or styles. This service is
for one trusted local user and provides no account or tenant separation.

## Historical API integration evidence

The original API record predates the unified source-findings-only public policy.
Its counts and timings are historical integration evidence, not the current final
validation result. The [machine-readable integration record](experiments/local-api.json) binds the code and raw runs. The main suite passed 512 tests with nine optional native-grammar skips, 521 total; 49 API checks cover strict inputs, projection, job persistence, busy behavior, failures, memory history and shutdown through the HTTP lifespan.

A real HTTP request fetched ten fresh PubMed records and completed with Qwen4B/MLX in **18.74 seconds** of pipeline time, with three visible source findings and an explicit partial/unverified answer status. POST acceptance took about 6 ms. A simultaneous request received `409`, and health remained responsive. The native model PID was observed during execution and reaped before completion. A second fresh search-only request completed in **2.42 seconds** without loading Qwen; both requests reused all 14 unchanged passage inputs.

These are two warm-cache smoke requests, not a latency SLA or an answer-quality score. The first smoke controller incorrectly counted Python's persistent resource-tracker helper as a model leak; that harness check was corrected to identify the native MLX worker specifically, and both attempts were retained. Normal server shutdown exited cleanly. Raw artifacts remain local in `results/api-smoke-20261113-v3`.

A fresh API-only virtual environment also passed the locked install and console entry-point check. It imported the HTTP/core API and served health without numpy, torch, transformers or MLX. A job failed explicitly at setup with no model load or network access, and the service remained available afterward. This verifies API bootstrap and the missing-dependency error path; it is not the later full model clean-install release check.
