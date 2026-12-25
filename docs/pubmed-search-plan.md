# How MedLens searches PubMed

Inspect the searches before sending anything to PubMed. On Windows, run this
from the repository with the [prepared interpreter](windows-setup.md).

```powershell
$question = 'What are the top 5 lifestyle habits for improving symptoms of depression?'
& .\.venv\Scripts\python.exe -I -m medlens.cli --plan-only --limit 10 --question $question
```

The [question plan](question-planning.md) records the requested list length.
The [API](local-api.md) and CLI use the same local planner. Neither preview
nor query construction calls a language model. Only a live job contacts PubMed.

## Search expressions

| Purpose | ESearch term for this question | Candidate slots |
| --- | --- | ---: |
| Topic | `lifestyle habits symptoms of depression` | 7 |
| Systematic reviews and meta-analyses | `(lifestyle habits symptoms of depression) AND (systematic[sb] OR meta-analysis[pt])` | 3 |

The additional search uses the [PubMed systematic review filter and publication
types](https://pubmed.ncbi.nlm.nih.gov/help/#article-type). It can surface
reviews that do not appear in the first few topic results. The windows can
overlap. The filter alone does not establish study quality or relevance.

- A focused question uses one expression. Providing `pubmed_query` takes
  precedence and submits one exact expression, including whitespace. A manual
  query cannot bypass a clarification request.
- Overviews and ranked lists use the original content spans. Recognized
  presentation instructions, such as a top-five request, stay out of the
  generated expressions. If the topic already specifies a recognized study
  design, MedLens avoids applying a second, possibly conflicting filter.
- Each query records its purpose, exact term, allocation and constraints.
  `preserved_constraints` means the wording occurs in the expression.
  `local_only_constraints` includes cues omitted from that search, such as a
  follow-up duration. Both remain in the original question for local ranking
  and evidence review. A literal match does not enforce a clinical constraint.
  Inspect PubMed's returned `query_translation` for how the expression was mapped.
- Non-ready questions have a null `search_plan`. A user can submit a complete
  revised question. There is no automatic follow-up request.

## One budget across all searches

The default candidate limit is 100 across the job. The review window gets
30% rounded to the nearest integer, with ties rounded up and at least one slot
when the limit permits. The remaining slots go to the topic. A limit of one
runs only the primary search. The requested item count and ranking depth
never increase the candidate limit.

The job makes at most two sequential ESearch requests. It fetches each PMID
once, in first-seen order, in batches of at most 200. It does not refill slots
lost to overlap or sparse results. At the maximum limit of 300, there are at
most two EFetch requests. The HTTP attempt ceiling includes retries and is
three times the planned number of searches plus fetch batches combined.

The [180-second deadline](request-reliability.md) starts at ingress. Work has
175 seconds, cleanup has three and delivery has two. Network calls, retry
delays and rate limiting use the same remaining work allowance. The supervisor
enforces the complete job deadline. The live search report records remaining
work time before and after retrieval and the HTTP attempts on success.

## Replay and limitations

Single searches retain snapshot schema 1. Schema 2 stores two raw search
responses and their individual order, limits, counts and translations, followed
by the shared XML batches. Offline validation reconstructs each window from its
own bytes before checking the combined candidate order and downloaded records.
The overall match count is unknown for two searches. Only the fetched window
has an exact combined count.

When only one search succeeds and supplies usable records, live retrieval can
continue with [partial coverage](source-integrity.md) and an explicit warning.
Schema 3 records the failed query in its original position. Its snapshot
requires explicit opt-in for offline replay. Both the shared budget and server
cooldowns still apply. Incomplete or invalid article batches fail the request.
