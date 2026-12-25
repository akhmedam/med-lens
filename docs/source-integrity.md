# PubMed source status and coverage

MedLens checks the records returned for this search. It does not make extra
requests for linked notices, infer status from titles or verify whether a
correction changes a finding. Missing or delayed metadata can leave a problem
undetected. Inspect the linked PubMed records before relying on a finding.

## Which records can support an answer?

MedLens reads publication types and the direction of
[CommentsCorrections links](https://dtd.nlm.nih.gov/ncbi/pubmed/doc/out/230101/el-CommentsCorrections.html)
using the [NLM description of linked citations](https://www.nlm.nih.gov/bsd/policy/errata.html).
The eligibility choices below are MedLens policy.

| Record | Treatment |
| --- | --- |
| Retracted article or retraction notice | Exclude both. Keep labeled links to each known PMID. |
| Article with an expression of concern or its notice | Exclude both pending review. |
| Article with a linked correction | Allow with a warning when included in the answer context. Inspect the correction separately. |
| Correction notice | Exclude the notice and retain its link. |
| Republished article | Evaluate its own PMID and flags. A retracted original remains excluded. |
| Missing or empty primary abstract | Keep the record for inspection. Title matches can appear in search-only results. |

For example, `RetractionIn` on an article points to a notice. `RetractionOf`
on the notice points to the original. Either direction suffices when both
PMIDs occur in the downloaded set, even across fetch batches. A relation with
no target PMID can still flag the record containing it. Any exclusion takes
precedence over a correction warning.

Eligibility is applied before assembling model context. When an excluded hit
would occupy a top slot, the next eligible hit can take it. The original
dense position remains in `dense_rank` when filtering is applied. Eligibility
does not measure relevance or establish scientific support.

## Reading search coverage

The [public result](local-api.md) lists one row per downloaded PMID under
`result.search.sources`. Every occurrence has a one-based `query_index`
pointing to the exact term in `search.search_plan.queries`, a one-based
PubMed `rank` and the fetched `source_version_id`. A PMID at ranks 2 and 1
in two searches has two occurrences, one XML record and one place in the
candidate set. Each query retains its own count and translation.

The version includes the text identity, PMID version, revision date,
publication status, publication types, flags and recognized relationships.
A change in editorial status can therefore change the record version while
unchanged passage vectors remain reusable. This fingerprint describes the
observed metadata. It is local to MedLens. Historical datasets created before
link extraction need to be rebuilt from their XML to include those links.

- `complete` means the planned searches and article downloads succeeded.
  A query with `limit_reached` filled its allocation. Only `truncated` means
  PubMed reported additional matches outside that window.
- `partial` means one query failed and the other returned IDs whose full
  article batches passed validation. A warning accompanies any answer.
  A failed query has no fabricated zero count. The other query keeps its
  original allocation and the [shared deadline](pubmed-search-plan.md).
- `failed` means retrieval could not supply a usable snapshot. Examples
  include two failed queries, one failure with no hits from the other query,
  an outstanding server cooldown or missing records in EFetch.
- `pending` precedes a retrieval outcome. A later model failure can leave
  completed retrieval metadata available for inspection.

Coverage reports counts of failed, limited and truncated queries, duplicate
hits, eligible and excluded records, and unavailable abstracts. These counts
describe the bounded sample. A ranked question still uses the existing
quotation selector and does not guarantee a complete list of findings.

## Offline verification

Run the following with the development dependencies and `tests` on
`PYTHONPATH`.

```text
python -m unittest test_source_integrity test_bounded_snapshots test_live test_api_contract
```

These fixtures use synthetic XML and local test doubles. They cover overlap,
unchanged text after retraction, one-sided notice links, missing abstracts,
partial retrieval, inspection links, and private diagnostic filtering.
`load_snapshot` and `build_dataset` require `allow_partial=True` to replay
schema 3. Saved successful responses and every fetched batch are verified.
A failed transport has no response bytes to replay.
