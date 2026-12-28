# Study passages

Use `/evidence` or the Study passages section in the exported HTML to
inspect a result alongside the reported study conditions. In the API, read
`result.study_evidence.studies`. It follows `selection.context_pmids` in
order. A broad question may have five [shortlisted articles](evidence-ranking.md).
Only the first three can supply passages. If the prompt or schema check
removes a paper, the application rebuilds the passage list before loading
the model. The shortlist retains that paper and its omission reason.

## Reading a passage

Each study groups the PMID, PubMed link, text version, `has_result` and
`missing_fields`. Each passage corresponds to one complete sentence in the
quote catalog. The `quote_id` identifies this occurrence within this request.
The `citation_id` links to the larger excerpt in `result.evidence`. The
`section`, `section_index`, XML `source_path` and `[char_start, char_end)`
identify the original text within that version. Offsets count Unicode
characters from zero in one normalized section, with the end excluded.
Two identical sentences can have distinct offsets.

The application uses English wording and section headings to label a
sentence as a possible result, study context, qualification or other text.
Each field points to the entire sentence so the reader can see negation,
units, comparison groups and mixed findings together.

| Field | Example of wording that can trigger the label |
| --- | --- |
| `population` | Participants or adults |
| `comparison` | Compared with placebo |
| `measured_outcome` | A symptom score or primary endpoint |
| `direction` | Increased, worsened or did not change |
| `time_frame` | At week 8 |
| `uncertainty` | A confidence interval, p-value or statement of uncertainty |

`missing_fields` lists cues absent from **the selected passages**. The paper
may report them elsewhere. A sentence mentioning eligibility exclusions
has an `exclusion` flag. The other [source exclusions](source-integrity.md)
remain in the search records. `null_language` flags wording about a possible
null or nonsignificant result. A sentence can report different effects for
different endpoints. The flag cannot establish equivalence or label the
whole paper. No direction is converted into a treatment recommendation.

## How passages fit

1. Check each original BGE window against its article and version.
   Scan normalized primary abstract sections. Skip funding, registration
   and explicit background or objective sections.
2. Build candidates from one to three consecutive sentences in a section.
   A sentence can cross overlapping or adjacent windows only if all its
   characters are covered by indexed text. Preserve every contributing
   window ID in the private context. Skip a sentence longer than the
   selector's 532-character limit in full. An uncovered gap stops a passage.
3. Offer each paper a result first. Favor primary and null language, then
   consider a companion such as the study population and comparison.
   Preserve distinct source positions and reject overlapping excerpts.
   Limit the context to two excerpts per article and six overall.
4. Check the actual serialized evidence and its quote-indexed form against
   4,000 tokens each, including metadata. Retry with whole alternatives
   when a passage is too large. The model receives one bounded menu.
   Tags are local metadata and consume no additional prompt tokens.
   Search-only CLI/API jobs use the BGE tokenizer. Generation uses the
   answer tokenizer and [additional input and schema checks](request-reliability.md).

The packet is available before inference. Scope checks or Qwen may reject a
prepared article. Only `answer.claims` describes model-selected quotations.
The [local synthesis](local-synthesis.md) cites result IDs from these claims.
The English sentence splitter can miss abbreviations and unusual casing.
Lexical tags can miss synonyms or confuse wording about study design,
outcomes and prior research. No independent support or causal assessment
is performed.

## Reproduction

Run these commands from the repository root with the development environment.

```sh
python scripts/compare_study_evidence.py
python -m unittest discover -s tests -p "test_study*.py"
python scripts/verify_source_run.py PATH_TO_COMPLETED_JOB
```

The [offline replay](../scripts/compare_study_evidence.py) contains four
fictional cases with fixed rankings, scores, windows and a deterministic
one-character-per-token counter. It covers overlapping windows, repeated
wording, a late null result in a long abstract and incomplete study details.
A target counts once if the catalog contains the exact labeled position
within its PMID and section. The packer never sees the target labels.

| Policy | Result positions | Study context positions | All target positions |
| --- | ---: | ---: | ---: |
| [Day-one baseline](pipeline-baseline.md), first article | 4 / 10 | 3 / 5 | 7 / 15 |
| Previous whole-window policy, three articles | 7 / 10 | 5 / 5 | 12 / 15 |
| Study passages, three articles | 10 / 10 | 5 / 5 | 15 / 15 |

All 17 sentences in the new replay resolve to their original sections.
Two additional sentences fall outside the labeled targets. This comparison
measures coverage on constructed examples. It does not estimate retrieval
precision, scientific correctness or usefulness for real questions.

The job audit separately reads the saved PubMed XML. It verifies
`verified_passages` even for search-only requests and counts answer citations
as `verified_quotations`. The original question and raw job stay local.
