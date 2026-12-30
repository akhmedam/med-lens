# Citation and claim checks

MedLens applies local rules before and after the [second Qwen call](local-synthesis.md).
They use the existing evidence and add no model calls or network requests.
The application records `citation-and-scope-v1` in the job policy.
The historical research selector and its evaluation protocol remain unchanged.

## What readers see

| Situation | Answer | Source access |
| --- | --- | --- |
| A selected citation fails identity checks | No selected claims or generated prose | Original search evidence |
| A selected result misses an explicit condition | That result stays out of the synthesis prompt and answer | Open `/evidence` |
| No eligible results remain | `insufficient_evidence`, no synthesis call | Open `/evidence` |
| The model supplies malformed JSON, unknown IDs, setup IDs or incomplete citations | All generated prose withheld | Eligible exact quotations |
| An individual observation fails a wording check | Remaining observations with links, no overall summary | Eligible exact quotations, including those behind the withheld observation |
| Only the overall summary fails | All retained observations with links | Eligible exact quotations |
| Every observation fails | `synthesis.status` is `insufficient_evidence` | Eligible exact quotations remain in the partial answer |

Example with fictional scores. A draft describes a two-point fall as a
99-point fall. Another trial reports no change. MedLens withholds the
invented number and the overall summary. Readers see the second finding,
both original results and the reason `quantity`. If the draft instead uses
a fabricated quote ID, MedLens suppresses all generated text.

## What is checked

Before asking Qwen to select quotations, MedLens leaves study setup in
the evidence catalog and excludes its IDs from the available findings.
This includes sentences about the number of trials included in a review,
even when they appear in the Results section. Eligible setup IDs can still
describe the study population or comparison. If a model returns a setup ID
as a finding anyway, MedLens rejects the selection.

1. **Citation identity.** Before the quotation checkpoint, rebuild the
   study passages from the normalized abstracts, indexed windows and
   sentence boundaries. Resolve every ID and match the PMID, version,
   section, XML path, window, offsets and exact text. Reconstruct the
   displayed text in citation order. A result cannot cite setup alone.
2. **Question scope.** Compare recognized population, age, intervention
   or exposure, comparison, endpoint and timing against each selected
   result and its own setup. Require the outcome and requested time in
   the result itself. A reported contrast takes precedence over the list
   of arms. Preserve the earlier guard against dropping a required primary
   null result while showing a positive secondary result.
3. **Draft structure.** Check the complete model response before filtering
   individual findings. Every admitted result must be cited in the draft.
   Each summary reference must point to a cited result. The model cannot
   supply exclusions or a null summary to bypass these rules.
4. **Generated wording.** Check topic and text against their own citations.
   Compare terms, age, timing, quantities, reference arms, direction,
   uncertainty, null language and observational design. Check summaries
   for reassigned observations and omitted conflicts within a theme.
   Recompute visible theme counts after filtering.

## API and replay

`answer.verification.citation_status` is `exact`, `invalid` or `not_checked`.
This status concerns quotation identity. The separate `excluded` list
contains `pmid`, `quote_id` and `reasons`. The [public reason list](../src/medlens/verification.py)
uses fixed messages. `answer.synthesis.withheld` contains `stage`, `quote_ids`
and `reasons`. A partial synthesis can have `summary: null`.
The original evidence remains in `result.study_evidence` and `result.evidence`.
Private diagnostic files can contain raw model responses.

Run the paired fictional checks offline from a development checkout.

```sh
python -m unittest discover -s tests -p "test_claim*.py" -v
python scripts/verify_source_run.py PATH_TO_COMPLETED_JOB
```

The job audit checks source identity and citation coverage. To replay the
[four documented scope errors](usefulness-research.md), supply a local
PubMed EFetch XML response or explicitly request those four public PMIDs.

```sh
python scripts/check_claim_regressions.py --xml PATH_TO_EFETCH_XML
python scripts/check_claim_regressions.py --fetch
```

| Archived question | PMID | Required exclusion |
| --- | --- | --- |
| v2c03 | [40819648](https://pubmed.ncbi.nlm.nih.gov/40819648/) | Direct comparison of the two iron schedules missing |
| v2c05 | [28456509](https://pubmed.ncbi.nlm.nih.gov/28456509/) | Adverse events substituted for death from bleeding |
| v2c14 | [35412005](https://pubmed.ncbi.nlm.nih.gov/35412005/) | Replacement surgery substituted for incident disease |
| v2c17 | [20844148](https://pubmed.ncbi.nlm.nih.gov/20844148/) | A different accumulation endpoint |

The script checks normalized text versions against the archive and stops
on drift. It uses representative sentences identified from the recorded
rationales. The original model responses are absent from this checkout.
Five result sentences across four articles exercise known failure modes.
These cases provide no estimate of accuracy on new questions.

## Limits

These English rules recognize a limited set of forms and paraphrases. A
result about a score can be withheld when the question explicitly asks
about symptoms. Unfamiliar synonyms, implicit study arms and split
sentences can cause false exclusions. Shared words can still hide a
different endpoint, subgroup, causal claim or reference group. Model
topic labels may split related observations. Neither citation identity
nor these rules establish scientific support or completeness.
`semantic_support_verified` and `independent_validation` remain false.
Readers must check the linked papers before interpreting the answer.
