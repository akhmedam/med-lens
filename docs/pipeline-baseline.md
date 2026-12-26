# Retrieval and evidence baseline

Reference revision: [ff8bb3f](https://github.com/akhmedam/med-lens/commit/ff8bb3f7ecadd1fd33318b65ee2b7ac6e1768223)
(`v0.0.1-rc.1`). This baseline separates observable pipeline behavior from
the historical evaluation of the selector. It does not update release acceptance.

The [current evidence selection](evidence-ranking.md) includes a comparison
with this first-paper baseline and an equal-size BGE selection. The steps
below describe the reference revision.

## What must survive a refactor

1. **Retrieve.** A verified encoder produces one query vector. Cosine scores
   cover every window in index order. An article gets its maximum window score.
   Ties retain source window order within an article and candidate order across
   articles. Only the displayed article list is truncated to `top_k`.
2. **Release and assemble.** Release the query encoder before building evidence.
   The baseline `source-findings` policy examines the first ranked article and
   selects at most two passages. The complete window score vector contributes
   to context identity, even when only one article is displayed.
3. **Checkpoint and select.** Persist ranked hits before assembling evidence
   and evidence before invoking a model. Search-only execution skips the answer
   runtime. The current live path still loads the answer tokenizer for a nonempty
   search. An optional research rerank that changes order rebuilds the context
   with the same configuration.
4. **Report.** Preserve completed stages on a later failure. The terminal
   checkpoint includes runtime cleanup when a model was loaded. The public
   response retains exact source locations and keeps execution status separate
   from the answer status.

See [the pipeline](../src/medlens/pipeline.py), [dense retrieval](../src/medlens/retrieval/dense.py)
and [evidence assembly](../src/medlens/generation/context.py). The one-article
limit is retained for offline reproduction. The comparison includes a case
where the first article lacks an abstract.

## Reproduce the offline checks

With the [development dependencies](../CONTRIBUTING.md) installed, run each
command from the repository root. The test data are synthetic. These checks
require neither a network nor model weights.

```sh
python -m unittest discover -s tests -p test_pipeline_stages.py -v
python -m unittest discover -s tests -p test_dense.py -v
python -m unittest discover -s tests -p test_h4b_one_article_pipeline.py -v
```

The ten-article fixture returns ten ranked PMIDs and two excerpts from PMID 1.
For the search-only top-three case the displayed IDs are 1, 2 and 3, the
evidence windows are `1-1` and `1-0`, and the answer runtime is never loaded.
The simulated selector produces a partial answer with a single model call.
Invalid query vectors release the encoder. A context error leaves ranked
articles available. A call-count check covers one matrix product for both
ranking and evidence, down from two at the reference revision.

For before/after comparisons keep the source snapshot, tokenizer, query,
device and model pins fixed. Compare result order, scores, text spans, public
answer fields and checkpoints. Request IDs include implementation hashes and
can change with code edits. Compare timing field names separately from elapsed
seconds. Measure live performance separately from offline behavior.

## Historical quality reference

The [archived H6 study](usefulness-research.md) used AI judgments. Of 20
questions, 12 displayed cards. Six of those selections were useful, five
were judged unhelpful and one was unresolved. Four displayed cases had
confirmed critical scope errors and two had unknown scope. Five of the 16
answerable questions had unnecessary abstentions. These categories overlap.

Recount the original decisions from the [compact record](experiments/usefulness-research.json)
with Python from the repository root.

```python
from collections import Counter
import json
from pathlib import Path

study = json.loads(Path("docs/experiments/usefulness-research.json").read_bytes())
rows = study["confirmation"]["queries"]
shown = [q for q in rows if q["cards"]]
answerable = [q for q in rows if q["source_answerability"] == "yes"]
print(study["judgments_origin"], len(rows), len(shown))
for key in ("useful_selection", "critical_scope_mismatch"):
    print(key, Counter(q[key] for q in shown))
print(sum(q["unnecessary_abstention"] == "yes" for q in answerable), len(answerable))
```

The recorded evaluation head `bb311bf318a906adeb7a4ece2b75fb01b2424c94`
was unavailable in the public history during this review. Recounting the
saved decisions cannot reproduce the original model run or establish how a
new revision performs. Keep these questions for regression and reserve fresh
questions and independent review for a new confirmation round.
