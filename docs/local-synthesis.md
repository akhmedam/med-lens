# Local answer synthesis

A focused question asks for a direct, concise answer. An overview asks for
themes. A list sets an upper bound on the number of themes. The application
never pads a list or infers an effectiveness ranking from search order.

## Two stages on one local runtime

1. The [quotation selector](request-reliability.md) checks the source
   context and asks Qwen3.5-4B to select result sentences and study setup.
   Scope exclusions apply before synthesis. Empty, excluded or invalid
   selections stop here. Search-only requests skip both calls.
2. The worker saves the admitted quotations. The [synthesis prompt](../src/medlens/generation/synthesis.py)
   contains the English question, intent, topic limit and accepted results
   keyed by quote ID. Each result carries its exact wording, PMID, selected
   setup when present, study design labels, caution codes and a possible
   null-result flag. The second call uses the same loaded model. No raw
   search responses, omitted articles or prior conversation enter the prompt.

Each call has a separate 6,500-token input ceiling and a 768-token output
ceiling. Both share the original work deadline. If the second prompt does
not fit, MedLens keeps the original selection without dropping another article
or retrying. The Qwen tokenizer and grammar checks apply before generation.
There is no remote language model or extra PubMed search for synthesis.

## Reading the result

`result.answer.claims` retains **verbatim quotations**. The optional
`result.answer.synthesis` contains **generated prose**. Keep the two separate
when displaying or auditing an answer. Nonempty summaries remain partial.

| Synthesis field | Meaning |
| --- | --- |
| `status` | `partial`, `insufficient_evidence` or `unavailable` |
| `intent` | `focused`, `overview` or `ranked_list` |
| `summary` | A short English `text` and its `quote_ids`, or JSON `null` if withheld |
| `withheld` | Excluded finding or summary references with fixed reason codes |
| `findings` | Up to six individually cited observations with `topic`, `text`, `kind`, `signal` and `quote_ids` |
| `kind` | `association`, `intervention` or `other` |
| `signal` | `higher`, `lower`, `null`, `mixed`, `uncertain` or `reported`. Direction concerns the measured outcome. |
| `requested_count`, `topic_count` | Requested maximum when specified and number of distinct returned themes |
| `limitations` | Ordered [limitation codes](../src/medlens/synthesis_contract.py), including gaps in search or topic coverage |
| `reason` | Stable explanation if no summary was published |

Resolve each ID against `answer.claims[].citations[].quote_id`. The citation
supplies the PMID, version, section and exact character positions. Study setup
helps interpret a finding but cannot serve as its sole citation. The summary
must cite results used by the findings. The model must cite every admitted
result, including null results. After validation, a result can appear only
in the exclusion log and source quotations. A single article can have multiple
observations. The program groups matching topic labels, ignoring case and
extra spaces, and keeps each observation's own evidence. The model chooses
the labels, so equivalent wording may still split a theme.

For example, the fictional list replay asks for five themes. Two trials
report different score changes for one activity. A third paper reports an
association for a second activity. The answer displays two unranked themes
and three cited observations. It explains the shortfall and flags the
different results without claiming that the studies are directly comparable.

## Failure behavior and limits

A valid empty synthesis returns `insufficient_evidence`. Malformed output,
missing or fabricated citations, a budget error or a model
failure can produce `unavailable`. The CLI and HTML explain the fallback and
keep the source cards. A rejected draft stays out of the public result.
A worker crash or hard timeout remains a failed job. After confirmed cleanup,
the supervisor can recover the quotations from the request-bound checkpoint.
Cancellation still interrupts the request. The deadline and cleanup rules
are unchanged.

After the [output contract](../src/medlens/synthesis_contract.py) passes,
[claim checks](claim-verification.md) can withhold an individual observation
and the overall summary. The remaining observations retain their own links.
These checks cannot
establish that a paraphrase preserves scientific meaning. A valid citation
can still accompany a wrong population, endpoint or interpretation. Neither
the generated answer nor the model's labels have independent validation.
The historical selector measurements do not measure synthesis quality.

## Offline checks

With the development environment installed, run the following from the
repository root.

```sh
python -m unittest discover -s tests -p "test*synthesis.py" -v
python scripts/verify_source_run.py PATH_TO_COMPLETED_JOB
```

[Contract tests](../tests/test_synthesis.py) exercise the grammar and strict
parser. [Integration tests](../tests/test_live_synthesis.py) use fictional
XML and scripted model replies for focused, overview and list questions.
They check the displayed citations, original source positions, one model
load, failure handling and HTML links. The job audit counts findings with
verified references separately from exact quotations. Native model quality
and timing require separate runs with the selected backend.
