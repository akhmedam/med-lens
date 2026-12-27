# Evidence selection

The live CLI and API preserve the BGE results and select a smaller set for
evidence assembly. The limit is **three papers for focused questions** and
**five for overviews or lists**. A request for five items never requires five
claims or one paper per item. These limits apply within the requested
`top_k` window of up to ten papers.

## How to read the result

- `articles` retains BGE order. `dense_rank` preserves the original position
  when a [source check](source-integrity.md) removes a higher-ranked paper.
  Each PMID in `search.sources` links back to the original PubMed query
  ranks and source version. Articles excluded before selection keep their
  editorial flags and reasons for inspection.
- `selection.selected_pmids` is the proposed reading order. Its
  `candidates` record each similarity score, original rank, matching fields,
  decision reason and selection rank when chosen.
- `selection.context_pmids` records which articles supplied excerpts.
  `omitted_pmids` identifies selected articles without excerpts. Check
  `omission_reason` on each candidate. Only citations under `answer.claims`
  establish that a passage actually appeared in an answer.
- Reported study designs are recognized PubMed publication type labels.
  The publication date retains the journal issue's precision. An electronic
  publication or book date can supply a fallback. The record identifies the
  chosen date field. Missing metadata stays unknown. Editorial flags and
  publication status describe different properties.

## Topic coverage and ranking

The policy `bge-topic-coverage-v1` uses only the existing records, question
plan and BGE scores. There is no additional PubMed search or LLM call for
ranking. Neither study dates, study designs nor the direction of a result
change similarity scores.

For named comparisons, coordinated topics and coordinated outcomes, MedLens
looks for normalized phrases in titles, abstract sections, keywords and major
MeSH headings. It preserves quoted phrases and skips partial word matches.
A focused question can have a single named topic. `mentions_found` means
all planned terms occurred somewhere in the shortlist. `insufficient`
indicates missing terms or no selected sources. These checks cannot identify
every synonym or distinguish all word senses. They measure mentions in papers,
not support for an answer.

For a broad request without named subtopics, MedLens suggests short phrases
from the titles, keywords and major MeSH headings of eligible records. A term
can label a population, study method or outcome. The suggestions do not
establish which interventions work. The report shows the number of selected
PMIDs per keyword, including terms that occur in one paper. Repeated mentions
within one paper count once. Counts are sorted in descending order with
first occurrence breaking ties. Completeness stays `unknown`.

1. Retain the strongest eligible BGE match and restrict the pool to papers
   within **0.10** cosine units of it. Exact score ties can favor more topic
   matches. The original dense rank breaks any remaining tie.
2. On each later choice, consider candidates within **0.05** of the
   strongest remaining candidate. Prefer more uncovered named topics.
   For suggested keywords, a new label present in several pool articles
   takes precedence over a new unique label. Longer keyword lists receive
   no extra weight. With equal coverage, use BGE score then original rank.
3. Stop at the source limit or when the pool runs out. The two margins are
   initial engineering choices. Neither has been calibrated on independent
   clinical judgments. Cosine similarity is not a probability of benefit.

## Fitting the quotation selector

The [study passage policy](study-evidence.md) visits each contributing
article before choosing companion excerpts. The selector accepts up to
three articles, six whole excerpts, two
excerpts per article and 4,000 evidence tokens. The full prompt must fit
6,500 tokens, and the decoding schema must fit the engine's byte and
structure limits. Before loading Qwen, the live pipeline drops the last
contributing article and rebuilds the context if either limit is exceeded.
It never clips a quote or retries invalid model output. In search-only mode
the application builds excerpts and skips model-specific decoding checks.

| Omission reason | What happened |
| --- | --- |
| `article_limit` | The article was beyond the selector's three slots. |
| `no_excerpt` | No complete, eligible excerpt fit the remaining budget. |
| `input_limit` | The complete prompt exceeded its token limit. |
| `schema_limit` | The allowed quotation choices exceeded a decoding limit. |

If all articles are dropped for budget reasons, the answer reports
`context-budget-exhausted` with no model call. The original ranking and
shortlist remain available. Historical offline runs without a research
plan still use the [first-paper baseline](pipeline-baseline.md).

## Reproducible comparison

With the development environment installed, run the following from the
repository root.

```text
python scripts/compare_evidence_selection.py
python -m unittest discover -s tests -p "test_*selection.py"
python -m unittest discover -s tests -p "test_evidence_ranking.py"
```

All three methods see the same [four fictional cases](../benchmarks/evidence-selection-v1.json).
Each row gives a PMID, simulated cosine score, title, abstract and the
topic labels used for scoring. The ranker never receives the evaluation
labels. The single-paper baseline already skips missing abstracts. The
equal-size control takes as many eligible papers in BGE order as the new
policy selected for that case.

| Selection | Labeled topics covered | Relevant papers selected |
| --- | ---: | ---: |
| First eligible paper | 4 / 11 | 4 / 4 |
| Equal-size BGE order | 6 / 11 | 12 / 14 |
| BGE with topic coverage | 9 / 11 | 12 / 14 |

Coverage counts distinct labeled topics per question, summed across cases.
Precision divides relevant selections by all selections. The fixtures
exercise ties, redundant topics, missing abstracts, an informative null
result, an ambiguous word and a weak match. For example, a paper about a
light suitcase matches the word “light” and earns no relevance credit.
The comparison illustrates behavior on constructed inputs. A larger
independently judged evaluation is still needed before release.
