# Inspect a question before searching

The planner reads one English biomedical question. It runs locally with the
Python standard library. The preview creates no job, contacts no data source
and loads no model. On Windows, use the interpreter from [setup](windows-setup.md).

```powershell
$question = 'What are the top 5 lifestyle habits for improving symptoms of depression?'
& .\.venv\Scripts\python.exe -I -m medlens.cli --plan-only --question $question
```

With the [local API](local-api.md) running, the same preview is available over
loopback. Send only the question.

```powershell
$body = @{question = $question} | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/v1/plan -ContentType application/json -Body $body
```

## How to read the plan

The CLI prints a JSON object. Selected fields for the example above are shown below.

```json
{
  "intent": "ranked_list",
  "status": "ready",
  "topic": {"text": "lifestyle habits", "char_start": 19, "char_end": 35},
  "outcome": {"text": "symptoms of depression", "char_start": 50, "char_end": 72},
  "population": null,
  "comparison": null,
  "constraints": [],
  "requested_count": 5,
  "count_policy": "upper_bound"
}
```

- Schema version 1 includes the verbatim `question`. Each extracted span uses
  zero-based Unicode code point offsets with an exclusive end. In Python,
  `question[char_start:char_end]` gives the exact text. Missing fields are null.
- `focused` covers specific relationships or comparisons. `overview` covers
  broader topics and unranked lists. `ranked_list` records a request for ordering.
  The user can request a ranking without specifying a count.
- A requested count is a ceiling. Fewer supported items, including zero, are
  acceptable. The number never sets the PubMed candidate limit, article top-k
  or a required number of findings.
- The planner records explicit cues for age, follow-up, dates, doses, study
  design, exclusion and negation. For example, in
  `Does metformin not reduce HbA1c in adults over 65 after 12 weeks?` the cues
  are `not`, `over 65` and `after 12 weeks`. Quoted phrases are kept intact.

## Clarification and scope

| Input | Result | Next step |
| --- | --- | --- |
| `Is it effective for depression?` | `ambiguous`, `missing_subject` | Name the intervention, for example `Is exercise effective for depression?` |
| `Top 3–5 habits for improving sleep` | `ambiguous`, `unclear_count` | Give one maximum or omit the number. |
| `Should I take aspirin?` | `unsupported`, `personal_decision` | Ask a population-level research question. |
| `What is known about neuroinflammation?` | `ready` | Submit the question to start a search. |

Non-ready plans include a `reason` and a short `message`. The interactive CLI
prompts again. One-shot callers and HTTP clients must submit the complete
revised question. The checks apply in search-only mode and with a PubMed
override. Missing optional details alone do not trigger clarification.

The rules recognize common English phrasing. They can miss ambiguity or
misassign complex modifiers. They do not reliably detect all languages,
personal requests or unrelated topics. Inspect the spans and rephrase a
question if needed. No automatic translation or clinical inference is involved.

## From preview to search

Accepted jobs save the server-derived `research_plan`. The private live report
includes `live.research_plan` alongside `live.query_plan`, which records the
actual PubMed expression and lexical transformations. The local HTML report
includes an expandable research plan. Earlier jobs retain their original data.

Only preview is entirely offline. Starting a live search sends the search
expression to PubMed. The current single-query system may keep presentation
words or omit a follow-up phrase in that expression. Explicit PubMed overrides
remain verbatim. Planning a ranked list does not yet produce a ranked synthesis.
The current answer pipeline still selects quotations subject to its existing
evidence checks and limitations.
