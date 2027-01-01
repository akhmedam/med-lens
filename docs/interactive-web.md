# MedLens browser workspace

Start the local service in a prepared checkout. See the [Windows setup](windows-setup.md)
or [macOS instructions](../README.md#installation) for the environment and local assets.

| System | Command from the checkout |
| --- | --- |
| Windows PowerShell | `& .\.venv\Scripts\python.exe -I scripts/serve_api.py --root .` |
| macOS | `.venv/bin/medlens-api --root .` |

Open [http://127.0.0.1:8000/](http://127.0.0.1:8000/) on the same computer.
The existing FastAPI process serves the whole page. The interface requires
JavaScript and uses packaged files without a frontend build or hosted dependencies.
The service indicator reports whether the API can accept a request.
It does not test the installed models.

## Ask a question

1. Enter a public English biomedical question or choose an example.
   Leave out identifying or personal details. Line breaks are folded into
   spaces so the displayed question uses the API's single-line format.
2. Choose a combined limit of 10, 30 or 100 articles. The default is 100.
   A smaller limit can help on slower computers and reduces the evidence
   available. **Sources only** skips Qwen. Both modes use local BGE.
3. Choose **Review search plan** or press Ctrl+Enter (Command+Enter on Mac).
   Preview stays local. If clarification is needed, edit the question.
   Check the exact terms, including any wording taken directly from the
   question, and the limit for each query. Changing the question or limit
   invalidates the plan.
4. Choose **Search PubMed**. Only this action starts retrieval. MedLens
   sends the displayed search expressions and requests article records
   by ID from PubMed. Ranking, model inference and answer checks stay
   on this device. The [API](local-api.md) stores questions, retrieved
   records, results and private diagnostics locally.
5. Follow the stage indicator. Use the arrow keys, Home and End within
   the tabs. **Answer** shows the available findings, limitations and
   any reasons for withholding text. Select a citation to inspect its
   exact passage in the saved abstract. **Sources** lists up to ten ranked articles first.
   Expand the additional records section to inspect other retrieved papers.
   Opening a PubMed link visits the external record in a new tab.

This is a research tool. [Automated checks](claim-verification.md) can miss
scientific errors. An exact quotation may still be irrelevant to a question.

## Read the results

- **Search plan** follows the latest stage reported by the service. The
  timer measures elapsed time from submission in this tab. The server
  enforces the deadline and reports the final duration after cleanup.
  Query counts appear after retrieval. Each query has its own total, so a
  paper in both searches counts once in the retrieved total. Check the
  search date in UTC and any failed or capped searches before drawing conclusions.
- **Answer** puts the partial summary above findings grouped by theme.
  A request for five themes might yield two. They are unranked.
  **Results vary** flags mixed signals, opposite directions, or a null
  result alongside another signal in the same theme. Read both findings
  and compare populations and outcomes before interpreting the difference.
- **Citations** use the order in which the answer mentions articles.
  For instance, [1a] and [1b] lead to different passages of article [1].
  Repeated citations point to the same excerpt. Press Enter or Space on a
  citation, then **Back to answer** or Escape to return to the exact button.
  The panel opens on the selected passage. **Article details** takes you to
  the title, publication status, study design, DOI and study context when
  available. **Quotation** returns to the highlight. Missing fields apply
  to the selected passages and may appear elsewhere in the paper.
- **Sources** shows a record card and PubMed link for each retrieved article.
  In **Answer + sources**, only papers in the final model context have
  expandable passages and a **View abstract** button. This button opens
  the abstract without highlighting a finding. The original quotation IDs
  let you compare passages with exported reports. Other papers, including
  papers left out for space, retain their cards and any exclusion warnings.
  **Sources only** always shows cards and links without local abstracts.
- **Limitations** explain missing information and withheld findings.
  A failed summary may leave only exact quotations. If the browser cannot
  match a citation to a passage in the answer data, it withholds
  the generated text. Missing titles and dates are never inferred.

## What the highlight means

The **Generated** label identifies the model's prose. The highlight is the
original wording of a quotation in the primary PubMed abstract saved during
that search. The panel preserves the original section order and spacing.
MedLens checks the saved version, section and character range before marking
one occurrence. It leaves the text unmarked if the range cannot be verified.
An exact match establishes the wording only.

Opening this panel uses local files. A paper can have no primary abstract,
or the saved dataset can be unavailable. The PubMed link opens the current
external record, which may have changed since retrieval.

## When a search cannot finish

- **Clarification** leaves the question editable and submits no search.
- **Busy** means a different job owns the service. Retry explicitly once
  that job finishes. The page never adopts or stops another job.
- **Cancel search** signals the current request and waits for the final
  status. Leaving the page or closing a tab does not cancel the job.
  Reloading the page starts a fresh workspace.
- **Reconnect** checks the same request ID after a polling error. If
  submission itself loses its reply, a job may have started. Check the
  service before submitting again.
- **Failed or timed out** means execution failed. Review any retained
  articles or quotations. If Qwen is unavailable, try **Sources only**.
  The deadline covers the entire job, including local model startup.
  **Review plan to retry** starts a local preview. Only **Search PubMed**
  submits another request. A smaller article limit can help after a timeout.
- **No matches** means the search returned zero records. Try broader terms.
- **Insufficient evidence** means execution succeeded but the excerpts
  could not support an answer. Inspect Sources or refine the question.

## Developer checks

Run the offline HTTP tests and the browser state tests from the development
environment with Python 3.11 and Node 22 or newer.

```sh
python -m unittest discover -s tests -p "test_web.py" -v
node --test tests/web_client.test.mjs
```

The HTTP fixtures exercise admission, job-specific cancellation, cleanup
and a scripted answer with article passages. The JavaScript tests simulate
late replies, connectivity loss and mixed job and answer states. They use
Node's built-in test runner. No live PubMed calls or model downloads are
required for these tests.
