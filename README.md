# MedLens

MedLens searches PubMed for an English biomedical question, ranks papers locally,
and drafts a [cited English summary](docs/local-synthesis.md) from selected
study results. Readers can inspect the original quotations and study context.
Use the [browser workspace](docs/interactive-web.md), interactive terminal
or local HTTP API.

This is a research tool. Source selection can make scientific or scope errors;
results require human review and are not clinical advice. See the
[current assessment](docs/usefulness-research.md).

## Windows preview

Follow the [Windows setup guide](docs/windows-setup.md) for a clean Python
3.11 x64 environment, pinned downloads, the CLI, the loopback API and recovery.
Windows runs BGE on CPU and Qwen through llama.cpp on Vulkan by default.
Choose `--backend cpu` for CPU generation. Search-only needs BGE and PubMed
access and skips Qwen entirely. See the [Windows checks](docs/windows-validation.md)
for measured results and limits.

## macOS prerequisites

- macOS on Apple Silicon and Python 3.11.
- Git and internet access to PubMed and Hugging Face.
- Disk space for the Python environments, BGE and Qwen3.5-4B model weights,
  downloaded papers and caches.

## Installation

These commands are for macOS on Apple Silicon. For Windows, use
[PowerShell setup](docs/windows-setup.md).

```sh
git clone https://github.com/akhmedam/med-lens.git
cd med-lens
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements-macos-arm64.lock
.venv/bin/python -m pip install --no-deps --no-build-isolation -e .
.venv/bin/python -m venv .cache/venvs/mlx
.cache/venvs/mlx/bin/python -m pip install -r requirements-mlx-macos-arm64.lock
.venv/bin/python scripts/prepare_models.py --download --output results/setup-bge.json
.venv/bin/python scripts/prepare_mlx.py --download
```

Both environments are required: the main process runs retrieval and the API;
the isolated MLX process runs Qwen. Preparation downloads pinned assets and checks
their hashes. See [model setup](docs/native-mlx.md) for details and recovery.

## Usage

```sh
.venv/bin/medlens
```

Enter a research question or topic in English. Use `/help`, `/evidence`,
`/export [PATH]` and `/quit`. To run a single search:

```sh
.venv/bin/medlens --limit 10 --question 'Exercise for depression and depressive symptoms in older adults'
```

To preview the [research plan](docs/question-planning.md) offline on Windows, run

```powershell
& .\.venv\Scripts\python.exe -I -m medlens.cli --plan-only --question "What are the top 5 lifestyle habits for improving symptoms of depression?"
```

The preview shows the scope, item limit and [PubMed searches](docs/pubmed-search-plan.md).
Start the browser workspace with `.venv/bin/medlens-api` on macOS
or follow the [Windows steps](docs/windows-setup.md).
Open [MedLens on this device](http://127.0.0.1:8000/). Review the exact
search expressions locally before choosing **Search PubMed**.
See the [CLI guide](docs/interactive-cli.md) and [API contract](docs/local-api.md).

## How it works

1. Extract the question scope locally. Ask for clarification if a subject is missing.
2. Search PubMed once for a focused question. Broad questions usually split the
   default 100 candidates between the topic (70) and evidence reviews (30).
3. Merge duplicate PMIDs and check [publication status and coverage](docs/source-integrity.md).
   If only one search succeeds, MedLens can use its records with a warning.
4. Rank article passages with BGE embeddings and return up to ten papers.
   Retracted articles, articles with an expression of concern and editorial notices
   stay available for inspection outside the answer. Linked corrections carry a warning.
5. [Select evidence](docs/evidence-ranking.md) from up to three articles for a focused
   question or five for an overview or list. See which topics were mentioned and
   which articles supplied excerpts. Inspect [study passages](docs/study-evidence.md)
   with sentence-level source locations, automatic labels and missing details.
6. Qwen3.5-4B on MLX or llama.cpp selects quotations from up to three articles.
   [Citation and scope checks](docs/claim-verification.md) can withhold
   results that miss a requested condition. The same loaded model groups
   the remaining results in a second local call. Readers can inspect each
   quotation and see why a generated finding or summary was withheld.
   Scientific relevance, interpretation and completeness require review.

Unchanged passages reuse cached embeddings. Models, caches, source snapshots and
request outputs stay in local directories excluded from Git.

Code lives in `src/medlens/`, tests in `tests/`, model pins in `configs/`, and
research utilities in `scripts/`. See [CONTRIBUTING.md](CONTRIBUTING.md) for checks,
the [MVP contract](docs/mvp.md) for supported behavior, and the
[development plan](docs/development-plan.md) for remaining work.
