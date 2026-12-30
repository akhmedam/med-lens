# Clean Windows setup

This preview targets Windows x64, CPython 3.11 x64 and a local Vulkan GPU.
BGE runs on CPU. CPU generation and search-only are explicit options.
Use the [Apple Silicon instructions](../README.md#macos-prerequisites) on macOS.

Allow room for Python wheels, model files, a download in progress and the
request cache. The GGUF alone is 3,032,091,584 bytes. Installation needs
access to PyPI, Hugging Face and GitHub. Live questions contact PubMed.
Use public research questions and keep private health details out of queries.
Inference runs locally.

## 1. Prepare a clean Python environment

Open PowerShell in the directory where you want the checkout. The commands assume an existing
Python 3.11 x64 installation with the Windows Python launcher. They require
no PowerShell activation script or machine-wide package installation.

```powershell
git clone https://github.com/akhmedam/med-lens.git
Set-Location med-lens
$root = (Get-Location).Path
py -3.11 -m venv .venv
$python = Join-Path $root '.venv\Scripts\python.exe'
```

If you already have the checkout, open it and start at `$root`. Use a fresh directory
for the environment. Alternatively, point `$python` at a dedicated clean
CPython 3.11 x64 interpreter that contains pip. The [measured run](windows-validation.md)
used that option. Run each step separately and stop on any error.

```powershell
& $python -I -c "import struct,sys; print(sys.executable,sys.version); assert sys.version_info[:2]==(3,11) and struct.calcsize('P')==8"
& $python -I -m pip install --only-binary=:all: --require-hashes -r requirements-windows-x64.lock
& $python -I -m pip install --no-deps --no-build-isolation --no-index .
& $python -I -m pip check
& $python -I -m medlens.cli --help
```

The [lock](../requirements-windows-x64.lock) includes build dependencies and
one SHA-256 per wheel. A package version or architecture mismatch must be
resolved before using the environment. Reinstall the local package after
updating the checkout. The commands below explicitly pass the asset root so
the installed wheel can be used outside a source checkout.

## 2. Prepare and verify the assets

```powershell
& $python -I scripts/prepare_windows_runtime.py --root $root --download
& $python -I scripts/prepare_windows_runtime.py --root $root
```

The first invocation can download missing public files. The second runs
offline, rechecks the hashes and can recreate missing manifests or extract
missing binaries from the verified ZIP. Neither invocation loads the model.
Keep the ZIP so the offline check can verify each installed DLL against it.
For CPU generation, append `--backend cpu` to both commands. For retrieval
alone use `--backend search-only` and skip the Qwen and llama.cpp downloads.

| Asset | Verification |
| --- | --- |
| BGE weights and tokenizer | [File sizes, revisions and SHA-256](../configs/model-assets.json) under `bge` and `bge_tokenizer` |
| Qwen tokenizer | [Pinned files and source revision](../src/medlens/inference/profiles.py) for the 4B profile |
| Qwen3.5-4B Q4_K_M | `217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14` |
| llama.cpp b13467 Vulkan ZIP | `be5eb82592b1a8c1829507ba806744fe24a13463ef2d8930b7f4280431a7b22d` |
| llama.cpp b13467 CPU ZIP | `abb2671a6475529131c87182872e660f61e8fa35ca5e2a70eeac3eeb9fe30523` |
| `llama-server.exe` | `4db9c966d0d2b93fde742ad0b8f98f5dd9ccc7203383f6b7db7d1fad5384928d` |

The [setup script](../scripts/prepare_windows_runtime.py) checks the original
BGE tokenizer configuration separately. It writes the normalized format
expected by the existing Transformers pin using LF line endings, then checks
the normalized digest. The [runtime guide](windows-local-runtime.md) lists the
paths, device controls and inference limits.

## 3. Try the CLI

```powershell
$question = 'Does exercise reduce depressive symptoms in older adults?'
& $python -I -m medlens.cli --root $root --limit 10 --question $question
& $python -I -m medlens.cli --root $root --limit 10 --question $question --search-only
```

Run the first command again to exercise the cache. Passage vectors are reusable
only for identical inputs. Every request still searches PubMed. For CPU
generation pass `--backend cpu` after preparing that build. The standard
`medlens` command works when the environment's Scripts directory is active.
Ctrl+C during a search requests cancellation and waits for cleanup. The CLI
then exits with code 130. The request directory retains its checkpoint and
the supervisor outcome.

## 4. Try the local workspace and API

```powershell
& $python -I scripts/serve_api.py --root $root
```

Open [the workspace](http://127.0.0.1:8000/) in a browser on this computer.
Try **Sources only** with a limit of 10 for a short first run. Review the
[search plan](interactive-web.md) and choose **Search PubMed**.

To try the same local API directly, open a second PowerShell session in the
checkout, submit a public research topic and poll to a terminal state.
The API accepts one job at a time.

```powershell
$base = 'http://127.0.0.1:8000'
Invoke-RestMethod "$base/health"
$body = @{question='Does exercise reduce depressive symptoms in older adults?'; limit=10} | ConvertTo-Json
$job = Invoke-RestMethod "$base/v1/requests" -Method Post -ContentType 'application/json' -Body $body
do {
    Start-Sleep -Seconds 1
    $job = Invoke-RestMethod "$base/v1/requests/$($job.request_id)"
} while ($job.status -in @('queued','running'))
$job.status
$job.error
$job.result.answer
```

Use `generate=$false` in the request object for search-only. Disconnecting
the HTTP client leaves accepted work running. Stop the local server with Ctrl+C
after the job completes. See the [API contract](local-api.md).

## 5. Verify the delivered quotations

Use the first terminal, with `$python` and `$root` still set. Replace the ID
with the identifier printed by the CLI or returned by the API.

```powershell
$id = 'REPLACE_WITH_REQUEST_ID'
& $python -I scripts/verify_source_run.py "$root\results\cli-requests\$id"
# For an API job, use its own ID and directory instead.
& $python -I scripts/verify_source_run.py "$root\results\api-requests\$id"
```

The verifier reloads the checksummed PubMed snapshot and parses the saved XML.
It checks each quotation against the PMID, version, XML path, section and
character offsets. An optional `--response FILE` compares a saved terminal
HTTP GET response with the stored result. A generation job with no citations
cannot pass this quotation check. A legitimate abstention is possible.
Quoted findings remain partial and need scientific review.

## Recovery

- **Interrupted download.** Rerun the same preparation command with
  `--download`. Verified files are reused. The interrupted file restarts
  from byte zero. A hard stop may leave a hidden `.part` file. It cannot
  become a model by accident. Never rename it to a final filename.
- **Missing or conflicting file.** Run the offline check to identify it.
  Move the reported conflicting file outside the asset tree for inspection.
  Rerun preparation with `--download` and repeat the offline check. Keep CPU
  and Vulkan binaries in separate directories. Preserve the trusted hashes.
- **Blocked executable, DLL or driver failure.** Check the file origin,
  Windows protection history, Vulkan driver and device listing. Keep Windows
  protections enabled. Use a permitted interpreter, a verified CPU build or
  search-only if available. A healthy API alone does not check model readiness.
- **PubMed failure.** Confirm connectivity, proxy and certificate settings.
  Retry after service recovery. A failed search returns `pubmed_error` and
  cannot use old results to stand in for a fresh search.
- **Unconfirmed cleanup.** Stop submitting work to that service. Check the
  affected job's private `worker-outcome.json` and the process state before
  restarting. Keep logs, prompts and snapshots out of Git.
