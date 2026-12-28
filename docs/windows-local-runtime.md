# Windows local runtime

The Windows x64 preview runs BGE on CPU. For requests that need source
findings, the worker launches Qwen3.5-4B through llama.cpp. **Vulkan0 is the
default.** Use `--backend cpu` to choose CPU generation explicitly. A missing
device, incomplete GPU offload or failed load ends the job with an error.
There is no automatic switch to CPU or hosted inference.

## Run with prepared assets

Follow the [clean installation walkthrough](windows-setup.md) to prepare the
environment and assets. Run these PowerShell commands with the environment's
Scripts directory on PATH or use the Python commands in that walkthrough.
See [live validation](windows-validation.md) for the CLI and API measurements.

```powershell
$root = (Get-Location).Path
$question = 'Exercise for depression and depressive symptoms in older adults'
medlens --root $root --limit 10 --question $question --search-only
medlens --root $root --limit 10 --question $question
medlens --root $root --limit 10 --question $question --backend cpu
medlens-api --root $root
```

The [API](local-api.md) and [CLI](interactive-cli.md) accept the same startup
options. An HTTP client can send `"generate": false` for search-only. It
cannot choose executables, paths or devices.

| Asset under `--root` | Needed for |
| --- | --- |
| `.cache/models/bge-base-en-v1.5/` and `.cache/tokenizers/bge-base-en-v1.5/` | All searches, including model and tokenizer manifests |
| `.cache/tokenizers/qwen3.5-4b/` | Generation, including `tokenizer-source.json` and the [pinned tokenizer files](../src/medlens/inference/profiles.py) |
| `.cache/llama.cpp/Qwen3.5-4B-Q4_K_M.gguf` | Generation with either backend |
| `.cache/llama.cpp/vulkan/llama-server.exe` and matching DLLs | Default Vulkan generation |
| `.cache/llama.cpp/cpu/llama-server.exe` and matching DLLs | Explicit CPU generation |

Use `--llama-dir PATH` to point both the CLI and the API at a different
directory containing the GGUF and backend subdirectories. Keep the two
llama.cpp builds separate. Verify the [b13467 archives and GGUF checksums](windows-local-qwen.md#setup)
before use. The worker checks the selected executable and GGUF hashes at
load time. A matching executable alone cannot verify the DLLs.

For a second GPU, first check the device numbers in the same build.

```powershell
& "$root\.cache\llama.cpp\vulkan\llama-server.exe" --list-devices
medlens --root $root --gpu-index 1 --limit 10 --question $question
```

Use index 1 only if the listing includes `Vulkan1`. If loading fails, check
the selected build, matching DLLs, driver, device index and available memory.
If a model is missing, verify its manifest and hashes. Search-only works with
the BGE assets alone. The server health endpoint reports availability to
accept jobs and does not probe model readiness.

## What stays local

Fresh searches send the PubMed query and record identifiers to NCBI. The query
can contain the user's words. Keep identifying information out of questions.
BGE embeddings, the Qwen prompt, excerpts for inference and generated selections
stay on the machine. Keep request directories, logs and caches private.

Each request runs in a [Windows Job Object](windows-worker.md). Search-only
uses the BGE tokenizer for excerpt budgeting, so its boundaries can differ
from a generation run. With generation enabled, the worker uses the pinned
Qwen tokenizer and sends token IDs directly to one authenticated server on
`127.0.0.1` in offline mode. It checks the build, model, layer placement,
token counts, stop reason and decoded output. The context limit is 8,192
tokens per call, with at most 6,500 input tokens and 768 output tokens for
each of quotation selection and [synthesis](local-synthesis.md). Both
calls share one server and one deadline.
The shared pipeline still validates identifiers, quotations and offsets.
The [request deadline](request-reliability.md) includes process cleanup.

The job policy `medlens-llama-source-findings-v4` records the configured
device. The private run report records actual runtime use, including a zero
load count on search-only requests. The existing macOS MLX/MPS policy, pins
and setup remain in place. Native Apple Silicon verification is pending.

## Local integration check

On a Ryzen AI Z2 Extreme with Radeon 890M, the Windows request worker replayed
one saved PubMed search and fetch for ten articles. Only the PubMed transport
was replaced. Search-only also had guards that would fail on a Qwen load.
Each generation job started a fresh local server with the embedding cache warm.
Wall times include job setup and cleanup. The second pass reversed backend order.

| Path | Pass 1 | Pass 2 | Observation |
| --- | ---: | ---: | --- |
| Search-only | 26.73 s | 5.97 s | Cold then warm embeddings, zero Qwen loads |
| Vulkan0 | 18.28 s | 18.45 s | 33 of 33 layers on GPU |
| CPU | 34.19 s | 29.64 s | Zero layers on GPU |

Within each pass, all modes returned the same ten article rankings and scores.
Both backends received identical input IDs (1,181 tokens), generated 52 tokens
and selected the same three quotations from PMID 34328049. Each quotation
matched its original abstract span. The answer remained partial and
scientifically unverified. A separate missing-server run preserved retrieval,
reported `local_model_unavailable` and released the worker. These two passes
cover a single replayed question on one machine. Live network latency and
answer quality require separate evaluation.
