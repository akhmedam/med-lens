# Windows installation and live validation

For the later two-stage application and the Windows startup blocker, see
[Windows research performance](windows-performance.md).

[Issue #50](https://github.com/akhmedam/med-lens/issues/50) establishes a
development baseline for local source selection. The checks used public
research inputs on one machine. They measure delivery, cleanup and exact
source identity. Scientific relevance and completeness need separate review.

## Environment

- Windows x64 build 26300, AMD Ryzen AI Z2 Extreme (8 cores, 16 logical
  processors), 15.6 GiB visible RAM, integrated Radeon 890M.
- Dedicated CPython 3.11.9 x64 from the Python Software Foundation NuGet
  archive. The initial isolated interpreter listed only pip 24.0 and
  setuptools 65.5.0. No user site packages or previous MedLens installation
  were on its path. No global installation or Windows protection changes.
- A discovery install produced a wheel report. A second empty interpreter
  installed all 66 pinned wheels with hashes checked, including PyTorch
  2.14.1+cpu, Transformers 5.20.1 and psutil 7.2.2. The local project was
  installed as a wheel. `pip check` passed. A shared wheel download cache
  was available. Model assets and embeddings started in empty directories.
- BGE base English v1.5 on CPU. Qwen3.5-4B Q4_K_M through llama.cpp b13467,
  Vulkan0. All 33 layers were placed on the GPU for completed generation
  jobs. The CPU archive also passed preparation and offline verification.
  Apple Silicon execution was outside this run.

## Reproduction

Follow [clean setup](windows-setup.md) for wheel installation, downloads,
checksums, recovery, CLI and HTTP commands. The measured installation used
the dedicated interpreter option. The initial public topic was
`Exercise for depression and depressive symptoms in older adults`. Submit
it with a limit of 10 and the default top 10. Run search-only with a separate
empty embedding cache. For the other jobs share the default cache. Every
successful search used real ESearch and EFetch requests. No saved PubMed
response was substituted. Each completed generation job loaded Qwen once.
The benchmark limited CPU threads in its own PowerShell process. These
overrides are optional for ordinary use.

```powershell
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
$env:OPENBLAS_NUM_THREADS = '2'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$question = 'Exercise for depression and depressive symptoms in older adults'
& $python -I -m medlens.cli --root $root --limit 10 --question $question --search-only --cache "$root\.cache\search-check"
& $python -I -m medlens.cli --root $root --limit 10 --question $question
& $python -I scripts/serve_api.py --root $root
```

The HTTP client checked health, sent a JSON POST to `/v1/requests`, polled
the returned ID approximately every 200 ms, saved the terminal response and
checked readiness again. The server shut down cleanly. Repeat the CLI command
after stopping the server. Use the [source verifier](../scripts/verify_source_run.py)
on the request directories and include `--response` for saved HTTP results.

## Observations

| Run | Wall seconds | Peak sampled tree RSS, MiB | Passage cache hits | Result |
| --- | ---: | ---: | ---: | --- |
| Search-only with empty cache | 43.89 | 1,241 | 0/54 | 10 articles, no Qwen load |
| Simulated network failure | 14.44 | 343 | — | Three attempts, `pubmed_error` |
| CLI with empty passage cache | 73.11 | 1,659 | 0/54 | 3 verified quotes |
| API after CLI | 25.39 | 1,538 | 54/54 | 3 verified quotes |
| Interrupt during model load | 13.56 | 951 | — | Exit 130, 0.27 s after signal |
| CLI repeat | 24.97 | 1,517 | 54/54 | 3 verified quotes |
| Interrupt during a live model call after the log fix | 17.36 | 1,327 | — | Exit 130, 0.28 s after signal |
| CLI after the fix | 25.20 | 1,512 | 54/54 | 3 verified quotes |
| API after the fix | 26.41 | 1,543 | 54/54 | 3 verified quotes |

CLI time covers launch through process exit. HTTP time starts before the POST
and ends at receipt of the terminal GET, excluding server startup. A private
controller sampled the parent and recursive children with psutil approximately
every 60 ms and recorded the largest simultaneous sum of RSS. Shared pages
can be counted more than once. Samples can miss short peaks and exclude GPU
allocations. The OS file cache, driver initialization and network also affect
these times. The first generation job alone spent 29.66 seconds loading the
runtime. This sample cannot establish typical speed or a latency guarantee.

For this topic all five completed generation jobs returned the same three
quotations from [PMID 34328049](https://pubmed.ncbi.nlm.nih.gov/34328049/).
The verifier reloaded each saved XML batch and checked the version, source
path and exact text. In zero-based section 1 the character range was
`[0, 184)`. In section 2 the ranges were `[157, 353)` and `[354, 555)`.
The quoted strings were visible in CLI output. Each final HTTP result matched
the stored public result. Answers remained `partial` and independently
unverified. Raw questions, response bodies, model logs and local paths from
the job artifacts are excluded from the repository.

## Direct English question

We also submitted `Does exercise reduce depressive symptoms in older adults?`
through both interfaces using the same options. The lexical planner sent
`exercise depressive symptoms in older adults` to PubMed. This is a second
phrasing of the same subject. It does not expand the scientific test set.

| Run | Wall seconds | Peak sampled tree RSS, MiB | Passage cache hits | Result |
| --- | ---: | ---: | ---: | --- |
| First CLI attempt | 13.73 | 887 | 36/44 | Windows denied a progress file replacement before Qwen started |
| CLI after the progress fix | 23.24 | 1,508 | 44/44 | 3 verified quotes |
| HTTP after the progress fix | 25.86 | 1,530 | 44/44 | 3 verified quotes |

Both completed jobs fetched ten fresh articles and returned the same three
verified spans listed above. The CLI text and saved HTTP response matched
the public job records. Both jobs ended with confirmed cleanup.

## Failure and recovery checks

- The first installation attempt rejected the upstream BGE tokenizer
  configuration because the repository pins the normalized file. Setup now
  checks both digests. A rerun reused the verified model file. Offline tests
  also cover short, oversized, interrupted and conflicting downloads and
  modified DLLs.
- A child process used an HTTPS proxy pointing to an unused, reserved
  loopback port. Only that process had the proxy override. It exited 1
  without loading Qwen or presenting cached articles. Later live jobs used
  normal networking.
- The controller invoked Python's `_thread.interrupt_main()` inside the CLI
  process, exercising its SIGINT path without a desktop keypress. The first
  forced cancellation left a temporary server log. The runtime now uses a
  file deleted by the OS on final handle closure. After reinstalling the
  updated wheel, the controller interrupted an active llama.cpp connection.
  Windows confirmed the direct child had exited and the Job Object was empty.
  The supervisor recorded `interrupted` and `not_completed` separately from
  the last checkpoint. The isolated temporary directory contained no remaining
  files after cancellation and the subsequent CLI and API requests.
- A progress checkpoint replacement failed with WinError 5. An offline Windows
  regression test reproduces this failure by holding a reader open. The
  worker now retries only progress file sharing or access errors for up to
  75 ms of additional sleep. It preserves the previous checkpoint and
  propagates persistent failures. Other files retain their original behavior.
- Local Windows regression runs still encounter file symlink permissions and
  temporary Git fixture errors described in [worker checks](windows-worker.md).
  The full suite is also run on Linux. Windows CI uses offline fixtures.
  Neither hosted job downloads the models.
