# Windows research performance

[Day 16 · Issue #57](https://github.com/akhmedam/med-lens/issues/57) · 2027-01-02 ·
[All 17 observations](experiments/windows-research.json)

**Search improved. Full answer performance remains unmeasured.** For the same
100 PubMed records, grouping CPU inputs cut cold passage embedding time from
133.68 to 51.11 seconds. The two search-only jobs completed. All 15 jobs
requesting an answer reached the generation stage and failed before model
startup. Windows Code Integrity logged event 3077 for the selected
`llama-server.exe` on all ten Vulkan and five CPU attempts. Smart App Control
remained on. See [#67](https://github.com/akhmedam/med-lens/issues/67).

## Conditions

Windows x64 build 26300, Ryzen AI Z2 Extreme (8 cores, 16 logical processors),
15.6 GiB visible RAM, integrated Radeon 890M, driver 32.0.32029.2010,
Python 3.11.9. BGE base English v1.5 ran on CPU in FP32, batch size 16.
The configured answer engine was llama.cpp b13467-ef5421c58 with Qwen3.5-4B
Q4_K_M. The [data file](experiments/windows-research.json) contains both model
revisions. Each request used the shipping CLI, a fresh worker and live PubMed.
Each question, limit and backend had its own empty vector cache for the cold
run. The warm run reused that cache. OS file caches were left alone.

- **Focused** · Does exercise improve sleep quality in adults? One query.
- **Overview** · What lifestyle habits can improve symptoms of depression?
  Two queries, with seven slots for the topic and three for reviews.

Each table cell represents one run on this machine. PubMed covers network
retrieval. BGE covers the passage stage including cache I/O. Ranking covers
query encoding and dense retrieval. Total is elapsed time from CLI ingress
through flushing the final output, including other stages. The process wall
clock also includes interpreter startup, exit and polling. Peak RSS is the
maximum concurrent process-tree sample at roughly 100 ms intervals. It can
miss spikes or double-count shared pages. GPU memory was not measured.

## Ten-article comparison after grouping

All eight rows delivered a **startup failure**. Generation time is unavailable
for both backends. The small differences between rows cannot establish which
backend would generate faster.

| Question | Qwen target | BGE cache | PubMed s | BGE s | Ranking s | Total s | Peak MiB |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Focused | CPU | cold | 2.012 | 9.973 | 0.941 | 21.344 | 1290 |
| Focused | CPU | warm | 1.991 | 0.025 | 1.118 | 11.812 | 948 |
| Focused | Vulkan | cold | 2.095 | 9.445 | 0.928 | 21.109 | 1290 |
| Focused | Vulkan | warm | 2.280 | 0.025 | 1.165 | 12.313 | 926 |
| Overview | CPU | cold | 3.116 | 8.305 | 0.989 | 20.844 | 1108 |
| Overview | CPU | warm | 2.895 | 0.067 | 1.551 | 14.829 | 948 |
| Overview | Vulkan | cold | 2.831 | 8.774 | 0.985 | 21.594 | 1118 |
| Overview | Vulkan | warm | 3.409 | 0.022 | 1.246 | 14.579 | 948 |

## What changed on CPU

The tokenizer supplied 50,146 real tokens for 368 windows in the 100-record
run. BGE pads each batch to the length of its longest input. The original
order required 137,760 positions. Choosing the lowest padding cost among
source order, increasing length and decreasing length reduced that to 53,264.
Only cache misses move. Each output is associated with its original input
key and the final vector matrix follows window order, including duplicates.
Ties keep the original order when possible. The MPS batching path is unchanged.

| Input | CPU BGE before, s | CPU BGE after, s | Reduction |
| --- | ---: | ---: | ---: |
| Focused, 10, CPU target | 17.97 | 9.97 | 45% |
| Focused, 10, Vulkan target | 18.21 | 9.45 | 48% |
| Overview, 10, Vulkan target | 12.01 | 8.77 | 27% |
| Focused, 100, Vulkan target | 133.68 | 51.11 | 62% |

These cold comparisons use the same questions and text versions as the
baseline at `e887652`. Changes to the cache implementation affect its policy
hash on all platforms. Existing entries stay on disk. A first request after
updating can pay for a fresh embedding pass. Repeated searches with matching
inputs used all 47, 39 or 368 cached vectors, respectively.

## Default limit and deadline

| Focused, 100 | Cold total s | Warm total s | Cold / warm peak MiB | Outcome |
| --- | ---: | ---: | ---: | --- |
| Before, Vulkan | 154.59 | 14.58 | 1404 / 943 | Startup failure |
| After, Vulkan | 64.52 | 13.81 | 1365 / 958 | Startup failure |
| After, Sources only | 72.05 | 10.31 | 1366 / 782 | Completed |

All 100 records were retrieved. One was ineligible for an answer. The
search-only run included 61.21 seconds of cold BGE work, illustrating the
variation across runs. No general latency or peak-memory guarantee follows
from this sample.

The supervisor reported a single **175 s** work allowance, shared by
retrieval and generation. Cleanup has until second **178**, and delivery
has the last **2 s** of the **180 s** budget. All 17 requests had confirmed
worker exit and an empty process group. None timed out or required forced
cleanup. All returned within 180 seconds and 14 returned within the former
60 seconds, including failures. Only the warm search-only run completed
successfully within 60 seconds. The [historical series](request-quality-validation.md)
recorded 20/20 within 60 seconds with a 44.67 s maximum under its earlier
protocol. It used different inputs and a different runtime.

## Evidence and answer checks

- Across each set of matching inputs, article versions and eligibility,
  top-ten order, final context PMIDs and study passages matched. The largest
  absolute vector difference was 2.09 × 10⁻⁷. The existing cache tolerance
  is 10⁻⁵. Model weights and precision stayed fixed.
- The XML audit checked 267 passage occurrences including repeats across
  all 17 runs. No new answer quotations were produced.
- A separate offline check rebuilt embeddings and ranking for a saved
  ten-article answer from December 30. Both complete prompts and generation
  limits matched before replaying the recorded outputs. The public answer,
  17 passages and three exact quotations were unchanged. The summary stayed
  withheld. Two older records used earlier selection instructions. The current
  prompts matched between batching orders, but their old outputs were not
  replayed against changed prompts.
- In the December 30 focused run, the two real Vulkan calls took 11.42 and
  12.20 seconds. The answer stage took 29.47 seconds including loading and
  checks. These historical figures cannot predict today's end-to-end latency.
  Fresh CPU versus Vulkan speed, generated prose quality and scientific
  support remain open checks after #67.

## Repeat the measurement

Use a [prepared Windows checkout](windows-setup.md) and fresh output
directories. These commands send the fixed public queries and PMIDs to
PubMed. Local artifacts include full records, prompts and diagnostics.
Keep them private.

```powershell
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
$env:OPENBLAS_NUM_THREADS = '2'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$python = '.\.venv\Scripts\python.exe'
& $python scripts/benchmark_windows_research.py --root . --output results/day16-pairs --limit 10
& $python scripts/benchmark_windows_research.py --root . --output results/day16-default --case focused --backend vulkan --limit 100
& $python scripts/benchmark_windows_research.py --root . --output results/day16-sources --case focused --search-only --limit 100
```

Check each `summary.json` alongside `settings.json`. The command retains
failed rows, stops on unconfirmed cleanup or a budget mismatch, and exits
nonzero on a failed series. Compare fingerprints only within a matching
question, mode and limit. A new search may return different PubMed records.
Review the generated claims in context after the automated checks.
