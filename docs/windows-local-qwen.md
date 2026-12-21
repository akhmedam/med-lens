# Local Qwen on Windows

[Experiment #47](https://github.com/akhmedam/med-lens/issues/47) compares two local backends on the same Windows x64 machine. It uses MedLens abstracts and its request budget. For the integrated CLI and API, see the [Windows runtime guide](windows-local-runtime.md).

## Setup

- AMD Ryzen AI Z2 Extreme (8 cores, 16 logical processors), 15.6 GiB of RAM visible to Windows, AC power. Radeon 890M integrated graphics, Vulkan 1.4.359, AMD driver 26.11.2.
- Python 3.11.18, psutil 7.2.2, [llama.cpp b13467](https://github.com/ggml-org/llama.cpp/releases/tag/b13467) (ef5421c58). Both Windows x64 archives were verified before extraction.
- [Qwen3.5-4B Q4_K_M](https://huggingface.co/ggml-org/Qwen3.5-4B-GGUF/tree/8d43d974efc48399cb58957ad49c8b26bf5a109c) from ggml-org. One GGUF file, 3,032,091,584 bytes.

| Artifact | SHA-256 |
| --- | --- |
| `llama-b13467-bin-win-cpu-x64.zip` | `abb2671a6475529131c87182872e660f61e8fa35ca5e2a70eeac3eeb9fe30523` |
| `llama-b13467-bin-win-vulkan-x64.zip` | `be5eb82592b1a8c1829507ba806744fe24a13463ef2d8930b7f4280431a7b22d` |
| `Qwen3.5-4B-Q4_K_M.gguf` | `217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14` |

## Protocol

Each case starts a fresh local server per backend. The first run includes server startup, weight loading, query planning and a separate answer call. Two warm repetitions keep the model loaded and submit the same complete prompts again. The OS file cache can be warm even on a fresh process. Backend order alternates by case.

Both servers use loopback only, offline mode, one slot, eight CPU threads, 4096 context tokens, batch size 512 and microbatch size 256. Prompt caching, startup warmup and thinking are disabled. Greedy generation uses seed 42 and caps of 144 plan tokens and 512 answer tokens. JSON is requested in the prompt without a grammar constraint.

The planner sees only the question. The answer call always receives the same frozen abstracts, independently of the generated queries. This isolates inference from retrieval variance. The elapsed time excludes PubMed, BGE, final application checks, cleanup and delivery. A 175-second work budget leaves three seconds for cleanup and two for delivery. Fitting the inference budget alone cannot establish end-to-end readiness.

## Measurements at 512 answer tokens

One cold process and two warm repetitions per row. Times are seconds. The warm column is the median of two samples. Prompt and generation speeds are medians over the three answer calls, in tokens per second. Peak working set is the maximum reported by Windows for the server process over the three calls and their plans.

| Question | Backend | Startup | Cold total | Warm total | Prompt | Generation | Peak MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Focused comparison | CPU | 3.14 | 50.00 | 49.48 | 82 | 17.9 | 5196 |
| Focused comparison | Vulkan | 5.78 | 43.22 | 31.62 | 406 | 20.9 | 3181 |
| Lifestyle overview | CPU | 2.38 | 70.80 | 65.67 | 72 | 15.7 | 5167 |
| Lifestyle overview | Vulkan | 3.25 | 37.11 | 31.96 | 435 | 21.1 | 3214 |
| Missing outcome | CPU | 2.08 | 35.53 | 32.92 | 72 | 15.8 | 5186 |
| Missing outcome | Vulkan | 3.06 | 19.97 | 15.59 | 422 | 21.2 | 3088 |

Vulkan shortened warm times by 36%, 51% and 53% respectively. The largest gain came from processing the abstracts. Over nine answers per backend, median prompt speed rose from 73 to 406 tokens/s and median generation speed from 15.8 to 21.0 tokens/s. Output lengths varied on the missing-outcome case. All 18 trials fit the inference budget. The slowest CPU trial consumed 40.5% of the 175 seconds and the slowest Vulkan trial consumed 24.7%.

The integrated GPU shares system RAM. Its log reported a 2881 MiB model buffer, a 128 MiB KV buffer, a 50 MiB recurrent state buffer and a 38 MiB compute buffer. Process working sets exclude some driver allocations and can overlap with mapped model pages. Do not add these figures or infer a whole-machine RAM saving from the working sets.

### Operational details

Windows Code Integrity reported blocked DLL loads during device discovery, including the generic x64 CPU library. The working CPU process loaded the Zen 4 backend. Security settings were unchanged. Initial Vulkan startups lacked evidence of layer placement at the default log level. The runner rejected these three starts before sending questions. With trace logging all 33 layers were confirmed on Vulkan0.

CPU trials ran first, followed by the verified Vulkan trials. The initial CPU run used the default log level. The rerun used trace logging and a per-process loopback key, which are now the script defaults. No prompts were sent outside the machine. Input hashes matched across backends and every completion reported zero cached prompt tokens. Different thermal conditions, file caching and driver initialization can affect these short runs. Greedy decoding still produced differences between some GPU repetitions.

## Output review

This is a development check on three English questions with four fixed abstracts. Repetitions measure stability. They do not constitute independent quality samples. An AI reviewer compared the generated text with the stored sources. There was no clinical validation.

- All 18 plans parsed and assigned the expected intent. Each produced three candidate searches. Search recall was outside this offline test.
- All 12 answers for the focused and overview questions reached the 512-token cap. The resulting incomplete JSON must be withheld.
- On the question about 12-month hospital admissions, all six responses parsed, and all six included a literal quote with the correct PMID. The quoted result concerned another endpoint at another time. All six returned a partial answer where the correct action was to abstain. A limitation sentence did not prevent that error.
- The focused answer reversed the groups for withdrawals on both backends. The overview attempted to fill five entries from an exercise-only pool and included a study protocol. This pool cannot support a ranked list of five different habits.

## Follow-up at 768 answer tokens

We repeated the two truncated cases once on each backend, starting a fresh server each time. The only generation setting changed was the output cap. Add `--case focused --case overview --answer-tokens 768 --repeats 0` to the benchmark command with a fresh output directory.

| Case | CPU | Vulkan | Literal quotes per answer |
| --- | ---: | ---: | ---: |
| Focused comparison | 58.49 s | 46.48 s | 4/5 on each |
| Lifestyle overview | 74.91 s | 41.02 s | 4/5 on each |

All four responses parsed. Of 20 citations across those responses, 16 matched the supplied text exactly. In the focused case, both backends replaced a comma with a period and reversed the group comparison in the claim. In the overview, both acknowledged the missing breadth while still giving five entries about a single topic. More output tokens resolved truncation in these cases. The scientific issues remained. The slowest run used 42.8% of the work budget.

## Recommendation for integration

Prioritize Vulkan on this Radeon 890M when the log confirms complete offload. Keep a user-selectable CPU path for systems without a verified GPU backend. This benchmark does not change the default or enable automatic fallback.

For the next prototype, supply a numbered evidence catalog. Let the model select IDs and let MedLens render the source text itself. Require a separate check of comparison direction, population, endpoint and time. Suppress unsupported findings and allow fewer items than requested. Retest on new questions after integrating the Windows worker and live retrieval.

## Reproduce the comparison

Use an installed MedLens checkout and the CPU and Vulkan executables from the verified archives above. Keep the two sets of libraries in separate folders. Put the model and executables outside Git. Set `$bin` to their parent directory and `$articles` to the saved `dataset/articles.jsonl` file, then run from the project root.

```powershell
$benchmark = @{
    cpu = "$bin\cpu\llama-server.exe"
    vulkan = "$bin\vulkan\llama-server.exe"
    model = "$bin\Qwen3.5-4B-Q4_K_M.gguf"
    articles = $articles
}
python scripts/benchmark_windows_qwen.py --cpu $benchmark.cpu --vulkan $benchmark.vulkan --model $benchmark.model --articles $benchmark.articles --output results/qwen-windows
```

Choose a fresh output directory for each run. Omit either executable to run only the other backend. The script checks the build number, model hash and device placement. The local `report.json` contains raw outputs and per-call timings. Keep it and the server logs private.

The original snapshot was acquired on 2026-12-18. [PMID 30642326](https://pubmed.ncbi.nlm.nih.gov/30642326/) is a trial protocol and [PMID 34264835](https://pubmed.ncbi.nlm.nih.gov/34264835/) reports results. The overview also includes [PMID 34328049](https://pubmed.ncbi.nlm.nih.gov/34328049/) and [PMID 39903465](https://pubmed.ncbi.nlm.nih.gov/39903465/). To prepare new inputs with these IDs, use the existing PubMed tools before going offline.

```powershell
python scripts/pubmed_snapshot.py fetch --query '30642326[PMID] OR 34264835[PMID] OR 34328049[PMID] OR 39903465[PMID]' --limit 4 --output results/qwen-source
python scripts/parse_pubmed_snapshot.py build results/qwen-source --output results/qwen-dataset
$articles = "results\qwen-dataset\articles.jsonl"
```

A fresh fetch may differ. Compare the four abstract hashes and each input hash with the [recorded measurements](experiments/windows-local-qwen.json) before comparing results. Published metrics omit the abstract text, generated answers and local paths.
