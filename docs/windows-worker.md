# Windows request supervision and cache checks

The CLI and API share one execution slot per service. The supervisor holds it
until the worker exits and cleanup is verified. The [local llama.cpp server](windows-local-runtime.md)
inherits the worker's Windows Job Object.

## What the supervisor checks

- Each Windows request gets a fresh [Job Object](https://learn.microsoft.com/en-us/windows/win32/procthread/job-objects).
  The isolated Python interpreter joins it before site initialization and
  application imports. This covers a virtual environment with a launcher
  between the supervisor and the interpreter. If joining fails, worker code
  cannot run. Closing the final handle terminates outstanding job members.
- A completed request still triggers a check for surviving descendants.
  Windows sets `group_absent` only after observing zero active members.
  The supervisor also waits for its direct child. Unknown cleanup blocks new
  requests. POSIX retains session ownership and TERM/KILL escalation.
- An internal cancellation event yields `interrupted`. A timeout yields
  `RequestDeadlineExceeded`. Both retain the partial checkpoint and write a
  separate supervisor outcome. The [180-second budget](request-reliability.md)
  includes cleanup and delivery.
- The outer validation watchdog is a separate observer. On Windows it can
  terminate observed descendants after verifying PID and creation time.
  Its samples cannot establish the absence of an unseen descendant.

## Memory and local files

`process_peak_rss_bytes` records the peak resident memory of one process.
Windows uses the peak working set. macOS reports bytes directly and Linux
reports KiB, which MedLens converts to bytes. Child and GPU allocations need
separate measurements.

Vector entries, index manifests and model metadata use a temporary sibling
file. Writers flush, sync and close it before publication. Windows uses a
no-overwrite rename and POSIX uses a hard link. A losing writer validates the
winning entry's identity, checksum and vector. A hard exit may leave a private
temporary file that readers ignore. The index manifest is published last.
Changes to the cache implementation give new vectors a new policy hash.
Old files remain intact and the first search may need to re-encode passages.

## Reproduction

Run from the checkout with Python 3.11, NumPy 2.4.6 and psutil 7.2.2. The
focused suite uses local fixtures and needs no model weights, network or
symbolic-link privilege. The Windows directory tests create junctions in a
temporary directory.

```powershell
$env:PYTHONPATH = "$PWD\src;$PWD\tests"
$env:PYTHONUTF8 = "1"
python -m unittest -v test_request_worker test_process_memory test_api_service test_vector_cache
```

For the full development suite, install the development dependencies and run
`python -m unittest discover -s tests -v`. The table records Windows runs from
LF checkouts. Counts are unittest diagnostics, which may include multiple
subtests or a single module import failure.

| Windows run | Tests run | Failures | Errors | Skips |
| --- | ---: | ---: | ---: | ---: |
| Day 1 baseline | 680 | 3 | 92 | 0 |
| Day 2 code before fixes, Python 3.11.9 | 689 | 3 | 92 | 0 |
| Day 3 under the workspace sandbox | 791 | 0 | 24 | 1 |
| Day 3 outside the sandbox, same host | 791 | 0 | 17 | 1 |
| Day 3 focused suite in a minimal virtual environment | 42 | 0 | 0 | 0 |

The sandbox denied seven junction fixtures. All seven passed outside it.
Eight other fixtures still require file symlinks (CLI export, MLX assets and
tokenizer profiles). Five became visible only after MLX modules could import.
Nine transfer tests stopped at temporary Git initialization because the Git
subprocess reported a missing `GIT_CONFIG_VALUE_0`. Transfer fixtures also
use file symlinks. The POSIX process-group inheritance test runs on Linux.
No Windows privileges or machine-wide settings were changed.

The protocol tests use small Python workers. They do not measure native MLX,
GPU performance, answer accuracy or live PubMed connectivity.
