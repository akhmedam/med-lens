"""Time the shipping Windows CLI on fixed public questions, one request at a time."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import psutil

from medlens.ingestion.snapshots import SnapshotError
from medlens.inference.llama import identity
from medlens.request_deadline import RequestBudget
from medlens.retrieval.bge_tokenizer import REVISION

if __package__:
    from .verify_source_run import audit_result
else:
    from verify_source_run import audit_result


QUESTIONS = {
    "focused": "Does exercise improve sleep quality in adults?",
    "overview": "What lifestyle habits can improve symptoms of depression?",
}


def read(path):
    return json.loads(path.read_bytes()) if path.is_file() else {}


def digest(value):
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def fingerprints(result):
    """Compare content without timing, retrieval timestamps or request IDs."""
    sources = result["search"]["sources"]
    answer = result.get("answer", {})
    return {
        "sources": digest([(s["pmid"], s.get("text_version_id"), s.get("eligible_for_answer")) for s in sources]),
        "ranked": digest([s["pmid"] for s in result.get("articles", [])]),
        "context": digest(result.get("selection", {}).get("context_pmids")),
        "passages": digest(result.get("study_evidence")),
        "claims": digest(answer.get("claims")),
        "synthesis": digest(answer.get("synthesis")),
    }


def timings(job, report):
    budget = RequestBudget(0)
    observation = job["timing"].get("delivery_observation", {})
    delivery = observation.get("seconds") if observation.get("scope") == "cli-output-flushed" else None
    clock = report.get("request_timing", {})
    cleanup = report.get("native_worker_cleanup", {})
    cleared = job["timing"].get("cleanup_confirmed") is True and all(
        cleanup.get(key) is True for key in ("confirmed", "worker_reaped", "group_absent"))
    timeout = report.get("deadline_exceeded") is True
    return {
        "work_seconds": clock.get("work_allowance_seconds"),
        "budget_matches": (clock.get("work_allowance_seconds") == budget.work_deadline == 175
                           and budget.cleanup_deadline == 178 and clock.get("timeout_seconds") == budget.seconds == 180),
        "timeout": timeout, "cleanup_confirmed": cleared, "forced": cleanup.get("forced"),
        "cleanup_seconds": cleanup.get("cleanup_seconds"),
        "terminal_seconds": job["timing"].get("terminal_after_cleanup_seconds"),
        "delivery_seconds": delivery,
        "within_60": delivery <= 60 if delivery is not None else None,
        "within_180": delivery <= budget.seconds if delivery is not None else None,
    }


def summarize(target):
    """Use supervisor status even if a killed worker left a running checkpoint."""
    path, = (target / "jobs").glob("*/job.json")
    directory = path.parent
    job = read(path)
    outcome = read(directory / "worker-outcome.json")
    local = read(directory / "run/run.json")
    live = local.get("live", {})
    result = job.get("result") or {}
    answer = result.get("answer", {})
    cache = live.get("passage_cache", {})
    runtime = local.get("runtime", {})
    calls = local.get("answer", {}).get("model_calls", [])
    durations = [c.get("seconds") for c in calls]
    queries = live.get("search_plan", {}).get("queries", [])
    prep = local.get("preparation_timings", {})
    stages = local.get("timings", {})
    row = {
        **read(target / "wall.json"), **timings(job, outcome),
        "status": job["status"], "stage": job["stage"], "error": (job.get("error") or {}).get("code"),
        "generate": job["request"]["generate"],
        "queries": [q["status"] for q in queries],
        "articles": live.get("fetched_article_count"), "eligible": live.get("coverage", {}).get("eligible_sources"),
        "encoded": cache.get("encoded_inputs"), "hits": cache.get("cache_hit_inputs"),
        "pubmed_seconds": prep.get("pubmed_download_seconds"),
        "passage_seconds": prep.get("passage_embeddings_seconds"),
        "retrieval_seconds": stages.get("retrieval_seconds"),
        "answer_seconds": stages.get("answer_seconds"), "load_seconds": runtime.get("load_seconds"),
        "generation_seconds": sum(durations) if durations and None not in durations else None,
        "calls": [c.get("stage") for c in calls], "layers": runtime.get("gpu_layers"),
        "answer": answer.get("status"), "synthesis": (answer.get("synthesis") or {}).get("status"),
    }
    if (result.get("search") or {}).get("snapshot_id"):
        row["fingerprints"] = fingerprints(result)
        try:
            row["audit"] = audit_result(directory, result)
        except (OSError, KeyError, TypeError, ValueError, SnapshotError):
            row["audit"] = {"error": "source_check_failed"}
    return row


def sample(parent, peaks):
    """Sample concurrent RSS. A worker can exit between enumeration and measurement."""
    total = 0
    try:
        children = parent.children(recursive=True)
    except psutil.Error:
        children = []
    for process in [parent, *children]:
        try:
            memory = process.memory_info()
            total += memory.rss
            if process != parent:
                key = "llama" if process.name().lower() == "llama-server.exe" else "worker"
                peaks[key] = max(peaks[key], getattr(memory, "peak_wset", memory.rss))
        except (psutil.Error, OSError):
            continue
    peaks["tree"] = max(peaks["tree"], total)


def measure(root, base, question, backend, limit, state, *, search_only=False):
    target = base / state
    target.mkdir(parents=True)
    command = [sys.executable, "-B", "-m", "medlens.cli", "--root", str(root),
               "--storage-dir", str(target / "jobs"), "--cache", str(base / "vectors"),
               "--backend", backend, "--question", question, "--limit", str(limit)]
    if search_only:
        command.append("--search-only")
    peaks = {"tree": 0, "llama": 0, "worker": 0}
    with (target / "console.txt").open("xb") as log:
        start = time.monotonic()
        with subprocess.Popen(command, stdout=log, stderr=log, stdin=subprocess.DEVNULL) as child:
            parent = psutil.Process(child.pid)
            while child.poll() is None:
                sample(parent, peaks)
                time.sleep(.1)
            wall = {"process_seconds": time.monotonic() - start, "exit": child.returncode, "peak_bytes": peaks}
    (target / "wall.json").write_text(json.dumps(wall), encoding="utf-8")
    return summarize(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Local model root")
    parser.add_argument("--output", type=Path, required=True, help="Fresh private output folder")
    parser.add_argument("--limit", type=int, choices=[10, 30, 100], default=10)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--backend", choices=["cpu", "vulkan", "both"], default="both")
    mode.add_argument("--search-only", action="store_true", help="Measure the BGE path without loading Qwen")
    parser.add_argument("--case", choices=[*QUESTIONS, "both"], default="both")
    args = parser.parse_args()
    if os.name != "nt":
        parser.error("Use Windows with the local llama.cpp runtime")
    args.output.mkdir(parents=True)
    metadata = {"questions": QUESTIONS, "bge_revision": REVISION,
                "qwen": {device: identity(device) for device in ("cpu", "vulkan")},
                "limit": args.limit, "logical_cpus": psutil.cpu_count(),
                "ram_bytes": psutil.virtual_memory().total,
                "windows_build": sys.getwindowsversion().build}
    (args.output / "settings.json").write_text(json.dumps(metadata, indent=2) + "\n")
    failed = False
    backends = ("vulkan", "cpu") if args.backend == "both" else (args.backend,)
    if args.search_only:
        backends = ("cpu",)
    for backend in backends:
        for kind, question in QUESTIONS.items():
            if args.case not in ("both", kind):
                continue
            label = "search" if args.search_only else backend
            base = args.output / f"{kind}-{label}-{args.limit}"
            base.mkdir()
            for state in ("cold", "warm"):
                print(base.name, state, flush=True)
                row = measure(args.root, base, question, backend, args.limit, state, search_only=args.search_only)
                (base / state / "summary.json").write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")
                print(row["status"], row["delivery_seconds"], row["error"], flush=True)
                if not row["budget_matches"]:
                    raise RuntimeError("The supervisor did not report the expected 175/3/2 budget.")
                if not row["cleanup_confirmed"]:
                    raise RuntimeError("Unconfirmed cleanup. Stop before the next request.")
                if (row["status"] != "succeeded" or row["exit"] != 0 or row["timeout"]
                        or row["within_180"] is not True or row.get("audit", {}).get("error")):
                    failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
