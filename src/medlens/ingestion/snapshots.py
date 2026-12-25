"""Save raw responses before validation and replay verified snapshots without HTTP."""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .pubmed import BASE_URL, PubMedClient, PubMedError, RawResponse, parse_search, validate_fetch


class SnapshotError(RuntimeError):
    """A snapshot is incomplete, corrupt, or inconsistent with its raw responses."""


@dataclass(frozen=True)
class LoadedSnapshot:
    manifest: dict[str, Any]
    responses: dict[str, bytes]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_manifest(directory: Path, manifest: dict) -> None:
    temporary = directory / "manifest.json.tmp"
    temporary.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(directory / "manifest.json")


def download_snapshot(
    client: PubMedClient,
    query: str,
    output: Path,
    *,
    limit: int = 30,
    batch_size: int = 200,
) -> dict[str, Any]:
    return download_searches(client, [(query, limit)], output, limit=limit, batch_size=batch_size)


def _validate_searches(searches, limit):
    if type(limit) is not int or not 1 <= limit <= 10_000 or not 1 <= len(searches) <= 2:
        raise ValueError("Invalid PubMed search budget")
    terms = set()
    for query, size in searches:
        if not isinstance(query, str) or not query.strip() or type(size) is not int or size < 1:
            raise ValueError("Invalid PubMed expression or allocation")
        terms.add(" ".join(query.casefold().split()))
    if len(terms) != len(searches) or sum(size for _, size in searches) != limit:
        raise ValueError("Searches must be distinct and share one candidate limit")


def _search_result(query, size, body):
    result = parse_search(body, size)
    return {"query": query, "limit": size, "total_count": result.total_count,
            "pmids": list(result.pmids), "query_translation": result.query_translation}


def _ordered_pmids(results):
    # Keep both original ESearch windows, but EFetch requires unique identifiers.
    return list(dict.fromkeys(pmid for row in results for pmid in row["pmids"]))


def download_searches(client: PubMedClient, searches: list[tuple[str, int]], output: Path, *,
                      limit: int, batch_size: int = 200, allow_partial=False, on_search=None) -> dict[str, Any]:
    """Run the bounded searches sequentially, then fetch their combined window once."""
    _validate_searches(searches, limit)
    if type(batch_size) is not int or not 1 <= batch_size <= 200:
        raise ValueError("batch_size must be between 1 and 200")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    manifest: dict[str, Any] = {
        "schema_version": 1 if len(searches) == 1 else 2, "snapshot_id": str(uuid.uuid4()),
        "status": "running", "started_at": _now(), "finished_at": None,
        "source": BASE_URL, "database": "pubmed",
        "limit": limit, "sort": "relevance", "batch_size": batch_size,
        "client_config": asdict(client.config), "responses": [],
    }
    if len(searches) == 1:
        manifest["query"] = searches[0][0]
    else:
        # A match total across overlapping searches cannot be inferred by addition.
        manifest.update(searches=[{"query": term, "limit": size} for term, size in searches],
                        total_count=None, query_translation=None)
    _write_manifest(output, manifest)

    def save(response: RawResponse, filename: str) -> None:
        (output / filename).write_bytes(response.body)
        manifest["responses"].append({
            "file": filename, "endpoint": response.endpoint,
            "parameters": response.parameters, "retrieved_at": response.retrieved_at,
            "attempts": response.attempts, "content_type": response.content_type,
            "bytes": len(response.body),
            "sha256": hashlib.sha256(response.body).hexdigest(),
        })
        diagnostics = getattr(response, "transport_diagnostics", ())
        if diagnostics:
            manifest["responses"][-1]["transport_diagnostics"] = list(diagnostics)
        _write_manifest(output, manifest)

    try:
        results = []
        partial = False
        for index, (query, size) in enumerate(searches):
            response = None
            try:
                response = client.search(query, size)
                save(response, "search.json" if index == 0 else "search-0002.json")
                result = _search_result(query, size, response.body)
                results.append(result)
            except PubMedError as exc:
                diagnostics = exc.transport_diagnostics
                failure = {"kind": "invalid_response" if response else "request_failed",
                           "attempts": response.attempts if response else len(diagnostics)}
                result = {"query": query, "limit": size, "failure": failure}
                if on_search:
                    on_search(index, result)
                # Never use another query to sidestep a server cooldown.
                if (not allow_partial or len(searches) == 1
                        or diagnostics and (diagnostics[-1].get("http_status") == 429
                                            or "retry_delay_seconds" in diagnostics[-1])):
                    raise
                partial = True
            else:
                if on_search:
                    on_search(index, result)
            if len(searches) == 1:
                manifest.update(result)
            else:
                manifest["searches"][index] = result
            _write_manifest(output, manifest)
        pmids = _ordered_pmids(results)
        if partial:
            if not pmids:
                raise PubMedError("No candidates available after incomplete PubMed searches")
            manifest["schema_version"] = 3
        manifest["pmids"] = pmids
        _write_manifest(output, manifest)
        for offset in range(0, len(pmids), batch_size):
            batch = pmids[offset:offset + batch_size]
            response = client.fetch(batch)
            save(response, f"fetch-{offset // batch_size + 1:04d}.xml")
            validate_fetch(response.body, batch)
        manifest.update(status="partial" if partial else "complete", finished_at=_now())
        _write_manifest(output, manifest)
        return manifest
    except Exception as exc:
        manifest.update(status="failed", finished_at=_now(),
                        error={"type": type(exc).__name__, "message": str(exc)})
        diagnostics = getattr(exc, "transport_diagnostics", ())
        if diagnostics:
            manifest["error"]["transport_diagnostics"] = list(diagnostics)
        _write_manifest(output, manifest)
        raise


def load_snapshot(directory: Path, *, allow_partial=False) -> LoadedSnapshot:
    """Verify saved bytes and candidate identity/order; never silently accept a partial run."""
    directory = Path(directory)
    try:
        manifest = json.loads((directory / "manifest.json").read_bytes())
        version = manifest["schema_version"]
        if (type(version) is not int or version not in (1, 2, 3)
                or version == 3 and (not allow_partial or manifest["status"] != "partial")
                or version != 3 and manifest["status"] != "complete"):
            raise SnapshotError("Snapshot is incomplete or has an unsupported schema")
        if manifest["source"] != BASE_URL or manifest["database"] != "pubmed":
            raise SnapshotError("Unexpected snapshot source")
        entries = manifest["responses"]
        if not isinstance(entries, list) or not entries:
            raise SnapshotError("Snapshot has no search response")
        responses = {}
        for entry in entries:
            filename = entry["file"]
            if not isinstance(filename, str) or Path(filename).name != filename:
                raise SnapshotError("Raw response paths must be simple filenames")
            if filename in responses:
                raise SnapshotError("Duplicate raw response file")
            path = directory / filename
            if path.is_symlink() or not path.is_file():
                raise SnapshotError(f"Missing raw response: {filename}")
            body = path.read_bytes()
            if len(body) != entry["bytes"] or hashlib.sha256(body).hexdigest() != entry["sha256"]:
                raise SnapshotError(f"Raw response checksum mismatch: {filename}")
            responses[filename] = body
        searches = [manifest] if version == 1 else manifest["searches"]
        if version != 1 and (manifest["total_count"] is not None or manifest["query_translation"] is not None):
            raise SnapshotError("Combined searches cannot have one translation or match count")
        if not isinstance(searches, list) or (version != 1 and len(searches) != 2):
            raise SnapshotError("Missing or unexpected search windows")
        _validate_searches([(row["query"], row["limit"]) for row in searches], manifest["limit"])
        if sum("failure" in row for row in searches) != int(version == 3):
            raise SnapshotError("Search failures disagree with the snapshot status")
        consumed = 0
        verified = []
        for index, row in enumerate(searches):
            if "failure" in row:
                failure = row["failure"]
                if (set(row) != {"query", "limit", "failure"} or set(failure) != {"kind", "attempts"}
                        or failure["kind"] not in ("request_failed", "invalid_response")
                        or type(failure["attempts"]) is not int or failure["attempts"] < 0):
                    raise SnapshotError("Invalid failed search metadata")
                if failure["kind"] == "request_failed":
                    continue
            if consumed >= len(entries):
                raise SnapshotError("Missing search response")
            entry = entries[consumed]
            consumed += 1
            params = entry["parameters"]
            filename = "search.json" if index == 0 else "search-0002.json"
            if (entry["file"] != filename or entry["endpoint"] != "esearch.fcgi"
                or params.get("term") != row["query"] or params.get("retmax") != str(row["limit"])
                or params.get("sort") != "relevance" or params.get("db") != "pubmed"
                or params.get("retmode") != "json" or params.get("retstart") != "0"
                or manifest["sort"] != "relevance"):
                raise SnapshotError("Search parameters disagree with the snapshot")
            try:
                actual = _search_result(row["query"], row["limit"], responses[filename])
            except PubMedError:
                if "failure" in row and row["failure"]["attempts"] == entry["attempts"]:
                    continue
                raise
            if "failure" in row:
                raise SnapshotError("Valid search incorrectly marked failed")
            if any(row[key] != value for key, value in actual.items()):
                raise SnapshotError("Search result disagrees with the saved window")
            verified.append(actual)
        pmids = _ordered_pmids(verified)
        if pmids != manifest["pmids"] or (version == 3 and not pmids):
            raise SnapshotError("Search result disagrees with the saved candidate set")
        batch_size = manifest["batch_size"]
        if type(batch_size) is not int or not 1 <= batch_size <= 200:
            raise SnapshotError("Invalid batch size")
        expected_batches = [pmids[i:i + batch_size] for i in range(0, len(pmids), batch_size)]
        fetches = entries[consumed:]
        if len(fetches) != len(expected_batches):
            raise SnapshotError("Snapshot has missing or extra batches")
        for i, (entry, batch) in enumerate(zip(fetches, expected_batches), start=1):
            parameters = entry["parameters"]
            if (entry["file"] != f"fetch-{i:04d}.xml" or entry["endpoint"] != "efetch.fcgi"
                or parameters.get("id") != ",".join(batch) or parameters.get("db") != "pubmed"
                or parameters.get("retmode") != "xml" or parameters.get("rettype") != "abstract"):
                raise SnapshotError("Fetch parameters disagree with the candidate batch")
            validate_fetch(responses[entry["file"]], batch)
        return LoadedSnapshot(manifest, responses)
    except SnapshotError:
        raise
    except (OSError, ValueError, KeyError, TypeError, AttributeError, PubMedError) as exc:
        raise SnapshotError("Invalid snapshot; inspect the manifest and raw responses") from exc
