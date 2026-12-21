"""Audit one completed MedLens CLI or API job against its saved PubMed responses."""

import argparse
import json
from pathlib import Path

from medlens.inference.profiles import strict_json
from medlens.ingestion.snapshots import load_snapshot, SnapshotError
from medlens.parsing.pubmed import parse_pubmed_xml


def verify_citation(citation, records):
    record = records[citation["pmid"]]
    index = citation["section_index"]
    if (record.abstract is None or type(index) is not int or not 0 <= index < len(record.abstract.sections)
            or citation["text_version_id"] != record.text_version.text_version_id):
        raise ValueError("Wrong abstract version or section")
    section = record.abstract.sections[index]
    if citation["source_path"] != section.source_path:
        raise ValueError("Wrong XML source path")
    spans = citation["matches"]
    quote = citation["quote"]
    if not isinstance(quote, str) or not quote.strip() or not isinstance(spans, list) or not spans:
        raise ValueError("Expected a quotation and offsets")
    for span in spans:
        start, end = span["char_start"], span["char_end"]
        if (type(start) is not int or type(end) is not int or not 0 <= start < end <= len(section.text)
                or section.text[start:end] != quote):
            raise ValueError("Quotation or character offsets differ from the saved abstract")


def verify(directory, response=None):
    job = strict_json((directory / "job.json").read_bytes())
    if (job["status"] != "succeeded" or job["timing"]["cleanup_confirmed"] is not True
            or job["request_id"] != directory.name):
        raise ValueError("Expected a successful job with confirmed cleanup")
    if response is not None:
        returned = strict_json(response.read_bytes())
        if returned["request_id"] != job["request_id"] or returned["result"] != job["result"]:
            raise ValueError("HTTP response differs from the stored job")
    result = job["result"]
    snapshot = load_snapshot(directory / "run/snapshot")
    manifest = snapshot.manifest
    if manifest["snapshot_id"] != result["search"]["snapshot_id"]:
        raise ValueError("Job and saved snapshot differ")
    records = {}
    for entry in manifest["responses"][1:]:
        for record in parse_pubmed_xml(snapshot.responses[entry["file"]], source_file=entry["file"],
                snapshot_id=manifest["snapshot_id"], retrieved_at=entry["retrieved_at"]):
            if record.pmid in records:
                raise ValueError("Duplicate PMID")
            records[record.pmid] = record
    if set(records) != set(manifest["pmids"]):
        raise ValueError("Saved abstracts do not match the candidate list")
    count = 0
    for claim in result["answer"]["claims"]:
        if not claim["citations"]:
            raise ValueError("Missing source for a finding")
        for citation in claim["citations"]:
            verify_citation(citation, records)
            count += 1
    if job["request"]["generate"]:
        if not count:
            raise ValueError("No cited findings to verify")
    elif count or result["answer"]["status"] != "not_requested":
        raise ValueError("Unexpected search-only answer")
    return {"articles": len(records), "verified_quotations": count,
            "answer_status": result["answer"]["status"], "semantic_quality_checked": False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Request-ID directory containing job.json")
    parser.add_argument("--response", type=Path, help="Optional saved terminal HTTP GET response")
    args = parser.parse_args(argv)
    try:
        print(json.dumps(verify(args.directory, args.response)))
    except (OSError, ValueError, KeyError, TypeError, SnapshotError) as exc:
        parser.exit(1, f"Source audit failed ({type(exc).__name__}). Check job, snapshot and quotations.\n")


if __name__ == "__main__":
    main()
