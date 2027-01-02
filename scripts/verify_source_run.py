"""Audit one completed MedLens CLI or API job against its saved PubMed responses."""

import argparse
import json
from pathlib import Path

from medlens.generation.context import section_sentence_spans
from medlens.inference.profiles import strict_json
from medlens.ingestion.snapshots import load_snapshot, SnapshotError
from medlens.parsing.pubmed import parse_pubmed_xml
from medlens.synthesis_contract import validate_published
from medlens.verification import selected_results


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


def verify_studies(result, records):
    """Reconstruct every expected quote ID and span, including repeated text."""
    if "study_evidence" not in result:
        return 0
    studies = result["study_evidence"]["studies"]
    expected = result["selection"]["context_pmids"]
    if [row["pmid"] for row in studies] != expected or len(set(expected)) != len(expected):
        raise ValueError("Study PMIDs differ from context")
    sources = result["evidence"]
    if list(dict.fromkeys(row["pmid"] for row in sources)) != expected:
        raise ValueError("Evidence PMIDs differ from context")
    count = 0
    for study in studies:
        pmid = study["pmid"]
        rows = []
        for source in sources:
            if source["pmid"] != pmid:
                continue
            verify_citation({**source, "matches": [source], "quote": source["text"]}, records)
            section = records[pmid].abstract.sections[source["section_index"]]
            spans = [s for s in section_sentence_spans(section.text)
                     if source["char_start"] <= s["char_start"] < s["char_end"] <= source["char_end"]]
            if (not spans or spans[0]["char_start"] != source["char_start"]
                    or spans[-1]["char_end"] != source["char_end"]):
                raise ValueError("Incomplete source sentences")
            for n, span in enumerate(spans, 1):
                rows.append({**span, "citation_id": source["citation_id"], "quote_id": f"{source['citation_id']}.Q{n}",
                             "section": section.label, "section_index": section.index,
                             "source_path": section.source_path, "quote": section.text[span["char_start"]:span["char_end"]]})
        if not rows or len(rows) != len(study["passages"]):
            raise ValueError("Incomplete study passages")
        for row, passage in zip(rows, study["passages"]):
            if any(passage[key] != value for key, value in row.items()):
                raise ValueError("Study passage differs from original sentence")
            verify_citation({**row, "pmid": pmid, "text_version_id": study["text_version_id"],
                             "matches": [row]}, records)
            count += 1
    return count


def verify_synthesis(answer):
    """Audit synthesis references only after the source quotations pass XML checks."""
    packet = answer.get("synthesis")
    if packet is None:
        return 0
    if packet["status"] in ("unavailable", "insufficient_evidence"):
        if packet.get("summary") or packet.get("findings"):
            raise ValueError("Unexpected synthesis text on fallback")
        return 0
    ids = {c["quote_id"] for claim in answer["claims"] for c in claim["citations"]
           if c["quote_id"] != claim.get("scope_quote_id")}
    if packet["status"] != "partial" or answer["status"] != "partial" or "reason" in packet:
        raise ValueError("Summary references differ from the selected findings")
    validate_published(packet, ids)
    return len(packet["findings"])


def verify(directory, response=None):
    job = strict_json((directory / "job.json").read_bytes())
    if (job["status"] != "succeeded" or job["timing"]["cleanup_confirmed"] is not True
            or job["request_id"] != directory.name):
        raise ValueError("Expected a successful job with confirmed cleanup")
    if response is not None:
        returned = strict_json(response.read_bytes())
        if returned["request_id"] != job["request_id"] or returned["result"] != job["result"]:
            raise ValueError("HTTP response differs from the stored job")
    counts = audit_result(directory, job["result"])
    if job["request"]["generate"]:
        if not counts["verified_quotations"]:
            raise ValueError("No cited findings to verify")
    elif counts["verified_quotations"] or counts["answer_status"] != "not_requested":
        raise ValueError("Unexpected search-only answer")
    return counts


def audit_result(directory, result):
    """Check all published spans, including the passages retained on abstention."""
    snapshot = load_snapshot(directory / "run/snapshot")
    manifest = snapshot.manifest
    if manifest["snapshot_id"] != result["search"]["snapshot_id"]:
        raise ValueError("Job and saved snapshot differ")
    records = {}
    for entry in manifest["responses"]:
        if entry["endpoint"] != "efetch.fcgi":
            continue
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
    if "study_evidence" in result and result["answer"].get("answer_style") == "source-findings":
        selected_results(result["answer"]["claims"], result["study_evidence"])
    return {"articles": len(records), "verified_quotations": count, "verified_passages": verify_studies(result, records),
            "synthesis_findings_with_verified_references": verify_synthesis(result["answer"]),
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
