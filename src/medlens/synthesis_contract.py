"""Dependency-free contract shared by local generation and public views."""

import re
import unicodedata

from .verification import REASONS

VERSION = "local-synthesis-v1"
MAX_FINDINGS = 6
KINDS = {"association": "Association", "intervention": "Intervention", "other": "Other evidence"}
SIGNALS = {"higher": "Higher", "lower": "Lower", "null": "Null or nonsignificant",
           "mixed": "Mixed results", "uncertain": "Uncertain", "reported": "Reported result"}
MODEL_LIMITS = ("population_unclear", "mixed_populations", "no_direct_comparison",
                "conflicting_findings", "methodological_limits")
LIMITS = {
    "limited_excerpts": "Only selected abstract excerpts were available.",
    "population_unclear": "The population is unclear in some excerpts.",
    "mixed_populations": "The studies cover different populations.",
    "no_direct_comparison": "A direct comparison is missing.",
    "conflicting_findings": "Findings conflict. Check the populations and outcomes before comparing them.",
    "methodological_limits": "The study methods limit interpretation.",
    "incomplete_search": "Part of the PubMed search failed.",
    "incomplete_topics": "Some requested topics were missing from the selected papers.",
    "context_subset": "Some shortlisted articles did not fit the evidence context.",
    "unranked": "Themes are unranked. The excerpts do not establish an order of effectiveness.",
    "fewer_topics": "The selected results supported fewer distinct themes than requested.",
    "association": "An association alone cannot establish an intervention effect.",
    "null_language": "Some results contain null or nonsignificant findings. This does not establish equivalence.",
    "differing_results": "Results vary within a theme. Check outcome definitions before comparing directions.",
}
FALLBACKS = {
    "invalid_output": "The generated summary failed validation.",
    "invalid_references": "Generated text was withheld because citations were missing or invalid.",
    "input_limit": "The selected passages exceeded the synthesis input budget.",
    "output_limit": "The summary exceeded its output budget.",
    "generation_failed": "The local model could not finish the summary.",
    "insufficient_evidence": "The selected passages were insufficient for a summary.",
    "unsupported_claims": "No generated findings passed the evidence checks.",
}


def grouped_findings(findings):
    """Preserve first appearance and keep observations individually cited."""
    groups = {}
    for row in findings:
        key = " ".join(row["topic"].casefold().split())
        groups.setdefault(key, []).append(row)
    return list(groups.values())


def _plain(text, max_chars):
    if (not isinstance(text, str) or not text.strip() or len(text) > max_chars
            or not re.search("[a-zA-Z]", text)
            or any(unicodedata.category(c) in {"Cc", "Cf", "Cs"} for c in text)
            or re.search(r"(?:https?|file)://|[A-Za-z]:[\\/]|/(?:Users|home|tmp|private)/|"
                         r"\b(?:PMID|doi)\b|\bE\d+(?:\.Q\d+)?\b|\[\s*\d+(?:\s*[,–-]\s*\d+)*\s*\]|"
                         r"(?:^|\s)(?:\d+[.)]\s|#\d+)|\b(?:most effective|best treatment|"
                         r"ranked (?:first|second|third)|top[- ]?\d+)\b", text, re.I)):
        raise ValueError("Invalid synthesis prose")


class CitationError(ValueError):
    """The model did not reference the required result sentences."""


def _refs(ids, allowed):
    if (not isinstance(ids, list) or not 1 <= len(ids) <= len(allowed)
            or any(not isinstance(qid, str) or qid not in allowed for qid in ids)
            or len(set(ids)) != len(ids)):
        raise CitationError("Invalid result references")


def validate_content(summary, findings, allowed, requested, *, summary_withheld=False):
    """Check structure and citation membership. No semantic certification."""
    if not isinstance(findings, list) or not 1 <= len(findings) <= MAX_FINDINGS:
        raise ValueError("Invalid synthesis content")
    if not summary_withheld:
        if not isinstance(summary, dict) or set(summary) != {"text", "quote_ids"}:
            raise ValueError("Invalid synthesis content")
        _plain(summary["text"], 480)
    elif summary is not None:
        raise ValueError("Unexpected withheld summary")
    cited, texts = set(), set()
    for row in findings:
        if (not isinstance(row, dict) or set(row) != {"topic", "text", "kind", "signal", "quote_ids"}
                or not isinstance(row["kind"], str) or row["kind"] not in KINDS
                or not isinstance(row["signal"], str) or row["signal"] not in SIGNALS):
            raise ValueError("Invalid finding")
        _plain(row["topic"], 72)
        _plain(row["text"], 420)
        _refs(row["quote_ids"], allowed)
        cited.update(row["quote_ids"])
        texts.add(" ".join(row["text"].casefold().split()))
    if len(texts) != len(findings):
        raise ValueError("Repeated finding")
    if not summary_withheld:
        _refs(summary["quote_ids"], cited)
    if requested is not None and (type(requested) is not int or len(grouped_findings(findings)) > requested):
        raise ValueError("Too many topics")
    return cited


def fallback(reason):
    if reason not in FALLBACKS:
        reason = "invalid_output"
    insufficient = reason in ("insufficient_evidence", "unsupported_claims")
    return {"status": "insufficient_evidence" if insufficient else "unavailable",
            "reason": reason, "findings": []}


def validate_published(packet, allowed):
    """A missing summary or result needs an explicit, source-bound exclusion."""
    withheld = packet.get("withheld", [])
    if not isinstance(withheld, list) or len(withheld) > MAX_FINDINGS:
        raise ValueError("Invalid exclusions")
    omitted = set()
    for row in withheld:
        if (not isinstance(row, dict) or set(row) != {"stage", "quote_ids", "reasons"}
                or row["stage"] not in ("finding", "summary")
                or not isinstance(row["reasons"], list) or not row["reasons"]
                or any(not isinstance(code, str) or code not in REASONS for code in row["reasons"])):
            raise ValueError("Invalid exclusion")
        _refs(row["quote_ids"], allowed)
        if row["stage"] == "finding":
            omitted.update(row["quote_ids"])
    if packet.get("reason") == "unsupported_claims":
        if not omitted or omitted != allowed or packet.get("findings") or packet.get("summary"):
            raise ValueError("Invalid withheld findings")
        return
    cited = validate_content(packet["summary"], packet["findings"], allowed, packet["requested_count"],
                             summary_withheld=bool(withheld))
    if cited | omitted != allowed:
        raise ValueError("Summary references differ from the selected findings")


def public_synthesis(packet, claims):
    """Project only a complete, validated synthesis bound to visible result IDs."""
    allowed = {c["quote_id"] for row in claims for c in row["citations"]
               if c.get("quote_id") and c["quote_id"] != row.get("scope_quote_id")}
    summary, findings = packet.get("summary"), packet.get("findings")
    requested = packet.get("requested_count")
    try:
        if packet.get("status") != "partial":
            code = packet.get("reason")
            projected = fallback(code if isinstance(code, str) else "invalid_output")
            if code == "unsupported_claims":
                validate_published(packet, allowed)
                projected["withheld"] = packet["withheld"]
            return projected
        if "reason" in packet:
            return fallback("invalid_output")
        validate_published(packet, allowed)
    except (ValueError, KeyError, TypeError):
        return fallback("invalid_output")
    intent = packet.get("intent")
    limits = packet.get("limitations")
    if (intent not in ("focused", "overview", "ranked_list") or not isinstance(limits, list)
            or any(not isinstance(code, str) or code not in LIMITS for code in limits)):
        return fallback("invalid_output")
    return {"status": "partial", "intent": intent, "requested_count": requested,
            "withheld": packet.get("withheld", []),
            "summary": None if summary is None else {"text": summary["text"], "quote_ids": list(summary["quote_ids"])},
            "findings": [{**row, "quote_ids": list(row["quote_ids"])} for row in findings],
            "limitations": list(limits), "topic_count": len(grouped_findings(findings)),
            "independent_validation": False}
