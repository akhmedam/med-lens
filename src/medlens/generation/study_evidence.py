"""Select complete passages and index their literal cues in the same quote catalog."""

from collections import defaultdict

from .context import (coverage_role, normalized_label, section_sentence_spans, source_section,
                      verify_source_sentence_spans)
from .quotes import quote_catalog
from .source_findings import MAX_QUOTE_CHARS
from .study_fields import FIELDS, sentence_details

MAX_SENTENCES = 3
_BACKGROUND = {"background", "introduction", "objective", "objectives", "aims", "purpose",
               "rationale", "context"}


def _cover(rows, start, end):
    """Cover every character. A gap cannot be filled from an unindexed section."""
    support = []
    position = start
    while position < end:
        candidates = [r for r in rows if r[2]["char_start"] <= position < r[2]["char_end"]]
        if not candidates:
            return []
        best = max(candidates, key=lambda r: (min(end, r[2]["char_end"]), r[0], -r[1]))
        support.append(best)
        position = best[2]["char_end"]
    return support


def study_candidates(article, rows, skipped):
    """Generate bounded alternatives once per section position, never by text equality."""
    sections = defaultdict(list)
    for row in rows:
        window = row[2]
        if window["kind"] == "abstract":
            sections[window["section_index"]].append(row)
        else:
            skipped.append({"window_id": window["window_id"], "reason": "not-primary-abstract"})
    candidates = []
    for group in sections.values():
        sample = group[0][2]
        section = source_section(article, sample)
        if (normalized_label(section.get("label")) in _BACKGROUND or
                normalized_label(section.get("nlm_category")) in _BACKGROUND):
            skipped.append({"window_id": sample["window_id"], "reason": "background-or-objective"})
            continue
        role = coverage_role(article, sample)
        text = section["text"]
        recent = []
        for span in section_sentence_spans(text):
            start, end = span["char_start"], span["char_end"]
            reason = None
            if end - start > MAX_QUOTE_CHARS:
                reason = "sentence-too-long"
            elif not _cover(group, start, end):
                reason = "incomplete-window-coverage"
            if reason:
                skipped.append({"window_id": sample["window_id"], **span, "reason": reason})
                recent.clear()
                continue
            recent.append((start, sentence_details(text[start:end], role)))
            recent = recent[-MAX_SENTENCES:]
            for i, (left, _) in enumerate(recent):
                support = _cover(group, left, end)
                if not support:
                    continue
                score, order, anchor = max(support, key=lambda r: (r[0], -r[1]))
                excerpt = {**anchor, "char_start": left, "char_end": end, "text": text[left:end],
                           "window_ids": [r[2]["window_id"] for r in support],
                           "details": [row[1] for row in recent[i:]], "role": role}
                candidates.append((score, order, excerpt))
    return candidates


def passage_priority(candidate, *, companion):
    """Retain explicit nulls, reported results and study setup before dense tie breaks."""
    score, order, window = candidate
    rows = window["details"]
    fields = {key for row in rows for key in row["fields"]}
    setup = any(row["role"] == "study_context" for row in rows)
    results = [row for row in rows if row["role"] == "result"]
    primary = any(row["primary_language"] for row in results)
    null = any(row["null_language"] for row in results)
    if companion:
        priority = (not (setup and "population" in fields), not setup,
                    "comparison" not in fields, not any(row["exclusion"] for row in rows))
    else:
        priority = (not results, window["role"] == "conclusions", not (primary and null),
                    not null, not primary, "direction" not in fields, window["role"] != "results")
    return (*priority, -len(fields), -score, -len(rows), order, window["char_start"])


def verify_passage(source, article, windows):
    """Recheck the normalized section plus the original indexed windows backing a slice."""
    ids = source["window_ids"]
    if (not ids or source["window_id"] not in ids or len(ids) != len(set(ids))
            or source["pmid"] != article["pmid"] or source.get("source_kind", "abstract") != "abstract"):
        raise ValueError("Invalid study passage identity")
    start, end = source["char_start"], source["char_end"]
    cursor = start
    for key in ids:
        window = windows.get(key)
        if (not window or window["pmid"] != source["pmid"] or window["kind"] != "abstract"
                or window["section_index"] != source["section_index"]
                or not window["char_start"] <= cursor < window["char_end"] or cursor >= end):
            raise ValueError("Incomplete or cross-source study passage")
        source_section(article, window)
        cursor = window["char_end"]
    if cursor < end:
        raise ValueError("Study passage exceeds indexed coverage")
    excerpt = {**source, "kind": "abstract", "section_label": source["section"],
               "title": source["title"] or ""}
    section = source_section(article, excerpt)
    verify_source_sentence_spans(source, article, excerpt, required=True)
    spans = source["quote_sentence_spans"]
    if (spans[0]["char_start"] != start or spans[-1]["char_end"] != end or
            len(spans) > MAX_SENTENCES or any(s["char_end"] - s["char_start"] > MAX_QUOTE_CHARS for s in spans)):
        raise ValueError("Study passage does not contain bounded whole sentences")
    return section, coverage_role(article, excerpt)


def study_evidence(context, index, tokenizer):
    """Annotate only the quotes available in this exact, budgeted context."""
    from .answers import check_context
    check_context(context, tokenizer)
    if (context["config"]["selection_mode"] != "study-passages"
            or context["dataset_id"] != index.dataset.manifest["dataset_id"]
            or context["window_artifact_id"] != index.window_manifest["artifact_id"]):
        raise ValueError("Study context identity mismatch")
    indexed = quote_catalog(context, tokenizer)
    limit = context["config"]["evidence_tokens"]
    if max(indexed["tokens"], context["evidence_tokens"]) > limit:
        raise ValueError("Study evidence exceeds context budget")
    windows = {w["window_id"]: w for w in index.windows}
    studies = {}
    for source in context["sources"]:
        pmid = source["pmid"]
        section, role = verify_passage(source, index.articles[pmid], windows)
        study = studies.setdefault(pmid, {"pmid": pmid, "text_version_id": source["text_version_id"],
                                          "passages": []})
        for quote in indexed["catalog"].values():
            if quote["citation_id"] != source["citation_id"]:
                continue
            if section["text"][quote["char_start"]:quote["char_end"]] != quote["quote"]:
                raise ValueError("Quote differs from study section")
            study["passages"].append({**quote, "section": source["section"],
                "section_index": source["section_index"], "source_path": source["source_path"],
                **sentence_details(quote["quote"], role)})
    for study in studies.values():
        passages = study["passages"]
        present = {key for passage in passages for key in passage["fields"]}
        study["missing_fields"] = [key for key in FIELDS if key not in present]
        study["has_result"] = any(row["role"] == "result" for row in passages)
    return {"studies": list(studies.values()), "token_limit": limit, "quote_tokens": indexed["tokens"],
            "catalog_sha256": indexed["sha256"], "context_id": context["context_id"]}
