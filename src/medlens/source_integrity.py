"""PubMed record-level editorial signals and query membership, independent of vectors."""

import hashlib
import json
import re


# Each RefType describes the record containing the link and its target, in
# that order. A notice in a different fetch batch can supply a missing inverse.
_RELATIONS = {
    "RetractionIn": ("retracted", "retraction_notice"),
    "RetractionOf": ("retraction_notice", "retracted"),
    "RetractedandRepublishedIn": ("retracted", "republication"),
    "RetractedandRepublishedFrom": ("republication", "retracted"),
    "ErratumIn": ("correction_linked", "correction_notice"),
    "ErratumFor": ("correction_notice", "correction_linked"),
    "CorrectedandRepublishedIn": ("correction_linked", "republication"),
    "CorrectedandRepublishedFrom": ("republication", "correction_linked"),
    "ExpressionOfConcernIn": ("concern_linked", "concern_notice"),
    "ExpressionOfConcernFor": ("concern_notice", "concern_linked"),
}
_TYPES = {
    "retracted publication": "retracted",
    "retraction of publication": "retraction_notice",
    "retraction notice": "retraction_notice",
    "published erratum": "correction_notice",
    "expression of concern": "concern_notice",
    "corrected and republished article": "republication",
}
STATUS_LABELS = {
    "retracted": "Retracted publication",
    "retraction_notice": "Retraction notice",
    "concern_notice": "Expression of concern notice",
    "concern_linked": "Article with an expression of concern",
    "correction_notice": "Correction notice",
    "correction_linked": "Article with a correction",
    "republication": "Republished article",
    "missing_abstract": "No primary abstract",
    "empty_abstract": "Empty primary abstract",
}


def _signals(articles):
    flags = {p: set() for p in articles}
    related = {p: set() for p in articles}
    for pmid, article in articles.items():
        for term in article.get("publication_types", ()):
            label = _TYPES.get(term["label"].casefold())
            if label:
                flags[pmid].add(label)
        for link in article.get("publication_links", ()):
            pair = _RELATIONS.get(link["ref_type"])
            if not pair:
                continue
            own, other = pair
            flags[pmid].add(own)
            target = link["pmid"]
            if not target or target == pmid or not re.fullmatch(r"[1-9][0-9]*", target):
                continue
            related[pmid].add((target, other))
            if target in articles:
                flags[target].add(other)
                related[target].add((pmid, own))
    return flags, related


def _excluded(labels):
    return [flag for flag in labels if flag not in ("correction_linked", "republication")]


def editorial_policy(articles):
    """Derive exclusions and warnings from the whole dataset, including offline replay."""
    records = {row["pmid"]: row for row in articles}
    flags, _ = _signals(records)
    blocked = {pmid for pmid, labels in flags.items() if _excluded(labels)}
    corrected = {pmid for pmid, labels in flags.items() if "correction_linked" in labels}
    return blocked, corrected - blocked


def answer_warnings(partial_search, corrected_pmids):
    warnings = []
    if partial_search:
        warnings.append({"code": "incomplete_pubmed_search",
                         "message": "Incomplete PubMed search. Only the successful query supplied evidence."})
    for pmid in sorted(set(corrected_pmids)):
        warnings.append({"code": "linked_correction", "pmid": pmid,
                         "message": f"PMID {pmid} has a linked correction. Check it before relying on this article."})
    return warnings


def _version(article, flags, related):
    """Fingerprint editorial metadata separately from the text used by BGE."""
    identity = {
        "pmid": article["pmid"], "pmid_version": article.get("pmid_version"),
        "text_version_id": article["text_version"]["text_version_id"],
        "publication_status": article.get("publication_status"),
        "publication_types": sorted(row["label"] for row in article.get("publication_types", ())),
        "revised": [row["raw_components"] for row in article.get("dates", ())
                    if row["kind"] == "record:DateRevised"],
        "flags": flags, "related": related,
    }
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    return "pubmed-record-v1:" + hashlib.sha256(encoded).hexdigest()


def source_records(articles, searches):
    """Attach all one-based search ranks to the single fetched version per PMID."""
    records = {row["pmid"]: row for row in articles}
    flags, relations = _signals(records)
    result = {}
    for pmid, article in records.items():
        abstract = article["abstract_status"]
        if abstract != "present":
            flags[pmid].add(abstract + "_abstract")
        labels = [flag for flag in STATUS_LABELS if flag in flags[pmid]]
        related = [{"pmid": target, "status": status} for target, status in sorted(relations[pmid])]
        reasons = _excluded(labels)
        result[pmid] = {
            "pmid": pmid, "pmid_version": article.get("pmid_version"), "title": article.get("title"),
            "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/", "abstract_status": abstract,
            "flags": labels, "related": related, "eligible_for_answer": not reasons,
            "exclusion_reasons": reasons, "occurrences": [],
            "text_version_id": article["text_version"]["text_version_id"],
            "source_version_id": _version(article, labels, related),
        }
    for query_index, search in enumerate(searches, 1):
        for rank, pmid in enumerate(search.get("pmids", ()), 1):
            record = result[pmid]
            record["occurrences"].append({"query_index": query_index, "rank": rank,
                                          "source_version_id": record["source_version_id"]})
    if any(not row["occurrences"] for row in result.values()):
        raise ValueError("A PubMed source is missing its query membership")
    return list(result.values())
