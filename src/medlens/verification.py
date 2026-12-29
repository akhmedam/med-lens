"""Source identity and public exclusion reasons. No model or retrieval imports."""

REASONS = {
    "integrity": "Citation identity or source text could not be verified.",
    "population": "The requested population was not established.",
    "age": "The specified age was not established.",
    "intervention": "The requested intervention or exposure was not established.",
    "comparison": "The requested comparison was not established.",
    "endpoint": "The result did not establish the requested outcome.",
    "timing": "The specified time was not established in the result.",
    "quantity": "The cited evidence does not establish a reported number.",
    "unsupported_terms": "The wording includes details missing from the cited passages.",
    "unbound_observation": "The observation combines details from different results.",
    "conflict": "The wording omits differences between results.",
    "null_result": "A null or nonsignificant result was lost.",
    "direction": "The reported direction does not match the cited result.",
    "causality": "An association was presented as an intervention effect.",
    "uncertainty": "The wording overstates the certainty of the result.",
}


def selected_results(claims, evidence):
    """Join each citation by ID, PMID, version and position, including repeated text."""
    catalog = {}
    for study in evidence["studies"]:
        for passage in study["passages"]:
            key = passage["quote_id"]
            if key in catalog:
                raise ValueError("Duplicate quote ID")
            catalog[key] = study, passage
    seen, results = set(), {}
    for claim in claims:
        pmid, scope = claim["source_article_id"], claim["scope_quote_id"]
        citations = claim["citations"]
        ids = [c["quote_id"] for c in citations]
        findings = ids[1:] if scope else ids
        if (not findings or (scope and ids[0] != scope)
                or findings != claim.get("finding_quote_ids", findings)
                or claim["text"] != " ".join(c["quote"] for c in citations)):
            raise ValueError("Incomplete or changed claim")
        for citation in citations:
            key = citation["quote_id"]
            study, row = catalog[key]
            if (key in seen or pmid != study["pmid"] or citation["pmid"] != pmid
                    or citation["text_version_id"] != study["text_version_id"]
                    or citation["matches"] != [{k: row[k] for k in ("char_start", "char_end")}]
                    or any(citation[k] != row[k] for k in ("citation_id", "quote", "section_index", "source_path"))):
                raise ValueError("Selected quote differs from catalog")
            seen.add(key)
            if key == scope:
                continue
            if row["role"] == "study_context":
                raise ValueError("Setup-only finding")
            results[key] = {"pmid": pmid, "quote": row["quote"], "null_language": row["null_language"],
                            "setup": citations[0]["quote"] if scope else None,
                            "cautions": [c["code"] for c in claim.get("scope_cautions", [])]}
    return results


def verification_notes(answer):
    """Render only fixed labels, reason messages and references from the catalog."""
    verification = answer.get("verification", {})
    if verification.get("citation_status") == "invalid":
        yield REASONS["integrity"]
    for row in verification.get("excluded", []):
        yield ("Quotation " + row["quote_id"] + " withheld from the answer. "
               + " ".join(REASONS[r] for r in row["reasons"]) + " See /evidence.")
    packet = answer.get("synthesis", {})
    for row in packet.get("withheld", []):
        label = "Finding" if row["stage"] == "finding" else "Summary"
        yield (label + " withheld (" + ", ".join(row["quote_ids"]) + "). "
               + " ".join(REASONS[r] for r in row["reasons"]))
    if packet.get("status") == "partial" and packet["summary"] is None:
        yield "The overall summary was withheld. The remaining findings are shown separately."
