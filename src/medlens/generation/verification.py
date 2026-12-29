"""Verify the selection before the second call and before any answer checkpoint."""

from ..mvp import VERIFICATION_POLICY
from ..verification import selected_results
from .claim_scope import question_gaps
from .quotes import quote_catalog, resolve_quote
from .study_evidence import study_evidence

_EARLY_BLOCKS = {
    "outcome_time_not_established": "timing",
    "requested_stopping_comparison_not_established": "comparison",
    "intervention_given_to_all_groups": "comparison",
    "intervention_is_cointervention": "intervention",
    "different_addon_dose_regimen": "intervention",
    "progression_target_not_established": "endpoint",
    "prevention_population_for_established_condition": "population",
}


def verify_selection(answer, plan, context, evidence, index, tokenizer):
    """Resolve the whole selection first. Only scope exclusions are recoverable per result."""
    check = {"policy": VERIFICATION_POLICY, "citation_status": "not_checked",
             "excluded": [], "independent_validation": False}
    answer["verification"] = check
    # The earlier source guard may stop a study before the selector runs.
    for study in evidence["studies"]:
        pmid = study["pmid"]
        blocks = answer.get("scope_checks", {}).get(pmid, {}).get("blocks", [])
        reasons = sorted({_EARLY_BLOCKS[b["code"]] for b in blocks if b["code"] in _EARLY_BLOCKS})
        if reasons:
            check["excluded"].extend({"quote_id": p["quote_id"], "pmid": pmid, "reasons": reasons}
                                     for p in study["passages"] if p["role"] != "study_context")
    if answer["status"] != "partial":
        if answer.get("validation_error", {}).get("code") in ("selection_quotes", "selection_article",
                                                            "selection_scope", "selection_result_role"):
            check["citation_status"] = "invalid"
        return
    try:
        if (not answer["claims"] or answer["quote_identity_verified"] is not True
                or answer["context_id"] != context["context_id"]
                or answer["quote_catalog_sha256"] != evidence["catalog_sha256"]
                or evidence != study_evidence(context, index, tokenizer)):
            raise ValueError("Invalid source catalog")
        catalog = quote_catalog(context, tokenizer)["catalog"]
        results = selected_results(answer["claims"], evidence)
        for claim in answer["claims"]:
            if not claim["finding_quote_ids"]:
                raise ValueError("Empty result")
            for c in claim["citations"]:
                if c != resolve_quote(context, catalog, c["quote_id"]):
                    raise ValueError("Invalid citation")
    except (ValueError, KeyError, TypeError, IndexError):
        check["citation_status"] = "invalid"
        answer.update(claims=[], status="validation_failed", quote_identity_verified=False, reason="integrity")
        return

    check["citation_status"] = "exact"
    keep = set()
    for key, row in results.items():
        gaps = question_gaps(plan, row["setup"] or "", row["quote"])
        if gaps:
            check["excluded"].append({"quote_id": key, "pmid": row["pmid"], "reasons": gaps})
        else:
            keep.add(key)
    visible = []
    for claim in answer["claims"]:
        required = answer["scope_checks"][claim["source_article_id"]]["primary_null_requirement"]
        if not set(required["required_finding_quote_ids"]) <= keep:
            # Never keep only a positive secondary result when the primary
            # null finding can no longer be shown with it.
            continue
        ids = [q for q in claim["finding_quote_ids"] if q in keep]
        if ids:
            citations = [c for c in claim["citations"] if c["quote_id"] in [claim["scope_quote_id"], *ids]]
            visible.append({**claim, "finding_quote_ids": ids, "citations": citations,
                            "text": " ".join(c["quote"] for c in citations)})
    answer["claims"] = visible
    if not visible:
        answer.update(status="insufficient_evidence", reason="requested-scope-unconfirmed")
