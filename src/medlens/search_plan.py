"""Build a bounded PubMed search from a local question plan, without model or I/O."""

import re

from .mvp import (DEFAULT_CANDIDATE_LIMIT, MAX_CANDIDATE_LIMIT, MIN_CANDIDATE_LIMIT,
                  REQUEST_CLEANUP_RESERVE_SECONDS, REQUEST_DELIVERY_RESERVE_SECONDS,
                  REQUEST_TIMEOUT_SECONDS)
from .pubmed_query import plan_query
from .question_plan import QuestionScopeError, plan_question

BATCH_SIZE = 200
REVIEW_EXPRESSION = "(systematic[sb] OR meta-analysis[pt])"
WORK_SECONDS = REQUEST_TIMEOUT_SECONDS - REQUEST_CLEANUP_RESERVE_SECONDS - REQUEST_DELIVERY_RESERVE_SECONDS

# Handle presentation suffixes as well as the prefixes already isolated by the
# question planner. Never strip a bare number, dose, marker name or quoted title.
_FORMAT = re.compile(
    r"(?:[,;]?\s+(?:please\s+)?(?:in (?:a )?(?:table|bullet points)|"
    r"(?:as|in) (?:a )?(?:ranked |numbered )?list|(?:\(with (?:citations|references)\)|with (?:citations|references))|"
    r"(?:and )?cite (?:the |your )?sources|ranked by (?:strength of )?evidence|"
    r"(?:list |give (?:me )?)?(?:the )?top\s+(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)"
    r"(?: (?:items|results|only))?))+$", re.I)
_HAS_DESIGN = re.compile(
    r"\b(?:systematic reviews?|meta[- ]analys(?:is|es)|RCTs?|clinical trials?|cohort studies|"
    r"randomi[sz]ed (?:controlled )?trials?|observational studies)\b|\[(?:pt|sb|publication type)\]", re.I)


def _terms(scope):
    """Retain the ordered, verbatim content spans, avoiding overlapping cues."""
    spans = [scope[key] for key in ("topic", "population", "comparison", "outcome") if scope[key]]
    # Age, dose and study restrictions may lie outside a field. Time and date
    # cues outside fields remain local rather than inventing publication filters.
    for cue in scope["constraints"]:
        if cue["kind"] in {"time_window", "date"}:
            continue
        # A detached "not" would change "do not improve sleep" to "not sleep".
        outcome = scope["outcome"]
        if (cue["kind"] == "negation" and outcome and cue["char_end"] < outcome["char_start"]
                and scope["topic"]["char_end"] <= cue["char_start"]):
            cue = {**cue, "char_end": outcome["char_start"]}
        spans.append(cue)
    ranges = []
    for span in sorted(spans, key=lambda s: s["char_start"]):
        start, end = span["char_start"], span["char_end"]
        if ranges and start <= ranges[-1][1]:
            ranges[-1] = (ranges[-1][0], max(end, ranges[-1][1]))
        else:
            ranges.append((start, end))
    text = " ".join(scope["question"][start:end] for start, end in ranges)
    return _FORMAT.sub("", " ".join(text.split())).strip(" ,;")


def _allocation(term, purpose, limit, reviews):
    # Allocate only after eliminating redundant expressions. A tiny budget
    # always keeps the primary search, with a second slot when possible.
    if limit == 1 or not reviews:
        return [(purpose, term, limit)]
    secondary = max(1, (limit * 30 + 50) // 100)
    return [(purpose, term, limit - secondary),
            ("systematic_reviews_and_meta_analyses", f"({term}) AND {REVIEW_EXPRESSION}", secondary)]


def _query(scope, purpose, term, size):
    preserved, local = [], []
    normalized = " " + re.sub(r"[\s(),;]+", " ", term.casefold()) + " "
    for cue in scope["constraints"]:
        literal = re.sub(r"[\s(),;]+", " ", cue["text"].casefold())
        # Even an exact override may not preserve the question's constraints.
        destination = preserved if " " + literal + " " in normalized else local
        destination.append(cue)
    return {"purpose": purpose, "term": term, "candidate_limit": size,
            "preserved_constraints": preserved, "local_only_constraints": local}


def plan_search(scope, *, limit=DEFAULT_CANDIDATE_LIMIT, override=None):
    """Return a server-derived plan. No string from a client-supplied plan is accepted."""
    if scope["status"] != "ready":
        raise QuestionScopeError(scope)
    if type(limit) is not int or not MIN_CANDIDATE_LIMIT <= limit <= MAX_CANDIDATE_LIMIT:
        raise ValueError(f"Candidate limit must be between {MIN_CANDIDATE_LIMIT} and {MAX_CANDIDATE_LIMIT}.")
    lexical = plan_query(scope["question"], override)
    broad = scope["intent"] in {"overview", "ranked_list"}
    if override is not None:
        purpose, term = "explicit", override
    elif broad:
        purpose, term = "topic", _terms(scope)
    else:
        purpose, term = "focused", _FORMAT.sub("", lexical["submitted_query"])
        if re.match(r"how (?:effective|safe) (?:is|are)\b", term, re.I):
            term = _terms(scope)
    if not term.strip():
        raise ValueError("No searchable topic remains. Please name a topic or intervention.")
    reviews = broad and override is None and not _HAS_DESIGN.search(term)
    queries = [_query(scope, *row) for row in _allocation(term, purpose, limit, reviews)]
    fetches = (limit + BATCH_SIZE - 1) // BATCH_SIZE
    return {"schema_version": 1, "queries": queries,
            "budget": {"candidate_limit": limit, "max_search_requests": len(queries),
                       "max_fetch_requests": fetches, "max_http_attempts": 3 * (len(queries) + fetches),
                       "timeout_seconds": REQUEST_TIMEOUT_SECONDS, "work_seconds": WORK_SECONDS}}


def primary_query_plan(question, override, search_plan):
    """Keep the original single-query audit record when its expression is unchanged."""
    lexical = plan_query(question, override)
    term = search_plan["queries"][0]["term"]
    if term == lexical["submitted_query"]:
        return lexical
    return {**lexical, "method": "local-question-spans-v1", "submitted_query": term,
            "query_transformations": [{"rule": "select-search-terms", "before": question, "after": term}],
            "limitations": "Primary search only. See search_plan for additional expressions and local-only "
                           "constraints. Matching words do not guarantee scientific relevance."}


def preview_search(question, *, limit=DEFAULT_CANDIDATE_LIMIT, pubmed_query=None):
    """Extend the offline preview without sending any requests for a non-ready question."""
    scope = plan_question(question)
    search = plan_search(scope, limit=limit, override=pubmed_query) if scope["status"] == "ready" else None
    return {**scope, "search_plan": search}
