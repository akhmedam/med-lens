"""Choose a bounded evidence set from the existing BGE results, without model calls."""

from collections import Counter
import re

from .mvp import SELECTION_POLICY, SOURCE_LIMITS
from .source_integrity import editorial_policy


OMISSION_REASONS = {
    "article_limit": "Article limit for quotation selection",
    "no_excerpt": "No complete excerpt fit the evidence budget",
    "input_limit": "Prompt token limit",
    "schema_limit": "Quotation schema limit",
}
# Relative safeguards for this shortlist, not calibrated relevance probabilities.
MAX_SCORE_DROP = 0.10
TOPIC_MARGIN = 0.05
SELECTION_REASONS = {
    "similarity": "BGE similarity",
    "new_topic": "Additional topic",
    "ineligible": "Publication excluded",
    "missing_abstract": "No primary abstract",
    "empty_abstract": "Empty primary abstract",
    "score_gap": "Outside the similarity range",
    "source_limit": "Source limit reached",
}
_QUOTED = re.compile(r'"(?:[^"\\]|\\.)*"|“[^“”]*”|\([^()]*\)')
_SEPARATOR = re.compile(r",\s+(?:(?:and|or)\s+)?|\s+(?:and|or)\s+", re.I)
_QUALIFIER = re.compile(r"\s+(?:for|among|in|on|during)\s+", re.I)
_TITLE_BREAK = re.compile(r"[,;:!?().]|\s+[-–—]\s+|\b(?:and|or|on|for|in|of|to|with|among|versus|vs|from|by)\b", re.I)
_GENERIC = frozenset(
    "a an the of for effect effects impact efficacy influence association associations effectiveness "
    "systematic review reviews meta analysis meta-analysis trial trials controlled randomised randomized "
    "study studies cohort intervention interventions results clinical evidence risk factors patients "
    "humans human male female adults adult aged young children adolescent participants population "
    "cross sectional prospective retrospective observational treatment outcomes primary secondary".split())


def _key(text):
    return " ".join(re.findall(r"[\w]+(?:[-+][\w]+)*\+?", text.casefold()))


def _parts(text):
    """Split coordinated terms without splitting quoted phrases, parentheses or doses."""
    masked = _QUOTED.sub(lambda match: "█" * len(match.group()), text)
    separators = list(_SEPARATOR.finditer(masked))
    if separators:
        # A leading qualifier attaches to the following list, as in
        # "exercise for depression and anxiety".
        qualifier = _QUALIFIER.search(masked, 0, separators[0].start())
        if qualifier:
            return _parts(text[qualifier.end():])
    end = len(text)
    if separators:
        qualifier = _QUALIFIER.search(masked, separators[-1].end())
        if qualifier:
            end = qualifier.start()
    starts = [0] + [m.end() for m in separators]
    ends = [m.start() for m in separators] + [end]
    return [text[start:stop].strip(' "“”') for start, stop in zip(starts, ends)]


def planned_topics(plan):
    """Use only the planner's topic, comparison and coordinated outcomes."""
    topics = _parts(plan["topic"]["text"])
    if plan.get("comparison"):
        topics.extend(_parts(plan["comparison"]["text"]))
    outcomes = _parts(plan["outcome"]["text"]) if plan.get("outcome") else []
    if len(outcomes) > 1:
        if len(topics) == 1 and plan["intent"] != "focused":
            topics = []
        topics.extend(outcomes)
    if len(topics) == 1 and plan["intent"] != "focused":
        return []
    unique = {}
    for term in topics:
        key = _key(term)
        if key:
            unique.setdefault(key, term)
    return list(unique.values()) if len(unique) > 1 or plan["intent"] == "focused" else []


def _metadata(article):
    for row in article.get("keywords", ()):
        yield "keyword", row["label"]
    for row in article.get("mesh_headings", ()):
        term = row["descriptor"]
        if term.get("attributes", {}).get("MajorTopicYN") == "Y":
            yield "mesh", term["label"]


def _suggestions(article, ignored):
    """Bounded literal labels, never an inferred list of effective interventions."""
    candidates = list(_metadata(article))
    candidates.extend(("title", part.strip()) for part in _TITLE_BREAK.split(article.get("title") or ""))
    seen = set()
    for field, term in candidates:
        key = _key(term)
        words = set(key.split())
        if (key in seen or len(term) > 80 or len(key.split()) > 4 or not words - ignored
                or not any(c.isalpha() for c in key) or (field == "title" and words & _GENERIC)):
            continue
        seen.add(key)
        yield {"topic": term, "field": field}


def _mentions(article, topics):
    fields = [("title", article.get("title") or ""), *_metadata(article)]
    fields.extend(("abstract", row["text"]) for row in (article.get("abstract") or {}).get("sections", ()))
    normalized = [(name, " " + _key(text) + " ") for name, text in fields]
    for topic in topics:
        term = " " + _key(topic) + " "
        for field, text in normalized:
            if term in text:
                yield {"topic": topic, "field": field}
                break


def select_evidence(plan, hits, articles):
    """Select within top-k. Preserve every input position and all earlier PubMed provenance."""
    limit = SOURCE_LIMITS[plan["intent"]]
    if len({hit["pmid"] for hit in hits}) != len(hits):
        raise ValueError("Evidence ranking requires unique PMIDs")
    topics = planned_topics(plan)
    suggest = not topics and plan["intent"] != "focused"
    ignored = _GENERIC.union(_key(plan["question"]).split())
    blocked, _ = editorial_policy(articles.values())
    candidates = []
    pool = []
    for hit in hits:
        pmid = hit["pmid"]
        article = articles[pmid]
        row = {"pmid": pmid, "dense_rank": hit.get("dense_rank", hit["rank"]),
               "score": hit["score"], "matches": [], "added_topics": []}
        candidates.append(row)
        if pmid in blocked:
            row["reason"] = "ineligible"
        elif article.get("abstract_status") in ("missing", "empty") and not article.get("full_text"):
            row["reason"] = article["abstract_status"] + "_abstract"
        else:
            pool.append(row)

    best = max((row["score"] for row in pool), default=0.0)
    remaining = []
    for row in pool:
        if row["score"] < best - MAX_SCORE_DROP:
            row["reason"] = "score_gap"
            continue
        article = articles[row["pmid"]]
        row["matches"] = list(_suggestions(article, ignored) if suggest else _mentions(article, topics))
        remaining.append(row)

    # Each source contributes at most one vote per normalized label even if
    # the title, author keywords and MeSH all contain the same phrase.
    frequency = Counter(_key(m["topic"]) for row in remaining for m in row["matches"])
    selected, covered, counts = [], {}, Counter()
    while remaining and len(selected) < limit:
        # Keep the strongest first result. On subsequent picks, prefer a new
        # topic only among near neighbors. Dense order settles exact ties.
        leader = max(remaining, key=lambda row: (row["score"], -row["dense_rank"]))
        margin = TOPIC_MARGIN if selected else 0.0
        nearby = [row for row in remaining if row["score"] >= leader["score"] - margin]

        def priority(row):
            novel = {_key(m["topic"]) for m in row["matches"]} - covered.keys()
            if suggest:
                # Avoid rewarding long keyword lists. Repeated terms take
                # priority, then unique ones, then the original BGE order.
                gain = 2 if any(frequency[key] > 1 for key in novel) else int(bool(novel))
            else:
                gain = len(novel)
            return (gain, row["score"], -row["dense_rank"])

        chosen = max(nearby, key=priority)
        remaining.remove(chosen)
        for match in chosen["matches"]:
            label = match["topic"]
            counts[_key(label)] += 1
            if _key(label) not in covered:
                covered[_key(label)] = label
                chosen["added_topics"].append(label)
        selected.append(chosen["pmid"])
        chosen.update(selection_rank=len(selected), reason="new_topic" if chosen is not leader else "similarity")
    for row in remaining:
        row["reason"] = "source_limit"

    missing = [topic for topic in topics if _key(topic) not in covered]
    status = "insufficient" if missing or not selected else ("mentions_found" if topics else "unknown")
    keywords = [{"topic": covered[key], "article_count": count}
                for key, count in counts.most_common()] if suggest else []
    return {"policy": SELECTION_POLICY, "source_limit": limit, "selected_pmids": selected, "candidates": candidates,
            "topic_origin": "question" if topics else ("suggested" if covered else "unavailable"),
            "planned_topics": topics, "keywords": keywords, "unmatched_topics": missing,
            "covered_topics": [row["topic"] for row in keywords] if suggest else list(covered.values()),
            "coverage_status": status}
