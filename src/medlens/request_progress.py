"""Bounded search counters for a running request, independent of model output."""

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class Progress:
    """Opt into counts without changing two-argument runner callbacks."""
    update: Callable

    def __call__(self, stage, status):
        self.update(stage, status, None)


def publish(progress, stage, status, counts):
    if isinstance(progress, Progress):
        progress.update(stage, status, counts)
    elif progress:
        progress(stage, status)


def search_counts(source, plan):
    """Project only complete, consistent counts in the original query order.

    Accept live search metadata in the child and recheck the projection against
    the admitted plan in the service. Missing progress must not fail the job.
    """
    if not isinstance(source, dict):
        return None
    fetched = source.get("fetched_article_count")
    queries = source.get("queries")
    if (type(fetched) is not int or fetched < 0 or not isinstance(queries, list)
            or len(queries) != len(plan["queries"])):
        return None
    rows, counts = [], []
    for query, planned in zip(queries, plan["queries"]):
        if not isinstance(query, dict):
            return None
        if query.get("status") == "failed":
            rows.append({"status": "failed"})
            continue
        total, count = query.get("total_count"), query.get("returned_count")
        if (query.get("status") != "complete" or type(total) is not int or type(count) is not int
                or not 0 <= count <= min(planned["candidate_limit"], total) or total > 2**53 - 1):
            return None
        counts.append(count)
        rows.append({"status": "complete", "total_count": total, "returned_count": count})
    if not counts or not max(counts) <= fetched <= sum(counts):
        return None
    return {"fetched_article_count": fetched, "queries": rows}
