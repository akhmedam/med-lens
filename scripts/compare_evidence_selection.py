"""Replay fictional, labeled rankings. No models, network or relevance labels in selection."""

import json
from pathlib import Path

from medlens.evidence_ranking import select_evidence
from medlens.question_plan import require_plan

FIXTURES = Path(__file__).resolve().parents[1] / "benchmarks" / "evidence-selection-v1.json"


def compare(case):
    articles, hits, labels = {}, [], {}
    for rank, (pmid, score, title, abstract, topics) in enumerate(case["papers"], 1):
        articles[pmid] = {"pmid": pmid, "title": title, "abstract_status": "missing" if abstract is None else "present",
                          "abstract": {"sections": [{"text": abstract}]} if abstract else None}
        hits.append({"pmid": pmid, "rank": rank, "score": score})
        labels[pmid] = set(topics)
    result = select_evidence(require_plan(case["question"]), hits, articles)
    # The previous generation path already skipped missing abstracts.
    eligible = [hit["pmid"] for hit in hits if articles[hit["pmid"]]["abstract_status"] == "present"]
    chosen = result["selected_pmids"]

    def metrics(pmids):
        covered = set().union(*(labels[p] for p in pmids))
        return {"pmids": pmids, "topics_covered": len(covered.intersection(case["topics"])),
                "topics_total": len(case["topics"]), "relevant": sum(bool(labels[p]) for p in pmids),
                "selected": len(pmids)}

    return {"case": case["case"], "first_eligible": metrics(eligible[:1]),
            "dense_same_size": metrics(eligible[:len(chosen)]), "coverage_aware": metrics(chosen)}


def benchmark():
    cases = [compare(row) for row in json.loads(FIXTURES.read_bytes())]
    totals = {}
    for method in ("first_eligible", "dense_same_size", "coverage_aware"):
        counts = {key: sum(case[method][key] for case in cases)
                  for key in ("topics_covered", "topics_total", "relevant", "selected")}
        totals[method] = {**counts, "topic_coverage": counts["topics_covered"] / counts["topics_total"],
                          "precision": counts["relevant"] / counts["selected"] if counts["selected"] else None}
    return {"inputs": "fictional articles, fixed similarity scores and hand-specified fixture labels",
            "totals": totals, "cases": cases}


if __name__ == "__main__":
    print(json.dumps(benchmark(), indent=2))
