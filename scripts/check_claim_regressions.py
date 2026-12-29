"""Replay selected passages from four documented scope errors against exact PubMed versions."""

import argparse
import json
from pathlib import Path

from medlens.generation.claim_scope import question_gaps
from medlens.generation.context import section_sentence_spans
from medlens.ingestion.pubmed import PubMedClient
from medlens.parsing.pubmed import parse_pubmed_xml
from medlens.question_plan import require_plan

ARCHIVE = Path(__file__).resolve().parents[1] / "docs/experiments/usefulness-research.json"
# Section and sentence indices reconstructed from the archived rationales.
# These check the documented mistakes, not a byte-for-byte model replay.
CASES = {
    "v2c03": ("40819648", "comparison", (1, 0), [(2, 4)]),
    "v2c05": ("28456509", "endpoint", (1, 0), [(2, 5)]),
    "v2c14": ("35412005", "endpoint", (1, 0), [(2, 2), (2, 3)]),
    "v2c17": ("20844148", "endpoint", (0, 4), [(0, 6)]),
}


def check(xml):
    queries = {q["query_id"]: q for q in json.loads(ARCHIVE.read_bytes())["confirmation"]["queries"]}
    records = list(parse_pubmed_xml(xml))
    articles = {a.pmid: a for a in records}
    if len(articles) != len(records) or set(articles) != {case[0] for case in CASES.values()}:
        raise ValueError("Expected exactly the four distinct archived PMIDs")
    checks = []
    for case, (pmid, expected, setup, results) in CASES.items():
        article = articles[pmid]
        query = queries[case]
        card = query["cards"][0]
        if card["pmid"] != pmid or card["text_version_ids"] != [article.text_version.text_version_id]:
            raise ValueError(f"{case} source changed. Check the archived version before replaying.")
        plan = require_plan(query["question"])
        sentences = {(s.index, i): s.text[span["char_start"]:span["char_end"]]
                     for s in article.abstract.sections for i, span in enumerate(section_sentence_spans(s.text))}
        for position in results:
            reasons = question_gaps(plan, sentences[setup], sentences[position])
            if expected not in reasons:
                raise ValueError(f"{case} {position} missed the {expected} mismatch")
            checks.append({"case": case, "pmid": pmid, "position": position, "reasons": reasons})
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--xml", type=Path, help="Local EFetch response for the four PMIDs")
    source.add_argument("--fetch", action="store_true", help="Request the four PMIDs from PubMed")
    args = parser.parse_args()
    xml = PubMedClient().fetch([case[0] for case in CASES.values()]).body if args.fetch else args.xml.read_bytes()
    print(json.dumps(check(xml), indent=2))


if __name__ == "__main__":
    main()
