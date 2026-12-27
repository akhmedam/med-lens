"""Replay fictional abstracts with known result and context positions, completely offline."""

import json
from types import SimpleNamespace

from medlens.generation.context import ContextConfig, build_context
from medlens.generation.quotes import quote_catalog, resolve_quote
from medlens.generation.request_contexts import verify_context_sources
from medlens.generation.study_evidence import study_evidence


class CharacterTokenizer:
    def encode(self, text, **kwargs):
        return list(text)


# Each target is a sentence ordinal in the fixture, independent of the
# production splitter. Window coordinates are section-local [start, end).
def fixtures():
    methods = "Eighty adults were randomized to agent R or placebo."
    null = "At week 8, the primary outcome showed no difference between groups (95% CI -1 to 1)."
    adverse = "Symptoms worsened."
    yield "overlap", [
        [("METHODS", [methods], [], {0: "context"}),
         ("RESULTS", [null, adverse], [(0, 49), (33, None)], {0: "result", 1: "result"})],
        [("RESULTS", ["At 3 months, scores fell."], [], {0: "result"}),
         ("METHODS", ["Participants were assigned to R or S."], [], {0: "context"})],
        [("RESULTS", ["Scores did not improve."], [], {0: "result"})],
    ]
    yield "repeated", [
        [("RESULTS", ["Group α improved.", adverse, adverse], [(0, 40), (10, None)],
          {0: "result", 1: "result", 2: "result"})],
    ]
    filler = ["Other details were reported."] * 180
    yield "long", [
        [("RESULTS", [*filler, null], [(0, 500), (480, 950), (950, 4900), (4900, None)],
          {len(filler): "result"}),
         ("METHODS", [methods, "Children were excluded."], [], {0: "context", 1: "context"})],
    ]
    yield "missing", [
        [("RESULTS", ["The score remained unchanged."], [], {0: "result"})],
        [(None, ["Scores declined."], [], {0: "result"})],
        [("METHODS", [methods], [], {0: "context"})],
    ]


def inputs(papers):
    articles, windows, scores, targets = {}, [], [], {}
    for number, paper in enumerate(papers, 1):
        pmid = str(number)
        sections = []
        metadata = {"pmid": pmid, "title": f"Fixture {pmid}", "provenance": {"record_index": number}}
        version = f"v{pmid}"
        for index, (label, sentences, slices, labels) in enumerate(paper):
            text = " ".join(sentences)
            path = f"./Abstract/AbstractText[{index + 1}]"
            sections.append({"index": index, "label": label, "text": text, "source_path": path})
            offset = 0
            for n, sentence in enumerate(sentences):
                end = offset + len(sentence)
                if n in labels:
                    targets[(pmid, index, offset, end)] = labels[n]
                offset = end + 1
            for start, end in slices or [(0, None)]:
                end = len(text) if end is None else end
                windows.append({**metadata, "window_id": f"w{len(windows)}", "text_version_id": version,
                                "kind": "abstract", "section_index": index, "section_label": label,
                                "source_path": path, "char_start": start, "char_end": end, "text": text[start:end]})
                scores.append(0.95 - len(windows) / 100)
        articles[pmid] = {**metadata, "abstract": {"sections": sections}, "text_version": {"text_version_id": version}}
    manifest = {"dataset_id": "fiction", "articles_sha256": "fixture"}
    dataset = SimpleNamespace(articles=list(articles.values()), manifest=manifest)
    return SimpleNamespace(dataset=dataset, window_manifest={**manifest, "artifact_id": "fixture-windows"},
                           windows=windows, articles=articles, scores=scores), targets


def pack(index, *, mode="study-passages", articles=3, budget=4000):
    return build_context(index.dataset, index.window_manifest, index.windows, list(index.articles),
                         index.scores, CharacterTokenizer(), {"purpose": "offline-fixture"},
                         config=ContextConfig(selection_mode=mode, max_articles=articles, evidence_tokens=budget))


def measure(index, targets, **options):
    context = pack(index, **options)
    verify_context_sources(context, index)
    if context["config"]["selection_mode"] == "study-passages":
        study_evidence(context, index, CharacterTokenizer())
    catalog = quote_catalog(context, CharacterTokenizer())["catalog"]
    positions = set()
    for qid in catalog:
        proof = resolve_quote(context, catalog, qid)
        span, = proof["matches"]
        positions.add((proof["pmid"], proof["section_index"], span["char_start"], span["char_end"]))
    return {key: sum(label == key and position in positions for position, label in targets.items())
            for key in ("result", "context")} | {"verified": len(catalog)}


def compare():
    for name, papers in fixtures():
        index, targets = inputs(papers)
        yield {"case": name, "targets": {key: list(targets.values()).count(key) for key in ("result", "context")},
               "day_one": measure(index, targets, mode="results-methods", articles=1),
               "three_windows_policy": measure(index, targets, mode="results-methods"),
               "study_passages": measure(index, targets)}


if __name__ == "__main__":
    print(json.dumps(list(compare()), indent=2))
