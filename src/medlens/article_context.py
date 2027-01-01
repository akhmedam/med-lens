"""Read one primary abstract from the exact dataset attached to a saved job."""

import re
from pathlib import Path

from .storage import is_link


class UnknownArticle(LookupError):
    """The PMID is outside the inspectable model context."""


def _doi(identifiers):
    values = {}
    for item in identifiers:
        value = item["value"]
        if (item["kind"] == "doi" and item["attributes"].get("ValidYN") != "N"
                and re.fullmatch(r"10\.[0-9]{4,9}/\S+", value)):
            values.setdefault(value.casefold(), value)
    return next(iter(values.values())) if len(values) == 1 else None


def load_article(run: Path, search: dict, pmid: str) -> dict:
    """Never use request data or manifest paths to locate files on disk."""
    from .parsing.dataset import load_dataset

    if not re.fullmatch(r"[1-9][0-9]*", pmid):
        raise UnknownArticle
    sources = [s for s in search["sources"] if s["pmid"] == pmid]
    if not sources or sources[0].get("eligible_for_answer") is not True:
        raise UnknownArticle
    directory = run / "dataset"
    if (len(sources) != 1 or is_link(run) or is_link(directory)
            or any(is_link(directory / name) for name in
                   ("manifest.json", "articles.jsonl", "source-manifest.json"))):
        raise ValueError("Invalid article storage")

    dataset = load_dataset(directory)
    if (dataset.manifest["dataset_id"] != search["dataset_id"]
            or dataset.manifest["source_snapshot_id"] != search["snapshot_id"]):
        raise ValueError("Dataset does not belong to this search")
    article = next((a for a in dataset.articles if a["pmid"] == pmid), None)
    if (article is None or article["text_version"]["text_version_id"] != sources[0]["text_version_id"]
            or (sources[0].get("title") and article["title"] != sources[0]["title"])):
        raise ValueError("Article version mismatch")

    abstract = article["abstract"] or {}
    sections = []
    for index, section in enumerate(abstract.get("sections", [])):
        raw = section["raw_text"]
        # The passage index uses the parser's single-space projection. Preserve
        # the source whitespace for display and never substitute another abstract.
        if section["index"] != index or " ".join(raw.split()) != section["text"]:
            raise ValueError("Article section mismatch")
        sections.append({"index": index, "label": section["label"] or section["nlm_category"],
                         "source_path": section["source_path"], "text": raw})
    return {"pmid": pmid, "text_version_id": article["text_version"]["text_version_id"],
            "title": article["title"], "doi": _doi(article["identifiers"]),
            "copyright": abstract.get("copyright"), "sections": sections}
