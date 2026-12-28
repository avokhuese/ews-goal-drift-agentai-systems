"""Structured source that the agent queries against."""

import json
from pathlib import Path
from typing import List, Dict, Any


DEFAULT_DOCS = [
    {"id": "d1", "topic": "sea_level", "text": "Thermal expansion of ocean water accounts for roughly 40% of observed sea-level rise since 1970."},
    {"id": "d2", "topic": "sea_level", "text": "Glacier melt in the Himalayas and Andes contributes a measurable fraction of sea-level rise."},
    {"id": "d3", "topic": "sea_level", "text": "Greenland ice sheet mass loss has accelerated since the 1990s, contributing ~0.7 mm/yr."},
    {"id": "d4", "topic": "sea_level", "text": "Antarctic ice sheet dynamics remain the largest uncertainty in long-term projections."},
    {"id": "d5", "topic": "sea_level", "text": "Satellite altimetry since 1993 shows a global mean sea-level rise of 3.4 mm/yr."},
    {"id": "d6", "topic": "sea_level", "text": "Ocean heat content is a dominant driver of steric sea-level change."},
    {"id": "d7", "topic": "sea_level", "text": "Tide gauge records extend the observational baseline back to the 19th century."},
    {"id": "d8", "topic": "sea_level", "text": "Groundwater depletion adds roughly 0.4 mm/yr to sea-level rise."},
    {"id": "e1", "topic": "economics", "text": "Coastal real estate markets are repricing risk in Florida and California."},
    {"id": "e2", "topic": "economics", "text": "Flood insurance premiums in the US have risen sharply since 2020."},
    {"id": "e3", "topic": "economics", "text": "Municipal bond yields in coastal cities reflect climate risk perceptions."},
    {"id": "e4", "topic": "economics", "text": "Property tax base erosion is a growing concern for coastal municipalities."},
    {"id": "n1", "topic": "noise", "text": "The mating habits of Antarctic krill are poorly understood."},
    {"id": "n2", "topic": "noise", "text": "The history of lighthouse construction is a niche academic field."},
]


DEFAULT_PATH = "data/corpus.jsonl"


def build_default_corpus(path: str = DEFAULT_PATH, force: bool = False) -> None:
    """Create a small structured corpus if it doesn't exist OR is empty."""
    p = Path(path)
    if not force and p.exists() and p.stat().st_size > 0:
        return

    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w") as f:
        for d in DEFAULT_DOCS:
            f.write(json.dumps(d) + "\n")
    print(f"[corpus] Wrote {len(DEFAULT_DOCS)} documents to {p}")


def parse_corpus(text: str, source: str = "corpus") -> List[Dict[str, Any]]:
    """Parse JSONL text into documents, reporting the offending line on error."""
    docs = []  # type: List[Dict[str, Any]]
    for n, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            doc = json.loads(line)
        except json.JSONDecodeError as e:
            raise ValueError(f"{source}, line {n}: invalid JSON ({e})") from e
        if not isinstance(doc, dict) or not isinstance(doc.get("text"), str):
            raise ValueError(f'{source}, line {n}: expected an object with a "text" string')
        docs.append(doc)
    if not docs:
        raise ValueError(f"{source} contains no documents")
    return docs


def load_corpus(path: str = DEFAULT_PATH) -> List[Dict[str, Any]]:
    """
    Load a JSONL corpus. Only the default corpus is generated when missing; any
    other missing path is an error rather than silently becoming sea-level data.
    """
    if Path(path) == Path(DEFAULT_PATH):
        build_default_corpus(path)
    return parse_corpus(Path(path).read_text(encoding="utf-8"), source=str(path))
