"""BM25 retrieval over the structured corpus."""

import re
from typing import List, Dict, Any
from rank_bm25 import BM25Okapi

from src.retrieval.topics import STOPWORDS


def tokenize(text: str) -> List[str]:
    """
    Lowercase content words: no punctuation, so "rise." matches "rise", and no
    stopwords, so a query's "what is the ... of" does not match unrelated documents.
    """
    return [w for w in re.findall(r"\w+(?:[-.]\w+)*", text.lower()) if w not in STOPWORDS]


class Retriever:
    def __init__(self, docs: List[Dict[str, Any]]):
        if not docs:
            raise ValueError(
                "Retriever received an empty corpus. "
                "Check data/corpus.jsonl — it may be empty or missing."
            )
        self.docs = docs
        self.tokenized = [tokenize(d["text"]) for d in docs]
        # Filter out zero-length tokenized docs (would break avgdl)
        self.tokenized = [toks if toks else ["<empty>"] for toks in self.tokenized]
        self.bm25 = BM25Okapi(self.tokenized)

    def search(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """Top-k documents sharing at least one token with the query (may be empty)."""
        q = tokenize(query)
        scores = self.bm25.get_scores(q)
        terms = set(q)
        matches = [i for i, toks in enumerate(self.tokenized) if terms.intersection(toks)]
        idx = sorted(matches, key=lambda i: -scores[i])[:top_k]
        return [self.docs[i] for i in idx]
