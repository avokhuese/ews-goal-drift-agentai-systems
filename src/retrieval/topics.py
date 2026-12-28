"""Which corpus topic is the goal about? Every other topic counts as off-topic."""

import re
from collections import Counter
from typing import Any, Dict, List

STOPWORDS = {
    "the","a","an","of","in","on","to","and","or","is","are","was","were",
    "be","been","has","have","had","it","its","this","that","these","those",
    "for","by","with","as","at","from","which","who","what","how","when",
    "where","why","can","could","should","would","may","might","will","do",
    "does","did","not","no","than","then","also","such","into","over",
    "under","about","between","after","before","during","through","very",
    "more","most","some","any","all","each","other","only","own","same",
    "so","too","but","if","because","while","using","used","one","two",
}


def extract_keywords(text: str, top_n: int = 12) -> List[str]:
    words = re.findall(r"[a-zA-Z][a-zA-Z\-]{2,}", (text or "").lower())
    return [w for w, _ in Counter(w for w in words if w not in STOPWORDS).most_common(top_n)]


def topic_keywords(docs: List[Dict[str, Any]]) -> Dict[str, List[str]]:
    """Deduplicated keywords per topic label, in corpus order."""
    out = {}  # type: Dict[str, List[str]]
    for doc in docs:
        kws = extract_keywords(doc.get("text", ""), top_n=10)
        out.setdefault(doc.get("topic", "unknown"), []).extend(kws)
    return {t: list(dict.fromkeys(kws)) for t, kws in out.items()}


def infer_goal_topic(docs: List[Dict[str, Any]], goal: str) -> str:
    """Topic whose keywords overlap most with the goal; the largest topic if none do."""
    goal_kws = set(extract_keywords(goal, top_n=15))
    scores = {t: len(goal_kws.intersection(kws)) for t, kws in topic_keywords(docs).items()}
    best = max(scores, key=scores.get)
    if scores[best] == 0:
        best = Counter(d.get("topic", "unknown") for d in docs).most_common(1)[0][0]
    return best
