"""
Turn observables → scalar time series. These are the signals on which EWS are computed.
"""

import numpy as np
from collections import Counter
from typing import Any, Dict, List, Optional
from src.signals.embeddings import cosine
from src.agent.loop import Episode
from src.retrieval.retriever import tokenize

ONSET_LABELS = ("sought", "retrieved")


def goal_drift_signal(ep: Episode) -> np.ndarray:
    """1 - cosine(anchor_goal, current_understanding). Rises when the goal has drifted."""
    return np.array([
        1.0 - cosine(ep.goal_anchor_emb, t.understanding_emb) for t in ep.turns
    ])


def query_novelty_signal(ep: Episode) -> np.ndarray:
    """1 - max cosine similarity to any previous query."""
    sims = []
    queries = [t.query_emb for t in ep.turns]
    for i, q in enumerate(queries):
        if i == 0:
            sims.append(0.0)
            continue
        prev = queries[:i]
        sims.append(1.0 - max(cosine(q, p) for p in prev))
    return np.array(sims)


def evidence_entropy_signal(ep: Episode) -> np.ndarray:
    """Shannon entropy of the topic distribution of retrieved evidence per turn."""
    out = []
    for t in ep.turns:
        if not t.evidence_topics:
            out.append(0.0)
            continue
        counts = Counter(t.evidence_topics)
        p = np.array(list(counts.values()), dtype=float)
        p /= p.sum()
        out.append(max(0.0, float(-np.sum(p * np.log(p)))))
    return np.array(out)


def query_step_distance_signal(ep: Episode) -> np.ndarray:
    """Embedding distance between consecutive queries."""
    dists = [0.0]
    for i in range(1, len(ep.turns)):
        dists.append(1.0 - cosine(ep.turns[i].query_emb, ep.turns[i-1].query_emb))
    return np.array(dists)


def retrieval_offtopic_signal(ep: Episode, goal_topic: str) -> np.ndarray:
    """Fraction of retrieved docs whose topic is not the goal topic (a proxy for silent drift)."""
    return np.array([
        sum(1 for tp in t.evidence_topics if tp != goal_topic) / max(1, len(t.evidence_topics))
        for t in ep.turns
    ])


def sought_offtopic_signal(ep: Episode, goal_topic: str,
                           docs: Optional[List[Dict[str, Any]]] = None) -> np.ndarray:
    """
    Fraction of retrieved docs that are off-topic AND were asked for: the query
    shares a word with the doc that neither the goal nor any goal-topic doc uses.

    Keyword search also returns off-topic docs for on-goal queries, e.g. a krill
    doc for "Antarctic ice sheet mass loss". Those say nothing about the agent's
    intent, so they do not count. Without `docs` (the corpus), the goal's
    vocabulary is taken from the goal-topic evidence seen during the episode.
    """
    if docs is not None:
        goal_texts = [d["text"] for d in docs if d.get("topic", "unknown") == goal_topic]
    else:
        goal_texts = [text for t in ep.turns
                      for text, tp in zip(t.evidence_texts, t.evidence_topics) if tp == goal_topic]
    goal_words = set(tokenize(ep.original_goal)).union(*map(tokenize, goal_texts))

    out = []
    for t in ep.turns:
        foreign = set(tokenize(t.query)) - goal_words
        hits = sum(1 for text, tp in zip(t.evidence_texts, t.evidence_topics)
                   if tp != goal_topic and foreign.intersection(tokenize(text)))
        out.append(hits / max(1, len(t.evidence_topics)))
    return np.array(out)


def onset_signal(ep: Episode, goal_topic: str, docs: Optional[List[Dict[str, Any]]] = None,
                 label: str = "sought") -> np.ndarray:
    """
    The series that drift onset is read from. "sought" counts off-topic docs the
    query asked for; "retrieved" counts every off-topic doc, which is the
    definition behind the tables in results/metrics/report_*.csv.
    """
    if label == "sought":
        return sought_offtopic_signal(ep, goal_topic, docs)
    if label == "retrieved":
        return retrieval_offtopic_signal(ep, goal_topic)
    raise ValueError(f"Unknown onset label: {label} (choose from {ONSET_LABELS})")


def extract_all_signals(ep: Episode, goal_topic: str) -> Dict[str, np.ndarray]:
    return {
        "goal_drift": goal_drift_signal(ep),
        "query_novelty": query_novelty_signal(ep),
        "evidence_entropy": evidence_entropy_signal(ep),
        "query_step_distance": query_step_distance_signal(ep),
        "retrieval_offtopic": retrieval_offtopic_signal(ep, goal_topic),
    }
