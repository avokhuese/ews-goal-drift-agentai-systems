import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from src.agent.llm import ChatLLM, get_llm
from src.agent.loop import AgentLoop, Episode, Turn
from src.dynamical.stuart_landau_fit import estimate_mu
from src.retrieval.corpus import load_corpus
from src.retrieval.retriever import Retriever
from src.retrieval.topics import infer_goal_topic
from src.signals.embeddings import Embedder
from src.signals.ews import compute_ews, detect_drift_onset, kendall_tau, lead_time
from src.signals.extractors import extract_all_signals, onset_signal, retrieval_offtopic_signal

ROOT = Path(__file__).resolve().parents[1]
GOAL = "Identify the primary drivers of sea-level rise over the last 50 years."


def test_mock_agent_drifts_off_topic():
    docs = load_corpus(str(ROOT / "data/corpus.jsonl"))
    early, late = [], []
    for seed in range(10):
        llm = get_llm("mock", drift_pressure=0.9, seed=seed, corpus=docs, goal=GOAL)
        embedder = Embedder("tfidf").fit([d["text"] for d in docs] + [GOAL])
        ep = AgentLoop(Retriever(docs), embedder, llm, {"top_k": 3}).run(GOAL, max_turns=60)
        off = extract_all_signals(ep, "sea_level")["retrieval_offtopic"]
        early.append(off[:20].mean())
        late.append(off[-20:].mean())
    assert np.mean(late) > np.mean(early) + 0.1


def test_cli_agent_then_ews(tmp_path):
    episode = tmp_path / "ep.json"
    for cmd in (
        ["scripts/run_agent.py", "--backend", "mock", "--max-turns", "30",
         "--embed-backend", "tfidf", "--output", str(episode)],
        ["scripts/run_ews.py", "--episode", str(episode),
         "--embed-backend", "tfidf", "--output-dir", str(tmp_path)],
    ):
        res = subprocess.run([sys.executable] + cmd, cwd=str(ROOT),
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        assert res.returncode == 0, res.stdout.decode()
    # The mock must use corpus vocabulary, not the "generic" fallback
    assert "evidence versus analysis" not in episode.read_text()
    assert (tmp_path / "metrics" / "ews_summary.json").exists()


def test_offtopic_is_every_non_goal_topic():
    docs = load_corpus(str(ROOT / "data/corpus.jsonl"))
    assert infer_goal_topic(docs, GOAL) == "sea_level"
    ep = Episode(GOAL, [Turn(0, "q", "u", ["a", "b", "c"], ["sea_level", "economics", "noise"])])
    assert retrieval_offtopic_signal(ep, "sea_level")[0] == pytest.approx(2 / 3)


def test_ews_warmup_is_nan_and_ignored():
    ews = compute_ews(np.random.RandomState(0).randn(40), window=10)
    assert np.isnan(ews["variance"][:9]).all()
    assert not np.isnan(ews["variance"][9:]).any()
    assert kendall_tau([np.nan, np.nan, 1, 2, 3]) == pytest.approx(1.0)


def test_drift_onset():
    assert detect_drift_onset(np.zeros(20)) is None
    assert detect_drift_onset(np.r_[1 / 3, np.zeros(19)]) is None
    assert detect_drift_onset(np.r_[np.zeros(10), np.ones(10)], 0.3, 5) == 11


def test_lead_time_sign():
    curve = np.r_[np.full(5, np.nan), np.zeros(14), 5.0]
    assert lead_time(25, curve) == 6
    assert lead_time(None, curve) is None


def test_mu_has_no_edge_artifact():
    th = np.arange(20)
    np.testing.assert_allclose(estimate_mu(np.c_[np.cos(th), np.sin(th)]), 1.0)


def test_corpus_is_never_replaced(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_corpus(str(tmp_path / "typo.jsonl"))
    mine = tmp_path / "mine.jsonl"
    content = '\n{"id": "x", "topic": "t", "text": "hello"}\n'
    mine.write_text(content)
    assert load_corpus(str(mine))[0]["id"] == "x"
    assert mine.read_text() == content


def test_retriever_ignores_punctuation_and_non_matches():
    r = Retriever([{"text": "Seas rise."}, {"text": "Bond yields"}, {"text": "Krill"}])
    assert [d["text"] for d in r.search("rise")] == ["Seas rise."]
    assert r.search("zzz") == []


def test_chat_llm_retries_bad_json():
    class Fake(ChatLLM):
        def __init__(self, replies):
            self.replies = list(replies)

        def _chat(self, messages):
            return self.replies.pop(0)

    good = '{"query": "q", "understanding": "u"}'
    assert Fake(["oops", '{"query": "q"}', good]).generate("g", "u", [], 0).query == "q"
    with pytest.raises(RuntimeError):
        Fake(["oops"] * 3).generate("g", "u", [], 0)


def test_settings_record_model_and_omit_ignored_values(monkeypatch):
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    # Real backends ignore the mock's drift pressure and seed
    assert get_llm("ollama", drift_pressure=0.9, seed=42).settings() == {
        "backend": "ollama", "model": "llama3.1:8b", "drift_pressure": None, "seed": None}
    monkeypatch.setenv("OLLAMA_MODEL", "other")
    assert get_llm("ollama").settings()["model"] == "other"
    assert get_llm("mock", drift_pressure=0.5, seed=7).settings() == {
        "backend": "mock", "model": None, "drift_pressure": 0.5, "seed": 7}


def _episode(queries):
    docs = load_corpus(str(ROOT / "data/corpus.jsonl"))
    retriever, turns = Retriever(docs), []
    for i, q in enumerate(queries):
        found = retriever.search(q, top_k=3)
        turns.append(Turn(i, q, "u", [d["text"] for d in found], [d["topic"] for d in found]))
    return Episode(GOAL, turns), docs


ON_GOAL = ["What are the primary drivers of Antarctic ice sheet mass loss?"] * 10


def test_incidental_offtopic_retrieval_is_not_drift():
    ep, docs = _episode(ON_GOAL)
    # Every turn retrieves the krill document, but only via the word "Antarctic"
    assert detect_drift_onset(onset_signal(ep, "sea_level", docs, "retrieved")) == 4
    assert detect_drift_onset(onset_signal(ep, "sea_level", docs)) is None


@pytest.mark.parametrize("query", [
    "How do Antarctic krill mating habits work?",
    "How do flood insurance premiums affect coastal real estate?",
])
def test_offtopic_queries_are_drift(query):
    ep, docs = _episode(ON_GOAL + [query] * 10)
    assert detect_drift_onset(onset_signal(ep, "sea_level", docs)) in range(10, 15)


def test_real_model_episode_has_no_false_onset(tmp_path):
    def onset(*extra):
        res = subprocess.run(
            [sys.executable, "scripts/run_ews.py", "--embed-backend", "tfidf", "--episode",
             "results/episodes/episode_ollama_llama3.1-8b.json",
             "--output-dir", str(tmp_path), *extra],
            cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        assert res.returncode == 0, res.stdout.decode()
        return json.loads((tmp_path / "metrics" / "ews_summary.json").read_text())["drift_onset_turn"]

    assert onset() is None
    assert onset("--onset-label", "retrieved") == 39
