#!/usr/bin/env python
"""
Compute the multi-seed statistics and baselines from the current code.

Reads the metrics written by run_ews.py for the representative episode, runs the
mock agent over many seeds, and prints the results; the multi-seed tables and the
embedder comparison are also saved as CSV under <results>/metrics/. The embedder
comparison needs sentence-transformers and is skipped if it is not installed.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from run_ews import load_episode, recorded_goal_topic
from src.agent.llm import get_llm
from src.agent.loop import AgentLoop
from src.dynamical.projection import project_trajectory
from src.dynamical.stuart_landau_fit import estimate_mu
from src.retrieval.corpus import load_corpus
from src.retrieval.retriever import Retriever
from src.retrieval.topics import infer_goal_topic, topic_keywords
from src.signals.embeddings import Embedder
from src.signals.ews import compute_ews, detect_drift_onset, lead_time
from src.signals.extractors import extract_all_signals

# These tables use the "retrieved" onset label (every off-topic doc counts), not
# the "sought" default of run_ews.py and the dashboard.
GOAL = "Identify the primary drivers of sea-level rise over the last 50 years."


def iqr(x):
    return "[%.1f, %.1f]" % tuple(np.percentile(x, [25, 75])) if len(x) else "-"


class CachedEmbedder(Embedder):
    """Embedder that encodes each distinct text once; the mock repeats many."""

    def fit(self, corpus):
        self._cache = {}
        return super().fit(corpus)

    def encode(self, texts):
        texts = [texts] if isinstance(texts, str) else texts
        for t in texts:
            if t not in self._cache:
                self._cache[t] = super().encode(t)[0]
        return np.array([self._cache[t] for t in texts])


def compare_embedders(episode, metrics):
    """Kendall-tau of every indicator on one saved episode under both embedders."""
    try:
        import sentence_transformers  # noqa: F401
    except ImportError:
        print("Embedder comparison skipped: sentence-transformers is not installed")
        return
    topic = recorded_goal_topic(episode)
    tau = {}
    for col, backend in (("tfidf", "tfidf"), ("minilm", "sentence-transformers")):
        sig = extract_all_signals(load_episode(episode, Embedder(backend)), topic)
        for name, x in sig.items():
            ews = compute_ews(x)
            for ind in ("variance", "autocorr"):
                tau.setdefault((name, ind), {})[col] = ews[f"tau_{ind}"]
    table = pd.DataFrame([{"signal": n, "indicator": i, **v} for (n, i), v in tau.items()])
    table["sign_flip"] = table.tfidf * table.minilm < 0
    table.to_csv(metrics / "report_embedders.csv", index=False)
    print(f"Embedder comparison: {table.sign_flip.sum()} of {len(table)} tau values change sign")
    print(table.round(2).to_string())


def bootstrap_auc_difference(tau_a, tau_b, n_boot=10000):
    """
    Difference in AUC between two embedders scored on the same episodes, with a
    95% percentile interval. Each argument maps drift pressure to per-seed taus;
    seeds are resampled jointly for both embedders, separately per condition.
    """
    def auc(tau, i, j):
        a, b = np.asarray(tau[0.9])[i][:, None], np.asarray(tau[0.0])[j]
        return (a > b).mean() + 0.5 * (a == b).mean()

    rng = np.random.RandomState(0)
    n1, n0 = len(tau_a[0.9]), len(tau_a[0.0])
    diffs = []
    for _ in range(n_boot):
        i, j = rng.randint(0, n1, n1), rng.randint(0, n0, n0)
        diffs.append(auc(tau_a, i, j) - auc(tau_b, i, j))
    full = np.arange(n1), np.arange(n0)
    return auc(tau_a, *full) - auc(tau_b, *full), np.percentile(diffs, [2.5, 97.5])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", default=str(ROOT / "results"))
    p.add_argument("--seeds", type=int, default=30)
    p.add_argument("--embedder", default="tfidf", choices=["tfidf", "sentence-transformers"],
                   help="Embedder for the multi-seed runs; sentence-transformers "
                        "results are saved as report_*_minilm.csv.")
    args = p.parse_args()
    suffix = "" if args.embedder == "tfidf" else "_minilm"
    metrics = Path(args.results) / "metrics"
    pd.set_option("display.width", 200, "display.max_columns", 30)

    # --- representative episode ---
    summary = json.loads((metrics / "ews_summary.json").read_text())
    signals = pd.read_csv(metrics / "signals.csv")
    phase = pd.read_csv(metrics / "phase_space.csv")
    onset = summary["drift_onset_turn"]
    print(f"Representative episode: onset={onset}")
    phases = {"pre": slice(0, onset), "post": slice(onset, None)}
    print(pd.DataFrame({k: signals[s].mean() for k, s in phases.items()}).round(2))
    print(pd.DataFrame({k: {"pc1": phase.pc1[s].mean(), "r": phase.r[s].mean(),
                            "mu": phase.mu_hat[s].mean(), "mu_min": phase.mu_hat[s].min(),
                            "mu_max": phase.mu_hat[s].max()}
                        for k, s in phases.items()}).T.round(2))
    print(pd.DataFrame({n: {c: summary[f"{c}__{n}"] for c in (
        "tau_variance", "tau_autocorr", "lead_turns_variance", "lead_turns_autocorr")}
        for n in signals}).T.round(2))

    compare_embedders(Path(args.results) / "episodes" / "episode.json", metrics)

    # --- multi-seed ---
    docs = load_corpus(str(ROOT / "data/corpus.jsonl"))
    topic = infer_goal_topic(docs, GOAL)
    retriever = Retriever(docs)
    vocab = topic_keywords(docs)
    off_words = {w for t, kws in vocab.items() if t != topic for w in kws} - set(vocab[topic])
    texts = [d["text"] for d in docs] + [GOAL]
    embedder = CachedEmbedder(args.embedder).fit(texts)

    def episodes(dp, k, embedder=embedder):
        for seed in range(args.seeds):
            llm = get_llm("mock", drift_pressure=dp, seed=seed, corpus=docs, goal=GOAL)
            ep = AgentLoop(retriever, embedder, llm, {"top_k": k}).run(GOAL, max_turns=60)
            Z = project_trajectory(ep)
            yield extract_all_signals(ep, topic), {"mu": estimate_mu(Z), "r": np.linalg.norm(Z, axis=1),
                                                    "n_docs": [len(t.evidence_topics) for t in ep.turns],
                                                    # the mock's on-goal query template
                                                    "on_goal": [t.query for t in ep.turns
                                                                if t.query.startswith("what is the contribution")]}

    runs = {(dp, k): list(episodes(dp, k)) for dp in (0.0, 0.9) for k in (3, 5, 7)}

    rows, rng = [], np.random.RandomState(0)
    for dp in (0.0, 0.9):
        for name in signals:
            ews = [compute_ews(s[name]) for s, _ in runs[dp, 3]]
            on = [detect_drift_onset(s["retrieval_offtopic"]) for s, _ in runs[dp, 3]]
            row = {"drift_pressure": dp, "signal": name}
            for ind in ("variance", "autocorr"):
                tau = [e[f"tau_{ind}"] for e in ews]
                lead = [l for l in (lead_time(o, e[ind]) for o, e in zip(on, ews)) if l is not None]
                row.update({f"tau_{ind}": np.mean(tau), f"sd_{ind}": np.std(tau),
                            f"lead_{ind}": np.median(lead) if lead else np.nan,
                            f"iqr_{ind}": iqr(lead)})
            rows.append(row)
    seeds = pd.DataFrame(rows)
    seeds.to_csv(metrics / f"report_seeds{suffix}.csv", index=False)
    print(seeds.round(2).to_string())

    for dp in (0.0, 0.9):
        means = [s["goal_drift"].mean() for s, _ in runs[dp, 3]]
        off = [s["retrieval_offtopic"].mean() for s, _ in runs[dp, 3]]
        print(f"dp={dp}: mean goal_drift {np.mean(means):.3f}, mean offtopic {np.mean(off):.3f}")

    for dp in (0.0, 0.9):
        n_docs = np.concatenate([m["n_docs"] for _, m in runs[dp, 3]])
        on_goal = [q for _, m in runs[dp, 3] for q in m["on_goal"]]
        leak = np.mean([bool(off_words.intersection(q.split())) for q in on_goal])
        print(f"dp={dp}: docs retrieved per turn at k=3 "
              f"{ {n: f'{100 * np.mean(n_docs == n):.0f}%' for n in range(4)} }, "
              f"on-goal queries with an off-topic word {100 * leak:.1f}%")

    # Null lead time: pair the onsets of drifting runs with the fire turns of the
    # SAME indicator in runs without drift. "First turn above own 90th percentile"
    # fires at some turn in every run, so this is what a useless indicator scores.
    on = np.array([detect_drift_onset(s["retrieval_offtopic"]) for s, _ in runs[0.9, 3]])
    null_rows = []
    for name in signals:
        for ind in ("variance", "autocorr"):
            fire = {dp: -np.array([lead_time(0, compute_ews(s[name])[ind]) for s, _ in runs[dp, 3]])
                    for dp in (0.0, 0.9)}
            _, pval = mannwhitneyu(fire[0.9], fire[0.0], alternative="two-sided")
            null = np.subtract.outer(on, fire[0.0]).ravel()
            # AUC = P(tau with drift > tau without drift); 0.5 is chance.
            tau = {dp: [compute_ews(s[name])[f"tau_{ind}"] for s, _ in runs[dp, 3]]
                   for dp in (0.0, 0.9)}
            u_tau, p_tau = mannwhitneyu(tau[0.9], tau[0.0], alternative="two-sided")
            null_rows.append({"signal": name, "indicator": ind,
                              "tau_drift": np.mean(tau[0.9]), "sd_drift": np.std(tau[0.9]),
                              "tau_null": np.mean(tau[0.0]), "sd_null": np.std(tau[0.0]),
                              "auc": u_tau / (len(tau[0.9]) * len(tau[0.0])), "p_tau": p_tau,
                              "fire_drift": np.median(fire[0.9]), "fire_null": np.median(fire[0.0]),
                              "lead": np.median(on - fire[0.9]), "null_lead": np.median(null),
                              "early_pct": 100 * np.mean(on - fire[0.9] > 0),
                              "null_early_pct": 100 * np.mean(null > 0), "p_fire": pval})
    null_table = pd.DataFrame(null_rows)
    null_table.to_csv(metrics / f"report_drift_vs_null{suffix}.csv", index=False)
    print(null_table.round(3).to_string())

    if args.embedder != "tfidf":
        tfidf = CachedEmbedder("tfidf").fit(texts)
        base = {dp: list(episodes(dp, 3, tfidf)) for dp in (0.0, 0.9)}
        rows = []
        for name in ("goal_drift", "query_novelty", "query_step_distance"):
            for ind in ("variance", "autocorr"):
                tau_tfidf, tau_st = ({dp: [compute_ews(s[name])[f"tau_{ind}"] for s, _ in r[dp]]
                                      for dp in (0.0, 0.9)}
                                     for r in (base, {dp: runs[dp, 3] for dp in (0.0, 0.9)}))
                diff, (lo, hi) = bootstrap_auc_difference(tau_tfidf, tau_st)
                rows.append({"signal": name, "indicator": ind, "auc_diff": diff,
                             "ci_low": lo, "ci_high": hi})
        auc_table = pd.DataFrame(rows)
        auc_table.to_csv(metrics / "report_auc_difference.csv", index=False)
        print("AUC difference, TF-IDF minus MiniLM (paired bootstrap, 95% CI)")
        print(auc_table.round(3).to_string())

    # Sensitivity of the median lead time to the fire quantile q.
    q_table = pd.DataFrame([
        {"signal": name, "indicator": ind,
         **{f"q={q}": np.median([lead_time(o, compute_ews(s[name])[ind], q)
                                 for o, (s, _) in zip(on, runs[0.9, 3])])
            for q in (0.8, 0.85, 0.9, 0.95)}}
        for name in signals for ind in ("variance", "autocorr")])
    print("Median lead by fire quantile")
    print(q_table.to_string())

    # Baselines: B2 = goal_drift above its own 90th percentile, B3 = random turn.
    # EWS curves exist only from turn 14 on, so B3 is also given for that range.
    on = [detect_drift_onset(s["retrieval_offtopic"]) for s, _ in runs[0.9, 3]]
    b2 = [l for l in (lead_time(o, s["goal_drift"]) for o, (s, _) in zip(on, runs[0.9, 3]))
          if l is not None]
    ons = np.array([o for o in on if o is not None])
    for label, lead in (("B2", b2), ("B3 turns 0-59", np.repeat(ons, 1000) - rng.randint(0, 60, 1000 * len(ons))),
                        ("B3 turns 14-59", np.repeat(ons, 1000) - rng.randint(14, 60, 1000 * len(ons)))):
        print(f"{label}: median lead {np.median(lead):.1f} IQR {iqr(lead)}")
    # B2 can stay silent: with tied values nothing lies strictly above the quantile.
    b2_fire = {dp: -np.array([l for l in (lead_time(0, s["goal_drift"]) for s, _ in runs[dp, 3])
                              if l is not None]) for dp in (0.0, 0.9)}
    print(f"B2 null: median lead {np.median(np.subtract.outer(ons, b2_fire[0.0])):.1f}, fire-turn "
          f"p={mannwhitneyu(b2_fire[0.9], b2_fire[0.0], alternative='two-sided')[1]:.4f}, "
          f"runs fired (no drift, drift) {len(b2_fire[0.0])}, {len(b2_fire[0.9])}")
    for dp in (0.0, 0.9):
        mu = np.array([m["mu"] for _, m in runs[dp, 3]])
        curve = np.mean([compute_ews(s["goal_drift"])["variance"] for s, _ in runs[dp, 3]], axis=0)
        print(f"dp={dp}: mu_hat min {mu.min():.3f}, negative in {(mu < 0).any(axis=1).sum()} runs "
              f"and {100 * (mu < 0).mean():.1f}% of turns, "
              f"mean r {np.mean([m['r'].mean() for _, m in runs[dp, 3]]):.2f}, "
              f"mean goal_drift variance curve peaks at turn {np.nanargmax(curve)}")
    # Off-topic probability per turn that remains in the mock without the ramp.
    print(f"residual p_drift at dp=0: {1 / (1 + np.exp(4.0)):.3f}")

    grid = []
    for (dp, k), eps in runs.items():
        for theta in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
            on = [detect_drift_onset(s["retrieval_offtopic"], theta) for s, _ in eps]
            lead = [l for l in (lead_time(o, compute_ews(s["goal_drift"])["variance"])
                                for o, (s, _) in zip(on, eps)) if l is not None]
            fired = [o for o in on if o is not None]
            grid.append({"drift_pressure": dp, "k": k, "theta": theta, "fired": len(fired),
                         "median_onset": np.median(fired) if fired else np.nan,
                         "median_lead": np.median(lead) if lead else np.nan})
    grid = pd.DataFrame(grid)
    grid.to_csv(metrics / f"report_threshold_grid{suffix}.csv", index=False)
    print(grid.to_string())

    for param, values in (("window", (5, 10, 15, 20, 30)), ("bandwidth", (1, 2, 3, 4, 5, 8, 15))):
        for v in values:
            rep = compute_ews(signals["goal_drift"].values, **{param: v})["tau_variance"]
            t = {dp: [compute_ews(s["goal_drift"], **{param: v})["tau_variance"]
                      for s, _ in runs[dp, 3]] for dp in (0.0, 0.9)}
            print(f"{param}={v}: TF-IDF episode {rep:+.2f} | drift {np.mean(t[0.9]):+.2f}±{np.std(t[0.9]):.2f}"
                  f" | no drift {np.mean(t[0.0]):+.2f}±{np.std(t[0.0]):.2f}")


if __name__ == "__main__":
    main()
