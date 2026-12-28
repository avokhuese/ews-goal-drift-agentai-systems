# Early-Warning Signals for Critical Transitions in Agentic AI Systems: A Negative Result on a Controlled Testbed

## Project Summary

Multi-turn LLM agents that query sources, retrieve evidence, and revise their
understanding can drift from their original goal. This prototype tests whether
that drift can be anticipated with classical early-warning signals (EWS). It
extracts five observables per turn (goal drift, query novelty, query step
distance, evidence entropy, retrieval off-topicness), computes rolling variance,
lag-1 autocorrelation, skewness and their Kendall-τ trends, and estimates an
effective Stuart–Landau parameter from the PCA-projected trajectory. A corpus-aware mock
LLM lets drift be switched off, which gives a null condition.

Main findings, over 30 seeds with and 30 without drift (TF-IDF embeddings unless
stated):

- The drift onset label fires in 30/30 drifting and 2/30 non-drifting runs.
- Rising goal-drift variance, the textbook precursor, fires a median of 6.5
  turns *after* onset. With MiniLM embeddings we detect no difference in
  timing between the two conditions.
- Seven of ten indicators have a positive median lead time, but none fires
  significantly earlier than without drift after correction, so lead times need a
  no-drift null.
- The variance trend of query novelty separates the two conditions (AUC 0.86),
  but only in retrospect, and not reliably with MiniLM (AUC 0.63, p = 0.085).

## Install

```bash
pip install -r requirements.txt
cp .env.example .env    # optional: backend, model and API key settings
```

`.env` is loaded by the scripts and the dashboard; real environment variables
take precedence over it.

## Run

```bash
# End to end. Default: mock LLM, TF-IDF embeddings, no API key needed
python scripts/run_full_prototype.py

# Better embeddings
EMBED_BACKEND=sentence-transformers python scripts/run_full_prototype.py

# Dashboard
streamlit run app.py
```

Or in two steps, from the repository root:

```bash
# Produce one episode
python scripts/run_agent.py \
    --goal "Identify the primary drivers of sea-level rise over the last 50 years." \
    --max-turns 60 --backend mock --seed 42 \
    --output results/episodes/episode_seed42.json

# Analyze it
python scripts/run_ews.py \
    --episode results/episodes/episode_seed42.json \
    --output-dir results \
    --window 15 --detrend gaussian --bandwidth 4.0

# Swap embedder without re-running the agent (episode JSON is embedder-agnostic)
EMBED_BACKEND=sentence-transformers python scripts/run_ews.py \
    --episode results/episodes/episode_seed42.json \
    --output-dir results_st

# Real LLM (openai or ollama)
LLM_BACKEND=openai OPENAI_API_KEY=sk-... python scripts/run_agent.py \
    --max-turns 40 --output results/episodes/episode_openai.json
python scripts/run_ews.py --episode results/episodes/episode_openai.json

# Local model with Ollama (OLLAMA_MODEL defaults to llama3.1:8b)
ollama pull llama3.1:8b
LLM_BACKEND=ollama python scripts/run_agent.py \
    --output results/episodes/episode_ollama.json
```

The episode file records the backend and model. Drift pressure and seed only
affect the mock LLM and are saved as `null` for real models, whose runs cannot
be repeated exactly.

### Example episode with a real model

`results/episodes/episode_ollama_llama3.1-8b.json` is one 60-turn run with
`llama3.1:8b`. All 60 queries stayed on sea-level rise and its causes, and no
drift onset is reported. The earlier `retrieved` onset label gave a false alarm
at turn 39: queries about the Antarctic ice sheet kept retrieving an off-topic
document on Antarctic krill, which matches on the word "Antarctic". One episode
without a comparison group says nothing about whether the early-warning signals
work on real agents.

```bash
python scripts/run_ews.py \
    --episode results/episodes/episode_ollama_llama3.1-8b.json --output-dir results_ollama
```

## Custom corpus

One JSON object per line with `text` and `topic`. The goal's topic is inferred by
keyword overlap and every other topic counts as off-topic; override it with
`--goal-topic` if the inference is wrong:

```bash
python scripts/run_agent.py --corpus data/artificial_intelligence.jsonl \
    --goal "How should machine learning models be evaluated?" --goal-topic evaluation --output ep.json
python scripts/run_ews.py --episode ep.json
```

## Reading the output

- **Drift onset**: first turn where the 5-turn rolling mean of the off-topic
  fraction exceeds 0.30 (see `configs/default.yaml`); `None` if it never does.
  A document counts if it is not about the goal topic and the query asked for it,
  that is, they share a word that neither the goal nor any goal-topic document
  uses. `--onset-label retrieved` counts every off-topic document instead. The
  rule is lexical: it cannot see drift towards subjects missing from the corpus.
- **EWS curves** are empty (NaN) until a full window of turns is available.
- **Lead time** is positive when the indicator fired before onset. It uses a
  quantile over the whole episode, and Gaussian detrending is two-sided, so both
  are retrospective measures rather than online detection.

## Reproduce the statistics

The findings above and the `report_*.csv` tables use the `retrieved` onset label.
The `sought` default fires in 30/30 drifting and 1/30 non-drifting runs, and
goal-drift variance still fires after onset (median 4.5 turns, TF-IDF).
To rebuild the single-episode files that `report_stats.py` reads, pass
`--onset-label retrieved` to `run_ews.py`.

```bash
python scripts/report_stats.py   # also writes results/metrics/report_*.csv
```

The TF-IDF vs. `all-MiniLM-L6-v2` comparison needs `sentence-transformers` (the
model is downloaded on first use) and is skipped if the package is not installed.
If it hangs on the CPU, set `OMP_NUM_THREADS=1`.

To repeat the multi-seed tables with MiniLM (saved as `report_*_minilm.csv`)
and the bootstrap interval for the AUC difference (`report_auc_difference.csv`):

```bash
python scripts/report_stats.py --embedder sentence-transformers
```

## Tests

```bash
pytest
```
