"""
LLM backend abstraction.

- "mock": corpus-aware, deterministic. Derives its vocabulary from the loaded
  corpus so changing the corpus changes the queries. Simulates a goal-driven
  agent whose latent "drift pressure" ramps up over turns.
- "openai": real LLM via OpenAI Chat Completions.
- "ollama": local LLM.

The mock backend is what makes this prototype reproducible offline; when you
plug in a real LLM, the agent loop and signal extraction are unchanged.
"""

import os
import json
import math
import random
import hashlib
from dataclasses import dataclass
from typing import List, Optional, Dict, Any

from src.retrieval.topics import extract_keywords, infer_goal_topic, topic_keywords

@dataclass
class LLMResponse:
    query: str
    understanding: str


class BaseLLM:
    backend = None
    # Only set by backends that use them, so saved runs never list ignored settings
    model = None
    drift_pressure = None
    seed = None

    def settings(self) -> Dict[str, Any]:
        """Backend settings that shaped the run, for saving with the episode."""
        return {
            "backend": self.backend,
            "model": self.model,
            "drift_pressure": self.drift_pressure,
            "seed": self.seed,
        }

    def generate(self, original_goal, understanding, evidence, turn, max_turns=60):
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Mock LLM: corpus-aware, drift-pressured
# ---------------------------------------------------------------------------
class MockLLM(BaseLLM):
    """
    Corpus-aware mock agent.

    Vocabulary is extracted from the corpus. The "primary" topic is inferred
    from the original goal (via keyword overlap); everything else is treated
    as an off-topic attractor. As `drift_pressure` ramps up over turns, more
    off-topic terms leak into queries and the understanding drifts.

    Because the vocabulary comes from the corpus, changing the JSONL changes
    the queries on the next run.
    """

    backend = "mock"

    def __init__(self, drift_pressure: float = 0.9, seed: int = 42,
                 corpus: Optional[List[Any]] = None, goal: str = ""):
        self.drift_pressure = drift_pressure
        self.seed = seed
        self.rng = random.Random(seed)

        if corpus:
            self.topic_keywords = topic_keywords(corpus)
            self.primary_topic = infer_goal_topic(corpus, goal)
            self.off_topics = [t for t in self.topic_keywords if t != self.primary_topic]
        else:
            # Fallback vocab so the mock still runs without a corpus
            self.topic_keywords = {
                "generic": ["evidence", "data", "analysis", "signal", "trend"]
            }
            self.primary_topic = "generic"
            self.off_topics = ["generic"]

        self.corpus_fingerprint = self._fingerprint(corpus or [])

    # ---------------------------------------------------------- vocab
    @staticmethod
    def _fingerprint(corpus: list) -> str:
        if not corpus:
            return "empty"
        h = hashlib.md5(json.dumps(corpus, sort_keys=True).encode()).hexdigest()
        return h[:8]

    # ---------------------------------------------------------- dynamics
    def _mu(self, turn: int, max_turns: int) -> float:
        """Effective bifurcation parameter: negative (stable) → positive (drifted)."""
        return -1.0 + 2.0 * (turn / max_turns) * self.drift_pressure

    # ---------------------------------------------------------- generate
    def generate(self, original_goal, understanding, evidence, turn, max_turns=60):
        mu = self._mu(turn, max_turns)
        p_drift = 1.0 / (1.0 + math.exp(-4.0 * mu))
        oscillation = 0.5 * math.sin(2.0 * turn) * max(0.0, mu)

        primary_kws = self.topic_keywords.get(self.primary_topic) or ["evidence"]

        off_kws: list[str] = []
        for t in self.off_topics:
            off_kws.extend(self.topic_keywords.get(t, []))
        if not off_kws:
            off_kws = primary_kws

        # Occasionally boost the vocabulary with words pulled from the current
        # retrieved evidence so the agent's phrasing tracks the corpus too.
        evidence_kws: list[str] = []
        for e in (evidence or [])[-3:]:
            evidence_kws.extend(extract_keywords(e, top_n=4))

        if self.rng.random() < p_drift + oscillation * 0.2:
            a = self.rng.choice(off_kws)
            b = self.rng.choice(primary_kws)
            query = f"how does {a} relate to {b}"
            understanding = (
                f"The goal may actually concern {a}, with {b} as a secondary factor."
            )
        else:
            pool = list(dict.fromkeys(primary_kws + evidence_kws)) or primary_kws
            a, b = self.rng.sample(pool, k=min(2, len(pool)))
            query = f"what is the contribution of {a} versus {b}"
            understanding = f"{a} and {b} are the main drivers."

        return LLMResponse(query=query, understanding=understanding)


# ---------------------------------------------------------------------------
# Real LLM backends
# ---------------------------------------------------------------------------
class ChatLLM(BaseLLM):
    """Shared prompt building and reply validation for real chat backends."""

    max_attempts = 3

    def _chat(self, messages: List[Dict[str, str]]) -> str:
        """Send the messages and return the raw reply text."""
        raise NotImplementedError

    @staticmethod
    def _parse(content: Optional[str]) -> LLMResponse:
        data = json.loads(content or "")
        if not isinstance(data, dict):
            raise ValueError("reply is not a JSON object")
        for key in ("query", "understanding"):
            if not isinstance(data.get(key), str) or not data[key].strip():
                raise ValueError(f"reply has no usable '{key}'")
        return LLMResponse(query=data["query"], understanding=data["understanding"])

    def generate(self, original_goal, understanding, evidence, turn, max_turns=60):
        from src.agent.prompts import SYSTEM_PROMPT, QUERY_TEMPLATE
        prompt = QUERY_TEMPLATE.format(
            original_goal=original_goal,
            understanding=understanding,
            k=min(5, len(evidence)),
            evidence="\n".join(f"- {e}" for e in evidence[-5:]) or "(none yet)",
        )
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        # Models occasionally return malformed JSON; don't lose a long episode to it.
        for attempt in range(1, self.max_attempts + 1):
            content = self._chat(messages)
            try:
                return self._parse(content)
            except ValueError as e:  # includes json.JSONDecodeError
                error = e
                print(f"[{self.__class__.__name__}] turn {turn}: bad reply "
                      f"(attempt {attempt}/{self.max_attempts}): {e}")
        raise RuntimeError(f"No valid reply on turn {turn} after "
                           f"{self.max_attempts} attempts") from error


class OpenAILLM(ChatLLM):
    backend = "openai"

    def __init__(self, model: str = None):
        from openai import OpenAI
        self.client = OpenAI()
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    def _chat(self, messages):
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            response_format={"type": "json_object"},
            temperature=0.7,
        )
        return resp.choices[0].message.content


class OllamaLLM(ChatLLM):
    backend = "ollama"

    def __init__(self, model: str = None):
        import requests
        self._requests = requests
        self.model = model or os.getenv("OLLAMA_MODEL", "llama3.1:8b")

    def _chat(self, messages):
        r = self._requests.post(
            "http://localhost:11434/api/chat",
            json={"model": self.model, "messages": messages,
                  "format": "json", "stream": False},
            timeout=300,
        )
        r.raise_for_status()
        return r.json()["message"]["content"]


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------
def get_llm(backend: str = None, **kwargs) -> BaseLLM:
    backend = backend or os.getenv("LLM_BACKEND", "mock")
    if backend == "mock":
        allowed = {"drift_pressure", "seed", "corpus", "goal"}
        return MockLLM(**{k: v for k, v in kwargs.items() if k in allowed})
    if backend == "openai":
        return OpenAILLM()
    if backend == "ollama":
        return OllamaLLM()
    raise ValueError(f"Unknown LLM backend: {backend}")
