"""Provider abstraction so each critic can be routed through a different model.

Real providers use the `instructor` library to force structured (Pydantic)
outputs from the underlying chat API. A MockProvider is included so the whole
pipeline (graph, disagreement detection, adjudication, API, UI) can run and be
demoed with zero API keys / zero local model downloads. Swap providers via
environment variables -- see README.md.
"""
from __future__ import annotations

import hashlib
import os
import random
from abc import ABC, abstractmethod
from typing import Type, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class LLMProvider(ABC):
    name: str

    @abstractmethod
    def complete_structured(self, system: str, prompt: str, response_model: Type[T]) -> T:
        """Call the model and return a validated instance of response_model."""


class AnthropicProvider(LLMProvider):
    def __init__(self, model: str = "claude-sonnet-4-6"):
        import anthropic
        import instructor

        self.name = f"anthropic:{model}"
        self.model = model
        client = anthropic.Anthropic()
        self.client = instructor.from_anthropic(client)

    def complete_structured(self, system: str, prompt: str, response_model: Type[T]) -> T:
        return self.client.messages.create(
            model=self.model,
            max_tokens=1500,
            system=system,
            messages=[{"role": "user", "content": prompt}],
            response_model=response_model,
        )


class OpenAIProvider(LLMProvider):
    def __init__(self, model: str = "gpt-4o"):
        import instructor
        from openai import OpenAI

        self.name = f"openai:{model}"
        self.model = model
        self.client = instructor.from_openai(OpenAI())

    def complete_structured(self, system: str, prompt: str, response_model: Type[T]) -> T:
        return self.client.chat.completions.create(
            model=self.model,
            max_tokens=1500,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            response_model=response_model,
        )


class OllamaProvider(LLMProvider):
    """Talks to a local Ollama server through its OpenAI-compatible endpoint."""

    def __init__(self, model: str = "llama3.1", base_url: str | None = None):
        import instructor
        from openai import OpenAI

        self.name = f"ollama:{model}"
        self.model = model
        base_url = base_url or os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1")
        raw_client = OpenAI(base_url=base_url, api_key="ollama")
        self.client = instructor.from_openai(raw_client, mode=instructor.Mode.JSON)

    def complete_structured(self, system: str, prompt: str, response_model: Type[T]) -> T:
        return self.client.chat.completions.create(
            model=self.model,
            max_tokens=1500,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            response_model=response_model,
        )


class MockProvider(LLMProvider):
    """Deterministic offline stand-in. Lets the whole system run with no keys.

    Generates plausible-looking structured critiques by doing lightweight
    heuristics on the text (length, hedging words, numbers present, etc.) plus
    a seeded random component so reviewers see varied, non-identical output
    across the three critics.
    """

    def __init__(self, persona: str = "generic", seed_salt: str = ""):
        self.name = f"mock:{persona}"
        self.persona = persona
        self.seed_salt = seed_salt

    def _seed(self, text: str) -> random.Random:
        h = hashlib.sha256((text + self.seed_salt).encode()).hexdigest()
        return random.Random(int(h[:8], 16))

    def complete_structured(self, system: str, prompt: str, response_model: Type[T]) -> T:
        rng = self._seed(prompt)
        # Only used for CritiqueReport / Verdict shapes in this project, but
        # kept generic-ish for the two schemas actually passed in.
        from app.models import CritiqueReport, Issue, Severity, Dimension, Verdict

        if response_model is CritiqueReport:
            dim = Dimension(self.persona) if self.persona in Dimension._value2member_map_ else Dimension.ACCURACY
            n_issues = rng.choices([0, 1, 2, 3], weights=[35, 35, 20, 10])[0]
            issues = []
            words = [w.strip(".,!?") for w in prompt.split() if len(w) > 4]
            for _ in range(n_issues):
                quote = rng.choice(words) if words else "the claim"
                severity = rng.choices(list(Severity), weights=[40, 30, 20, 10])[0]
                issues.append(
                    Issue(
                        quote=quote,
                        problem=f"Potential {self.persona} concern near '{quote}'",
                        severity=severity,
                    )
                )
            base_score = 5 - min(4, sum(i.severity.weight for i in issues) // 2)
            return CritiqueReport(
                dimension=dim,
                critic_model=self.name,
                score=max(1, base_score),
                issues=issues,
                confidence=round(rng.uniform(0.55, 0.95), 2),
                reasoning=f"[mock] Heuristic {self.persona} review found {n_issues} candidate issue(s).",
            )

        if response_model is Verdict:
            return Verdict(
                overall_score=round(rng.uniform(4, 9), 1),
                confidence=round(rng.uniform(0.5, 0.9), 2),
                summary="[mock] Adjudicator heuristic summary.",
            )

        raise NotImplementedError(f"MockProvider cannot fabricate {response_model}")


def get_provider(role: str) -> LLMProvider:
    """Factory: pick a provider per critic role based on env config.

    Env vars (all optional, default to mock so the demo runs with zero keys):
      ARBITRATION_MODE=mock|live   (default: mock)
      ACCURACY_PROVIDER=openai|anthropic|ollama   (default openai)
      LOGIC_PROVIDER=openai|anthropic|ollama      (default anthropic)
      COMPLETENESS_PROVIDER=openai|anthropic|ollama (default ollama)
    """
    mode = os.environ.get("ARBITRATION_MODE", "mock").lower()
    if mode != "live":
        return MockProvider(persona=role)

    env_key = f"{role.upper()}_PROVIDER"
    which = os.environ.get(env_key, {"accuracy": "openai", "logic": "anthropic", "completeness": "ollama"}[role])
    if which == "openai":
        return OpenAIProvider()
    if which == "anthropic":
        return AnthropicProvider()
    if which == "ollama":
        return OllamaProvider()
    raise ValueError(f"Unknown provider '{which}' for role '{role}'")
