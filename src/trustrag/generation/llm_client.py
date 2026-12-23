"""Local LLM client adapters: Ollama HTTP client and test-only mock generator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol, runtime_checkable

import httpx


@dataclass
class LLMGenerationResult:
    """Normalized generation response returned by any LLM backend."""

    text: str
    model: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_duration_ms: float | None = None
    is_mock: bool = False


@runtime_checkable
class LLMClient(Protocol):
    """Interface shared by real Ollama generation and test-only mocking."""

    model_name: str
    is_mock: bool

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 256,
    ) -> LLMGenerationResult:
        ...

    def unload(self) -> None:
        ...


class OllamaClient:
    """Lightweight HTTP client for a locally running Ollama server.

    Never installs Ollama or downloads models automatically.
    """

    is_mock: bool = False

    def __init__(
        self,
        model_name: str = "qwen2.5:1.5b",
        *,
        base_url: str = "http://localhost:11434",
        keep_alive: str | int = "0",
        timeout_seconds: float = 120.0,
    ) -> None:
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.keep_alive = keep_alive
        self.timeout_seconds = timeout_seconds

    def is_available(self) -> bool:
        """Return True if a local Ollama daemon responds on ``base_url``."""
        try:
            with httpx.Client(timeout=3.0) as client:
                resp = client.get(f"{self.base_url}/api/tags")
                return resp.status_code == 200
        except httpx.HTTPError:
            return False

    def list_local_models(self) -> list[str]:
        """Return locally pulled model names reported by Ollama."""
        with httpx.Client(timeout=10.0) as client:
            resp = client.get(f"{self.base_url}/api/tags")
            resp.raise_for_status()
            data = resp.json()
        return [m.get("name", "") for m in data.get("models", []) if m.get("name")]

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 256,
    ) -> LLMGenerationResult:
        payload: dict[str, object] = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False,
            "keep_alive": self.keep_alive,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }
        if system_prompt:
            payload["system"] = system_prompt

        with httpx.Client(timeout=self.timeout_seconds) as client:
            resp = client.post(f"{self.base_url}/api/generate", json=payload)
            resp.raise_for_status()
            data = resp.json()

        total_duration_ns = data.get("total_duration")
        duration_ms = (
            float(total_duration_ns) / 1_000_000.0
            if isinstance(total_duration_ns, (int, float))
            else None
        )
        return LLMGenerationResult(
            text=str(data.get("response", "")).strip(),
            model=str(data.get("model", self.model_name)),
            prompt_tokens=data.get("prompt_eval_count"),
            completion_tokens=data.get("eval_count"),
            total_duration_ms=duration_ms,
            is_mock=False,
        )

    def unload(self) -> None:
        """Ask Ollama to unload the model from memory immediately."""
        try:
            with httpx.Client(timeout=10.0) as client:
                client.post(
                    f"{self.base_url}/api/generate",
                    json={"model": self.model_name, "keep_alive": 0, "prompt": ""},
                )
        except httpx.HTTPError:
            pass


class MockLLMClient:
    """Deterministic mock LLM **STRICTLY FOR SOFTWARE UNIT/INTEGRATION TESTS**.

    Never represent outputs from this class as experimental research findings.
    Experiment pipelines reject ``is_mock=True`` unless explicitly overridden
    for software verification.
    """

    is_mock: bool = True

    def __init__(
        self,
        model_name: str = "mock-test-only",
        *,
        default_response: str = "Mock answer [c0].",
        response_fn: Callable[[str, str | None], str] | None = None,
    ) -> None:
        self.model_name = model_name
        self.default_response = default_response
        self.response_fn = response_fn
        self.calls: list[dict[str, object]] = []

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 256,
    ) -> LLMGenerationResult:
        self.calls.append(
            {
                "prompt": prompt,
                "system_prompt": system_prompt,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        )
        text = (
            self.response_fn(prompt, system_prompt)
            if self.response_fn is not None
            else self.default_response
        )
        return LLMGenerationResult(
            text=text.strip(),
            model=self.model_name,
            prompt_tokens=len(prompt.split()),
            completion_tokens=len(text.split()),
            total_duration_ms=0.0,
            is_mock=True,
        )

    def unload(self) -> None:
        return None


def assert_not_mock_for_experiment(
    client: LLMClient,
    *,
    allow_mock: bool = False,
) -> None:
    """Guard preventing accidental use of mock generation in real experiments."""
    if getattr(client, "is_mock", False) and not allow_mock:
        raise RuntimeError(
            "MockLLMClient is strictly restricted to software testing. "
            "Set allow_mock=True only inside tests—never for research findings."
        )
