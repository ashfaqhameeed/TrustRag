"""Local & cloud LLM client adapters: Ollama, HF Transformers (CUDA FP16), and test-only mock."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Protocol, runtime_checkable

import httpx

from trustrag.utils.env import bootstrap_cache_env
from trustrag.utils.profiling import release_model_memory

if TYPE_CHECKING:
    from trustrag.config import TrustRAGConfig

logger = logging.getLogger("trustrag.generation.llm_client")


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
    """Interface shared by real Ollama/Transformers generation and test-only mocking."""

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


class TransformersClient:
    """Lazy Hugging Face Transformers backend supporting CUDA FP16 (e.g., Colab T4).

    Models are NOT loaded or downloaded until :meth:`generate` (or :meth:`load`)
    is explicitly called, keeping unit tests and imports completely offline.
    """

    is_mock: bool = False

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
        *,
        device: str = "auto",
        torch_dtype: str = "auto",
        local_files_only: bool = False,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.torch_dtype = torch_dtype
        self.local_files_only = local_files_only
        self._resolved_device: str | None = None
        self._tokenizer = None
        self._model = None

    def _resolve_device_and_dtype(self, torch_module):
        if self.device == "auto":
            resolved_device = "cuda" if torch_module.cuda.is_available() else "cpu"
        else:
            resolved_device = self.device

        if resolved_device.startswith("cuda") and not torch_module.cuda.is_available():
            logger.warning("CUDA requested but unavailable; falling back to CPU.")
            resolved_device = "cpu"

        dtype_map = {
            "float16": torch_module.float16,
            "bfloat16": torch_module.bfloat16,
            "float32": torch_module.float32,
        }
        if self.torch_dtype == "auto":
            resolved_dtype = (
                torch_module.float16
                if resolved_device.startswith("cuda")
                else torch_module.float32
            )
        else:
            resolved_dtype = dtype_map.get(self.torch_dtype, torch_module.float32)
            if resolved_device == "cpu" and resolved_dtype == torch_module.float16:
                logger.warning("FP16 on CPU is slow/unsupported; using float32.")
                resolved_dtype = torch_module.float32

        return resolved_device, resolved_dtype

    def load(self) -> None:
        """Explicitly load tokenizer and causal LM onto the resolved device."""
        if self._model is not None and self._tokenizer is not None:
            return
        bootstrap_cache_env(create_dirs=True)
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        resolved_device, resolved_dtype = self._resolve_device_and_dtype(torch)
        self._resolved_device = resolved_device

        logger.info(
            "Loading %s via Transformers (device=%s, dtype=%s)",
            self.model_name,
            resolved_device,
            resolved_dtype,
        )
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            local_files_only=self.local_files_only,
        )
        if (
            self._tokenizer.pad_token_id is None
            and self._tokenizer.eos_token_id is not None
        ):
            self._tokenizer.pad_token_id = self._tokenizer.eos_token_id

        try:
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                dtype=resolved_dtype,
                local_files_only=self.local_files_only,
            )
        except TypeError:
            # Compatibility with older transformers versions expecting torch_dtype=
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=resolved_dtype,
                local_files_only=self.local_files_only,
            )

        self._model.to(resolved_device)
        self._model.eval()

    def _format_messages(self, prompt: str, system_prompt: str | None) -> str:
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        if getattr(self._tokenizer, "chat_template", None):
            return str(
                self._tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
        if system_prompt:
            return f"{system_prompt}\n\n{prompt}"
        return prompt

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 256,
    ) -> LLMGenerationResult:
        self.load()
        import torch

        formatted = self._format_messages(prompt, system_prompt)
        encoded = self._tokenizer(formatted, return_tensors="pt")
        device = self._resolved_device or "cpu"
        inputs = {k: v.to(device) for k, v in encoded.items()}
        prompt_len = int(inputs["input_ids"].shape[1])

        gen_kwargs: dict[str, object] = {
            "max_new_tokens": int(max_tokens),
            "do_sample": bool(temperature > 0.0),
            "pad_token_id": self._tokenizer.pad_token_id,
            "eos_token_id": self._tokenizer.eos_token_id,
        }
        if temperature > 0.0:
            gen_kwargs["temperature"] = float(temperature)

        start = time.perf_counter()
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()
        with torch.no_grad():
            output_ids = self._model.generate(**inputs, **gen_kwargs)
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()
        duration_ms = (time.perf_counter() - start) * 1000.0

        generated_ids = output_ids[0][prompt_len:]
        completion_tokens = int(generated_ids.shape[0])
        text = self._tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

        return LLMGenerationResult(
            text=text,
            model=self.model_name,
            prompt_tokens=prompt_len,
            completion_tokens=completion_tokens,
            total_duration_ms=round(duration_ms, 3),
            is_mock=False,
        )

    def unload(self) -> None:
        """Delete loaded model and tokenizer and free CPU/CUDA memory."""
        if self._model is not None:
            del self._model
            self._model = None
        if self._tokenizer is not None:
            del self._tokenizer
            self._tokenizer = None
        self._resolved_device = None
        release_model_memory()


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


def create_llm_client(
    config: "TrustRAGConfig",
    *,
    allow_mock: bool = False,
) -> LLMClient:
    """Instantiate the configured LLM backend (``ollama``, ``transformers``, or test-only ``mock``)."""
    backend = config.generation.backend
    if backend == "ollama":
        return OllamaClient(
            model_name=config.generation.model,
            base_url=config.generation.ollama_base_url,
            keep_alive=config.generation.ollama_keep_alive,
        )
    if backend == "transformers":
        return TransformersClient(
            model_name=config.generation.model,
            device=config.runtime.device,
            torch_dtype=config.generation.dtype,
            local_files_only=config.generation.local_files_only,
        )
    if backend == "mock":
        if not (allow_mock or config.project.allow_mock_in_experiments):
            raise RuntimeError(
                "MockLLMClient is strictly restricted to software testing. "
                "Set allow_mock=True only inside tests—never for research findings."
            )
        return MockLLMClient()
    raise ValueError(f"Unsupported generation backend: {backend!r}")
