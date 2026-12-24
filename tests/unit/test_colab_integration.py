"""Offline unit tests for Phase 2C Colab integration, portability, and Transformers backend."""

from __future__ import annotations

import ast
import importlib.util
import json
import sys
import types
import zipfile
from pathlib import Path, PurePosixPath

import pytest

from trustrag.config import _normalize_portable_cache_config, load_config
from trustrag.generation import (
    OllamaClient,
    TransformersClient,
    create_llm_client,
)
from trustrag.utils.env import is_windows_drive_path, resolve_portable_path
from trustrag.utils.profiling import get_cuda_memory_snapshot


def test_colab_config_preserves_methodology_and_sets_fp16_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TRUSTRAG_DEVICE", raising=False)
    monkeypatch.delenv("TRUSTRAG_EXECUTION_BACKEND", raising=False)
    cfg = load_config("configs/colab.yaml", enforce_cache_env=False)
    assert cfg.runtime.execution_backend == "colab"
    assert cfg.runtime.device == "cuda"
    assert cfg.generation.backend == "transformers"
    assert cfg.generation.model == "Qwen/Qwen2.5-1.5B-Instruct"
    assert cfg.generation.dtype == "float16"
    assert cfg.retrieval.embedding_model == "BAAI/bge-small-en-v1.5"
    assert cfg.adaptive_retrieval.enabled is False
    assert cfg.project.allow_mock_in_experiments is False
    assert cfg.experiment.num_base_test_questions == 50
    assert cfg.experiment.total_planned_test_evaluations == 1200
    assert len(cfg.experiment.configs) == 6
    assert cfg.experiment.conditions == ["complete", "partial", "missing", "contradictory"]


def test_windows_path_portability_remaps_on_posix(monkeypatch: pytest.MonkeyPatch) -> None:
    assert is_windows_drive_path("D:/TrustRAG_cache/huggingface") is True
    assert is_windows_drive_path(r"C:\Users\demo\cache") is True
    assert is_windows_drive_path("/content/drive/MyDrive/TrustRAG_cache") is False

    monkeypatch.setattr("trustrag.utils.env.os.name", "posix")
    monkeypatch.setattr("trustrag.config.os.name", "posix")
    monkeypatch.setenv("TRUSTRAG_CACHE_ROOT", "/tmp/trustrag_posix_cache")
    monkeypatch.setattr(
        "trustrag.utils.env.get_default_cache_root",
        lambda: PurePosixPath("/tmp/trustrag_posix_cache"),
    )
    monkeypatch.setattr(
        "trustrag.config.get_default_cache_root",
        lambda: PurePosixPath("/tmp/trustrag_posix_cache"),
    )

    remapped = resolve_portable_path(
        "D:/TrustRAG_cache/huggingface", fallback_under_cache="huggingface"
    )
    assert remapped == "/tmp/trustrag_posix_cache/huggingface"

    cfg = load_config("configs/default.yaml", enforce_cache_env=False)
    cfg = _normalize_portable_cache_config(cfg)
    assert not is_windows_drive_path(cfg.cache.root)
    assert not is_windows_drive_path(cfg.cache.hf_home)
    assert cfg.cache.hf_home.endswith("huggingface")


def test_create_llm_client_factory_backends() -> None:
    local_cfg = load_config("configs/default.yaml", enforce_cache_env=False)
    ollama = create_llm_client(local_cfg)
    assert isinstance(ollama, OllamaClient)
    assert ollama.is_mock is False

    colab_cfg = load_config("configs/colab.yaml", enforce_cache_env=False)
    hf = create_llm_client(colab_cfg)
    assert isinstance(hf, TransformersClient)
    assert hf.model_name == "Qwen/Qwen2.5-1.5B-Instruct"
    assert hf.torch_dtype == "float16"
    assert hf.is_mock is False

    mock_cfg = local_cfg.model_copy(deep=True)
    mock_cfg.generation.backend = "mock"
    with pytest.raises(RuntimeError, match="strictly restricted to software testing"):
        create_llm_client(mock_cfg, allow_mock=False)


def test_transformers_client_lazy_generation_with_fakes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify chat templating, prompt slicing, greedy decoding, and unload offline."""

    class FakeTensor:
        def __init__(self, data: list[int], ndim: int = 2) -> None:
            self.data = data
            self.ndim = ndim

        @property
        def shape(self) -> tuple[int, ...]:
            return (1, len(self.data)) if self.ndim == 2 else (len(self.data),)

        def to(self, _device: str) -> "FakeTensor":
            return self

        def __getitem__(self, idx):
            if isinstance(idx, slice):
                return FakeTensor(self.data[idx], ndim=1)
            return FakeTensor(self.data, ndim=1)

    class FakeTokenizer:
        pad_token_id = 0
        eos_token_id = 2
        chat_template = "fake-template"

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
            assert tokenize is False and add_generation_prompt is True
            return " | ".join(f"{m['role']}:{m['content']}" for m in messages)

        def __call__(self, text: str, return_tensors: str = "pt"):
            assert return_tensors == "pt"
            return {"input_ids": FakeTensor([10, 11, 12, 13])}

        def decode(self, ids: FakeTensor, skip_special_tokens: bool = True) -> str:
            assert ids.data == [99, 100]  # Only newly generated tokens decoded!
            return "1980 [p1]."

    class FakeModel:
        def __init__(self) -> None:
            self.moved_to = None
            self.eval_called = False
            self.last_kwargs = None

        def to(self, device: str):
            self.moved_to = device
            return self

        def eval(self):
            self.eval_called = True
            return self

        def generate(self, **kwargs):
            self.last_kwargs = kwargs
            return [FakeTensor([10, 11, 12, 13, 99, 100])]

    fake_model = FakeModel()
    fake_tok = FakeTokenizer()

    class FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            return fake_tok

    class FakeAutoModel:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            return fake_model

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoTokenizer = FakeAutoTokenizer
    fake_transformers.AutoModelForCausalLM = FakeAutoModel
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    client = TransformersClient(
        model_name="Qwen/Qwen2.5-1.5B-Instruct",
        device="cpu",
        torch_dtype="float32",
    )
    res = client.generate(
        "When was Ada published?",
        system_prompt="Answer concisely.",
        temperature=0.0,
        max_tokens=64,
    )
    assert res.text == "1980 [p1]."
    assert res.is_mock is False
    assert res.prompt_tokens == 4
    assert res.completion_tokens == 2
    assert fake_model.eval_called is True
    assert fake_model.moved_to == "cpu"
    assert fake_model.last_kwargs["do_sample"] is False
    assert fake_model.last_kwargs["max_new_tokens"] == 64

    client.unload()
    assert client._model is None
    assert client._tokenizer is None


def test_cuda_memory_snapshot_safe_on_cpu() -> None:
    snap = get_cuda_memory_snapshot()
    assert set(snap) == {
        "gpu_name",
        "cuda_mem_allocated_mb",
        "cuda_mem_reserved_mb",
        "cuda_max_mem_allocated_mb",
    }


def test_build_colab_zip_excludes_secrets_caches_and_weights(tmp_path: Path) -> None:
    script_path = Path("scripts/build_colab_zip.py")
    spec = importlib.util.spec_from_file_location("build_colab_zip", script_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    fake_repo = tmp_path / "repo"
    (fake_repo / "src" / "trustrag").mkdir(parents=True)
    (fake_repo / "src" / "trustrag" / "__init__.py").write_text("", encoding="utf-8")
    (fake_repo / "configs").mkdir()
    (fake_repo / "configs" / "colab.yaml").write_text("project: {}", encoding="utf-8")
    (fake_repo / "notebooks").mkdir()
    (fake_repo / "notebooks" / "TrustRAG_Colab.ipynb").write_text("{}", encoding="utf-8")
    (fake_repo / ".env.example").write_text("OK=1", encoding="utf-8")
    (fake_repo / ".env").write_text("SECRET=bad", encoding="utf-8")
    (fake_repo / ".git").mkdir()
    (fake_repo / ".git" / "HEAD").write_text("ref", encoding="utf-8")
    (fake_repo / "venv").mkdir()
    (fake_repo / "venv" / "python.exe").write_text("bin", encoding="utf-8")
    (fake_repo / "models").mkdir()
    (fake_repo / "models" / "weights.safetensors").write_text("w", encoding="utf-8")
    (fake_repo / "experiments" / "results").mkdir(parents=True)
    (fake_repo / "experiments" / "results" / "dump.jsonl").write_text("{}", encoding="utf-8")

    out_zip = tmp_path / "out.zip"
    _, included = mod.build_colab_zip(fake_repo, out_zip)
    assert "TrustRAG/src/trustrag/__init__.py" in included
    assert "TrustRAG/configs/colab.yaml" in included
    assert "TrustRAG/notebooks/TrustRAG_Colab.ipynb" in included
    assert "TrustRAG/.env.example" in included

    with zipfile.ZipFile(out_zip, "r") as zf:
        names = set(zf.namelist())
    assert not any(name.endswith("/.env") for name in names), f"Leaked .env: {names}"
    for forbidden in (".git/", "venv/", "weights.safetensors", "dump.jsonl"):
        assert not any(forbidden in name for name in names), f"Leaked {forbidden}: {names}"


def test_colab_notebook_json_and_python_syntax_valid() -> None:
    nb_path = Path("notebooks/TrustRAG_Colab.ipynb")
    data = json.loads(nb_path.read_text(encoding="utf-8"))
    assert data["nbformat"] == 4
    code_cells = [c for c in data["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 8

    for idx, cell in enumerate(code_cells):
        src_lines = [
            line
            for line in "".join(cell["source"]).splitlines()
            if not line.lstrip().startswith(("%", "!"))
        ]
        ast.parse("\n".join(src_lines), filename=f"colab_cell_{idx}.py")
