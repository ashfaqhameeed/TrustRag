"""Integration tests validating actual imports & constructor signatures in Colab notebooks.

Prevents syntax-only checks from missing broken module paths or renamed
constructor kwargs (such as ``TransformersLLMClient`` / ``dtype=``).
Completely offline — never instantiates remote models or triggers downloads.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import json
from pathlib import Path
from typing import Any

import pytest

NOTEBOOKS_TO_CHECK = (
    Path("notebooks/TrustRAG_Phase4B_Colab.ipynb"),
    Path("notebooks/TrustRAG_Phase4C_Colab.ipynb"),
    Path("notebooks/TrustRAG_Phase5_Colab.ipynb"),
    Path("notebooks/TrustRAG_Phase5B_Colab.ipynb"),
    Path("notebooks/TrustRAG_Phase6_Pilot_Colab.ipynb"),
    Path("notebooks/TrustRAG_Phase7_Final_Colab.ipynb"),
    Path("notebooks/TrustRAG_Phase9A_EndToEnd_Colab.ipynb"),
)


def _extract_notebook_python(nb_path: Path) -> str:
    data = json.loads(nb_path.read_text(encoding="utf-8"))
    chunks: list[str] = []
    for idx, cell in enumerate(data["cells"]):
        if cell.get("cell_type") != "code":
            continue
        lines = [
            line
            for line in "".join(cell["source"]).splitlines()
            if not line.lstrip().startswith(("%", "!"))
        ]
        # Verify each individual cell parses cleanly too
        src = "\n".join(lines)
        ast.parse(src, filename=f"{nb_path.name}:cell_{idx}")
        chunks.append(src)
    return "\n\n".join(chunks)


def _collect_trustrag_imports(tree: ast.AST) -> dict[str, Any]:
    """Import every ``trustrag.*`` symbol referenced in the notebook and return name -> obj."""
    resolved: dict[str, Any] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("trustrag"):
            mod = importlib.import_module(node.module)
            for alias in node.names:
                assert hasattr(mod, alias.name), (
                    f"Missing attribute {alias.name!r} in module {node.module!r}"
                )
                local_name = alias.asname or alias.name
                resolved[local_name] = getattr(mod, alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("trustrag"):
                    mod = importlib.import_module(alias.name)
                    resolved[alias.asname or alias.name.split(".")[0]] = mod
    return resolved


def _validate_trustrag_call_signatures(tree: ast.AST, resolved: dict[str, Any], nb_name: str) -> int:
    """Validate keyword/positional args of every direct call to an imported trustrag callable."""
    checked = 0
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if not isinstance(node.func, ast.Name):
            continue
        name = node.func.id
        if name not in resolved:
            continue
        target = resolved[name]
        if not callable(target):
            continue
        sig = inspect.signature(target)
        # Use dummy placeholders only for binding structure — target is never invoked
        dummy_args = [None] * len(node.args)
        if any(kw.arg is None for kw in node.keywords):
            # Skip **kwargs unpacking calls
            continue
        dummy_kwargs = {kw.arg: None for kw in node.keywords if kw.arg is not None}
        try:
            sig.bind(*dummy_args, **dummy_kwargs)
        except TypeError as exc:
            raise AssertionError(
                f"{nb_name}: invalid call signature for {name}{sig} "
                f"(args={len(dummy_args)}, kwargs={list(dummy_kwargs)}): {exc}"
            ) from exc
        checked += 1
    return checked


@pytest.mark.parametrize("nb_path", NOTEBOOKS_TO_CHECK, ids=lambda p: p.name)
def test_colab_notebook_trustrag_imports_and_signatures(nb_path: Path) -> None:
    src = _extract_notebook_python(nb_path)
    tree = ast.parse(src, filename=str(nb_path))
    resolved = _collect_trustrag_imports(tree)
    assert resolved, f"Expected at least one trustrag import in {nb_path}"
    checked = _validate_trustrag_call_signatures(tree, resolved, nb_path.name)
    assert checked >= 2, f"Expected to validate >=2 trustrag calls in {nb_path}, got {checked}"


def test_phase4c_notebook_uses_transformers_client_with_torch_dtype() -> None:
    nb_path = Path("notebooks/TrustRAG_Phase4C_Colab.ipynb")
    raw = nb_path.read_text(encoding="utf-8")
    assert "transformers_client" not in raw
    assert "TransformersLLMClient" not in raw
    assert "from trustrag.generation.llm_client import TransformersClient" in raw
    assert "torch_dtype=cfg.generation.dtype" in raw

    # Explicit runtime signature check on TransformersClient
    from trustrag.generation.llm_client import TransformersClient

    params = inspect.signature(TransformersClient.__init__).parameters
    assert "torch_dtype" in params
    assert "dtype" not in params
