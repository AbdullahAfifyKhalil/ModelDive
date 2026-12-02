"""Handcrafted checkpoints with analytically known contents, and algebra checks run against them.

These are constructed matrices, not trained models. They exist so that every
analysis can be compared with an answer worked out by hand.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from . import bounds, symmetry
from .numerics import Dense, Product, power_iteration, product_singular_values


def _save(path: Path, tensors: dict[str, np.ndarray]) -> None:
    from safetensors.numpy import save_file

    path.parent.mkdir(parents=True, exist_ok=True)
    save_file({k: np.ascontiguousarray(v) for k, v in tensors.items()}, str(path))


def matrices(folder: Path) -> Path:
    """One file of matrices whose statistics, spectra and template fits are known exactly."""
    rng = np.random.default_rng(0)
    low = rng.standard_normal((16, 2)) @ rng.standard_normal((2, 12))
    block = np.zeros((6, 6))
    block[:2, :2], block[2:, 2:] = [[1, 2], [3, 4]], np.arange(16).reshape(4, 4) + 1
    bad = np.ones((4, 4), dtype=np.float32)
    bad[1, 2], bad[3, 0] = np.nan, np.inf
    _save(folder / "matrices.safetensors", {
        "identity": np.eye(8, dtype=np.float32),
        "scaled_identity": (2.5 * np.eye(8)).astype(np.float32),
        "permutation": np.eye(8, dtype=np.float32)[[2, 0, 3, 1, 5, 4, 7, 6]],
        "projection": np.diag([1, 1, 1, 0, 0, 0]).astype(np.float32),
        "sparse_association": np.eye(6, dtype=np.float32)[[1, 1, 4, 0, 5, 2]].T * np.array([3, 1, 2, 5, 1, 4], dtype=np.float32),
        "block_map": block.astype(np.float32),
        "rank_two": low.astype(np.float32),
        "repeated_singular_values": np.diag([3, 3, 3, 1]).astype(np.float32),
        "zeros": np.zeros((5, 7), dtype=np.float32),
        "nonfinite": bad,
        "half_precision": rng.standard_normal((32, 16)).astype(np.float16),
    })  # fmt: skip
    return folder / "matrices.safetensors"


def reference_model(folder: Path) -> Path:
    """An attention-only model built by hand: head 0 copies tokens 0-3, head 1 sends token j to j+1 among 4-7."""
    vocab = d_model = 8
    d_head, heads = 4, 2
    w_v = np.zeros((heads * d_head, d_model))
    w_o = np.zeros((d_model, heads * d_head))
    w_v[:4, :4] = np.eye(4)  # head 0 reads coordinates 0-3 ...
    w_o[:4, :4] = np.eye(4)  # ... and writes them back unchanged: a copy
    w_v[4:, 4:] = np.eye(4)  # head 1 reads coordinates 4-7 ...
    w_o[4:, 4:] = np.roll(np.eye(4), 1, axis=0)  # ... and writes each to the next one: a shift
    w_q = np.zeros((heads * d_head, d_model))
    w_q[:4, :4] = w_q[4:, 4:] = np.eye(4)
    w_k = w_q * 2.0
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(json.dumps(
        {"model_type": "attention_only_reference", "d_model": d_model, "vocab": vocab, "layers": 1, "heads": heads, "d_head": d_head}))  # fmt: skip
    _save(folder / "model.safetensors", {
        "embed.W_E": np.eye(d_model, vocab, dtype=np.float32), "unembed.W_U": np.eye(vocab, d_model, dtype=np.float32),
        "blocks.0.attn.W_Q": w_q.astype(np.float32), "blocks.0.attn.W_K": w_k.astype(np.float32),
        "blocks.0.attn.W_V": w_v.astype(np.float32), "blocks.0.attn.W_O": w_o.astype(np.float32),
    })  # fmt: skip
    return folder


def checkpoint_pair(folder: Path) -> tuple[Path, Path, dict[str, np.ndarray]]:
    """A base and a variant that differ by a known, planted change."""
    rng = np.random.default_rng(1)
    base = {"layer.0.weight": rng.standard_normal((12, 8)).astype(np.float32), "layer.1.weight": rng.standard_normal((6, 12)).astype(np.float32),
            "untouched.weight": rng.standard_normal((4, 4)).astype(np.float32)}  # fmt: skip
    planted = {"layer.0.weight": np.outer(np.arange(12), np.ones(8)).astype(np.float32) * 0.01,
               "layer.1.weight": np.zeros((6, 12), dtype=np.float32)}  # fmt: skip
    planted["layer.1.weight"][2, 5] = 0.5
    variant = {k: v + planted.get(k, 0) for k, v in base.items()}
    for name, tensors in (("base", base), ("variant", variant)):
        _save(folder / name / "model.safetensors", tensors)
        (folder / name / "config.json").write_text(json.dumps({"model_type": "fixture", "hidden_size": 8}))
    return folder / "base", folder / "variant", planted


def algebra_checks() -> list[dict[str, Any]]:
    """Identities the laboratory relies on, each verified on a small exact case."""
    rng = np.random.default_rng(7)
    checks: list[dict[str, Any]] = []

    def check(name: str, error: float, tolerance: float, statement: str) -> None:
        checks.append({"check": name, "passed": bool(error <= tolerance), "error": float(error), "tolerance": tolerance, "statement": statement})  # fmt: skip

    a, b = rng.standard_normal((40, 5)), rng.standard_normal((5, 30))
    exact = np.linalg.svd(a @ b, compute_uv=False)[:5]
    check("product_spectrum", np.abs(product_singular_values(a, b) - exact).max(), 1e-9,
          "Singular values of A B from two thin QR factorisations equal those of the explicit product.")  # fmt: skip
    operator = Product(Dense(a), Dense(b))
    probe = rng.standard_normal((30, 3))
    check("factorised_operator", np.abs(operator.matmat(probe) - a @ b @ probe).max(), 1e-9,
          "A product kept as factors multiplies vectors exactly as the explicit product does.")  # fmt: skip
    check("power_iteration_is_a_lower_estimate", max(power_iteration(operator, 50, 0) - exact[0], 0.0), 1e-9,
          "Power iteration never exceeds the largest singular value: it is an estimate, not an upper bound.")  # fmt: skip
    w1, w2 = rng.standard_normal((6, 4)), rng.standard_normal((3, 6))
    audit = symmetry.audit(w1, w2)["report"]
    check("permutation_keeps_spectrum", audit["permutation"]["w1_singular_values_change"], 1e-9,
          "Permuting hidden units leaves the singular values of W1 unchanged.")  # fmt: skip
    check("permutation_keeps_function_path", audit["permutation"]["linear_path_change"], 1e-9,
          "Permuting hidden units consistently leaves W2 W1 unchanged.")  # fmt: skip
    check("rescaling_keeps_function_path", audit["relu_rescaling"]["linear_path_change"], 1e-9,
          "Positive rescaling with compensation leaves W2 W1 unchanged.")  # fmt: skip
    checks.append({"check": "rescaling_changes_spectrum", "passed": audit["relu_rescaling"]["w1_singular_values_change"] > 1e-3,
                   "statement": "The same rescaling does change W1's singular values: they are coordinate-dependent, as declared."})  # fmt: skip
    w_v, w_o, s = (
        rng.standard_normal((4, 9)),
        rng.standard_normal((9, 4)),
        rng.standard_normal((4, 4)) + 3 * np.eye(4),
    )
    v2, o2 = symmetry.change_value_basis(w_v, w_o, s)
    check(
        "value_basis_change_keeps_ov",
        np.abs(o2 @ v2 - w_o @ w_v).max(),
        1e-9,
        "W_V' = S W_V, W_O' = W_O S^-1 leaves OV unchanged.",
    )
    # The linear bound is attained at the top right singular vector, so it is tight on this fixture.
    delta = rng.standard_normal((5, 7))
    u, sv, vt = np.linalg.svd(delta)
    radius = 2.0
    attained = float(np.linalg.norm(delta @ (radius * vt[0])))
    check("linear_bound_is_tight", abs(bounds.linear(float(sv[0]), radius)["value"] - attained), 1e-9,
          "For ||x|| <= B the bound B ||dW||_2 is reached at the leading singular direction.")  # fmt: skip
    return checks
