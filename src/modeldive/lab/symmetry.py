"""Function-preserving reparameterisations, and which measurements survive them.

A network's weights are not unique: some changes to them leave the function it
computes untouched. A conclusion about mechanism that changes under such a
change is a bug in the conclusion. A coordinate-dependent number that changes
is behaving correctly, and is labelled as coordinate-dependent.
"""

from __future__ import annotations

from typing import Any

import numpy as np

# How each measurement behaves under the transformations implemented below.
BEHAVIOUR = {
    "frobenius_norm_of_single_matrix": {"permutation": "invariant", "relu_rescaling": "coordinate_dependent", "value_basis_change": "coordinate_dependent"},
    "singular_values_of_single_matrix": {"permutation": "invariant", "relu_rescaling": "coordinate_dependent", "value_basis_change": "coordinate_dependent"},
    "product_W2_W1_through_linear_path": {"permutation": "invariant", "relu_rescaling": "invariant", "value_basis_change": "invariant"},
    "ov_product": {"permutation": "invariant", "relu_rescaling": "not_applicable", "value_basis_change": "invariant"},
    "neuron_index": {"permutation": "equivariant", "relu_rescaling": "invariant", "value_basis_change": "not_applicable"},
    "template_fit_in_stored_coordinates": {"permutation": "coordinate_dependent", "relu_rescaling": "coordinate_dependent", "value_basis_change": "coordinate_dependent"},
}  # fmt: skip
POSITIVELY_HOMOGENEOUS = frozenset({"relu", "leaky_relu", "identity"})


def permute_hidden(w1: np.ndarray, w2: np.ndarray, order: np.ndarray, b1: np.ndarray | None = None):
    """Reorder hidden units: rows of ``W1`` (and its bias) and the matching columns of ``W2``."""
    return (w1[order], w2[:, order]) + ((b1[order],) if b1 is not None else ())


def rescale_hidden(
    w1: np.ndarray, w2: np.ndarray, scale: np.ndarray, activation: str, b1: np.ndarray | None = None
):
    """``W1' = D W1``, ``W2' = W2 D^-1`` for a positive diagonal D.

    Valid only when the activation satisfies ``f(a x) = a f(x)`` for positive a,
    which ReLU does and GELU, SiLU and gated feed-forward blocks do not.
    """
    if activation not in POSITIVELY_HOMOGENEOUS:
        raise ValueError(f"Positive rescaling does not preserve a network with a {activation} activation.")
    scale = np.asarray(scale, dtype=np.float64)
    if (scale <= 0).any():
        raise ValueError("The scaling must be positive.")
    return (scale[:, None] * w1, w2 / scale[None, :]) + ((scale * b1,) if b1 is not None else ())


def change_value_basis(w_v: np.ndarray, w_o: np.ndarray, basis: np.ndarray):
    """``W_V' = S W_V``, ``W_O' = W_O S^-1``: a change of basis inside a head's value space."""
    return basis @ w_v, w_o @ np.linalg.inv(basis)


def match_permutation(original: np.ndarray, permuted: np.ndarray) -> dict[str, Any]:
    """Recover which row of ``permuted`` is each row of ``original``, by greatest cosine similarity."""
    a = original / (np.linalg.norm(original, axis=1, keepdims=True) + 1e-300)
    b = permuted / (np.linalg.norm(permuted, axis=1, keepdims=True) + 1e-300)
    similarity = a @ b.T
    found = similarity.argmax(axis=1)
    unique = len(set(found.tolist())) == len(found)
    return {"mapping": found.tolist(), "one_to_one": unique, "min_similarity": float(similarity.max(axis=1).min()),
            "status": "ok" if unique else "unknown_alignment"}  # fmt: skip


def audit(w1: np.ndarray, w2: np.ndarray, seed: int = 0) -> dict[str, Any]:
    """Apply each valid transformation to a ReLU pair and report what moved and what did not."""
    rng = np.random.default_rng(seed)
    hidden = w1.shape[0]
    order = rng.permutation(hidden)
    scale = np.exp(rng.normal(size=hidden))

    def measure(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
        return {"w1_singular_values": np.linalg.svd(a, compute_uv=False), "w1_frobenius": float(np.linalg.norm(a)),
                "linear_path": b @ a}  # fmt: skip

    base = measure(w1, w2)
    report = {}
    for name, (a, b) in {"permutation": permute_hidden(w1, w2, order), "relu_rescaling": rescale_hidden(w1, w2, scale, "relu")}.items():  # fmt: skip
        after = measure(a, b)
        report[name] = {
            "w1_singular_values_change": float(
                np.abs(after["w1_singular_values"] - base["w1_singular_values"]).max()
            ),
            "w1_frobenius_change": abs(after["w1_frobenius"] - base["w1_frobenius"]),
            "linear_path_change": float(np.abs(after["linear_path"] - base["linear_path"]).max()),
        }
    report["permutation"]["recovered"] = match_permutation(w1[order], w1)["mapping"] == order.tolist()
    return {"report": report, "declared_behaviour": BEHAVIOUR}
