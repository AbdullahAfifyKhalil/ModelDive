"""Restricted bounds on how much a change to weights can change an output, with no input sampled.

Each bound is a theorem about a stated network on a stated domain. Derivations
are in docs/lab.md. A bound evaluated in floating point without outward
rounding is a numerical evaluation of a valid inequality, not a certificate.
"""

from __future__ import annotations

from typing import Any

from .certified import product, total

LIPSCHITZ_ONE = frozenset({"relu", "identity"})
_ROUNDING = "evaluated in double precision without outward rounding: not a certified numerical bound"
_CERTIFIED = (
    "every operation rounded outward from certified norm bounds: a certificate for the weights as stored"
)


def _result(theorem: str, value: float | None, domain_radius: float, assumptions: list[str], constants: dict[str, float],
            certified: bool = False, **more: Any) -> dict[str, Any]:  # fmt: skip
    return {"status": "ok" if value is not None else "unsupported_bound", "theorem": theorem, "value": value,
            "domain": f"all inputs x with ||x||_2 <= {domain_radius:g}", "assumptions": assumptions, "constants": constants,
            "certified": certified,
            "rounding": _CERTIFIED if certified else _ROUNDING,
            "scope": "local: this layer or pair of layers only, not the model",
            "interpretation": "an upper limit on the size of the change in this output vector; a large value is uninformative, "
            "and no value says anything about preserved capability", **more}  # fmt: skip


def linear(delta_norm: float, radius: float, certified: bool = False) -> dict[str, Any]:
    """``||dW x|| <= B ||dW||_2`` for ``||x|| <= B``.

    With ``certified``, ``delta_norm`` must itself be a certified upper bound; the
    product is then rounded outward and the result is a certificate.
    """
    value = product(radius, delta_norm) if certified else radius * delta_norm
    return _result("linear_perturbation", value, radius,
                   ["the layer is linear", "delta_norm is an upper bound on the spectral norm of the change"],
                   {"B": radius, "delta": delta_norm}, certified)  # fmt: skip


def two_layer(w1: float, w2: float, delta1: float, delta2: float, radius: float, activation: str = "relu",
              biases: bool = False, certified: bool = False) -> dict[str, Any]:  # fmt: skip
    """For ``f(x) = W2 act(W1 x)`` with both matrices changed:

    ``||f'(x) - f(x)|| <= B (||W2|| ||dW1|| + ||dW2|| ||W1|| + ||dW2|| ||dW1||)``

    The last term is the joint effect of changing both, which summing the two
    single-edit bounds leaves out. All norms are spectral-norm upper bounds.
    """
    if biases:
        return {"status": "unsupported_bound", "value": None, "theorem": "two_layer_relu", "certified": False,
                "explanation": "The theorem is for a bias-free network; with biases the constant differs and is not derived here."}  # fmt: skip
    if activation not in LIPSCHITZ_ONE:
        return {"status": "unsupported_bound", "value": None, "theorem": "two_layer_relu", "certified": False,
                "explanation": f"The derivation uses an activation that is 1-Lipschitz and fixes zero; {activation} is not handled."}  # fmt: skip
    if certified:
        terms = {
            "W2*dW1": product(w2, delta1),
            "dW2*W1": product(delta2, w1),
            "joint dW2*dW1": product(delta2, delta1),
        }
        value = product(radius, total(*terms.values()))
        scaled = {k: product(radius, v) for k, v in terms.items()}
    else:
        terms = {"W2*dW1": w2 * delta1, "dW2*W1": delta2 * w1, "joint dW2*dW1": delta2 * delta1}
        value, scaled = radius * sum(terms.values()), {k: radius * v for k, v in terms.items()}
    return _result("two_layer_relu", value, radius,
                   ["bias-free", f"{activation} activation", "the norms supplied are upper bounds on spectral norms"],
                   {"B": radius, "W1": w1, "W2": w2, "dW1": delta1, "dW2": delta2}, certified, terms=scaled)  # fmt: skip
