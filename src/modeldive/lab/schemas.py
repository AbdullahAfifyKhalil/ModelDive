"""Versioned result objects: every finding carries its method, scope, assumptions and status."""

from __future__ import annotations

import json
import math
from enum import Enum
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from . import SCHEMA_VERSION


class Status(str, Enum):
    ok = "ok"
    partial = "partial"  # some of what was asked for was computed; coverage says which
    approximate = "approximate"
    undefined = "undefined"  # the quantity does not exist here (a zero denominator, an empty spectrum)
    unsupported = "unsupported"  # the architecture or format rules it out
    resource_limit = "resource_limit"  # it would not fit the declared budget
    invalid = "invalid"  # the input is malformed or contains values that void the result
    not_selected = "not_selected"
    no_match = "analyzed_no_match"


class EvidenceLevel(str, Enum):
    exact_metadata = "exact_metadata"
    numerical_measurement = "numerical_measurement"
    numerical_approximation = "numerical_approximation"
    heuristic_hypothesis = "heuristic_hypothesis"
    conditional_algebraic_result = "conditional_algebraic_result"
    unsupported = "unsupported"


class Label(str, Enum):
    """Research labels. They are hypotheses, may overlap, and are never probabilities."""

    association_like_candidate = "association_like_candidate"
    reusable_operation_candidate = "reusable_operation_candidate"
    shared_candidate = "shared_candidate"
    unresolved = "unresolved"


class Hypothesis(BaseModel):
    label: Label
    rule_id: str
    measurements: dict[str, Any] = Field(default_factory=dict)
    thresholds: dict[str, Any] = Field(default_factory=dict)  # research settings, all configurable
    assumptions: list[str] = Field(default_factory=list)
    applicability: str = ""
    counterevidence: list[str] = Field(default_factory=list)
    statement: str = ""


class Evidence(BaseModel):
    schema_version: str = SCHEMA_VERSION
    component_id: str
    metric_name: str
    status: Status
    value: Any = None
    units: str = ""
    evidence_level: EvidenceLevel = EvidenceLevel.numerical_measurement
    method: str = ""
    scope: str = ""
    assumptions: list[str] = Field(default_factory=list)
    coverage: dict[str, Any] = Field(default_factory=dict)
    numerical_error: dict[str, Any] = Field(default_factory=lambda: {"certified": False, "details": ""})
    hypotheses: list[Hypothesis] = Field(default_factory=list)
    omitted_operations: list[str] = Field(default_factory=list)
    explanation: str = ""
    model_fingerprint: str = ""
    adapter_revision: str = ""
    behavioral_validation: str = "not_performed_by_design"

    def to_json(self) -> str:
        return dumps(self.model_dump(mode="json"))


def safe(value: Any) -> Any:
    """JSON-safe copy: NumPy types to Python, and NaN or infinity to ``None`` (never an invented number)."""
    if isinstance(value, dict):
        return {str(k): safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return safe(value.tolist())
    if isinstance(value, np.generic):
        return safe(value.item())
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def dumps(value: Any, **options: Any) -> str:
    return json.dumps(safe(value), allow_nan=False, **options)


def undefined(component: str, metric: str, why: str, **more: Any) -> Evidence:
    return Evidence(
        component_id=component, metric_name=metric, status=Status.undefined, explanation=why, **more
    )


def unsupported(component: str, metric: str, why: str, **more: Any) -> Evidence:
    return Evidence(
        component_id=component,
        metric_name=metric,
        status=Status.unsupported,
        evidence_level=EvidenceLevel.unsupported,
        explanation=why,
        **more,
    )
