"""Shapes of the JSON the API sends back."""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel


class Guess(BaseModel):
    label: str
    display_name: str
    confidence: float


class PredictResponse(BaseModel):
    status: Literal["ok", "not_sure"]
    message: str
    species: Optional[Guess]          # None when the model is not sure
    guesses: list[Guess]              # top 3, highest first
    info: Optional[dict[str, Any]]    # care tips for the top species
    threshold: float
    demo: bool
    backend: str
    latency_ms: float


class ExplainResponse(BaseModel):
    available: bool                   # False when the model cannot make a heatmap
    label: str
    display_name: str
    heatmap: list[list[float]]        # rows x columns, 0 = ignored, 1 = looked at most


class Species(BaseModel):
    label: str
    display_name: str
    info: dict[str, Any]


class ClassesResponse(BaseModel):
    count: int
    demo: bool
    species: list[Species]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    backend: str
    demo_mode: bool
    reason: str
    num_classes: int
    confidence_threshold: float
