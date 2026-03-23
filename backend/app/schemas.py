from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class RealtimeScoringRequest(BaseModel):
    record: dict[str, Any] = Field(default_factory=dict)


class HealthPayload(BaseModel):
    status: str
    title: str
    version: str
    model_ready: bool
