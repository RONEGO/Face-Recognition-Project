from typing import Literal

from pydantic import BaseModel


class ModelInfo(BaseModel):
    id: str
    feature_count: int
    mock: bool


class ServiceInfo(BaseModel):
    name: str
    purpose: str
    input_format: Literal["json"]
    models: list[ModelInfo]
