from typing import Literal

from pydantic import BaseModel, ConfigDict


class ModelInfo(BaseModel):
    id: str
    feature_count: int
    mock: bool


class ServiceInfo(BaseModel):
    name: str
    purpose: str
    input_format: Literal["json"]
    models: list[ModelInfo]


class ExperimentInfo(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    model: str
    augmentation: str


class ExperimentResult(ExperimentInfo):
    macro_f1: float
    accuracy: float
    roc_auc: float
