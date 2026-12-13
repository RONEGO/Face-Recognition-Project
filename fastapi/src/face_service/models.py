from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictFloat


# Информация о сервисе
class ModelInfo(BaseModel):
    id: str
    feature_names: list[str]


class ServiceInfo(BaseModel):
    name: str
    purpose: str
    input_format: Literal["json"]
    models: list[ModelInfo]


# Модели
class FeatureValue(BaseModel):
    name: str
    value: StrictFloat


class ForwardRequest(BaseModel):
    model_id: str = Field(examples=["dummy"])
    features: list[FeatureValue] = Field(
        description="Имена и значения признаков в порядке из feature_names в /info.",
    )


class ForwardResponse(BaseModel):
    model_id: str
    identity: int


# Авторизация
class AuthCredentials(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=256)


class RegisteredUser(BaseModel):
    username: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"


# Эксперименты
class ExperimentInfo(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    model: str
    augmentation: str


class ExperimentResult(ExperimentInfo):
    macro_f1: float
    accuracy: float
    roc_auc: float
