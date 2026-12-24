from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictFloat

MAX_IMAGE_BYTES = 5 * 1024 * 1024


# Информация о сервисе
class ModelInfo(BaseModel):
    id: str
    feature_names: list[str]
    input_type: Literal["features", "image_base64"] = "features"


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
    model_config = ConfigDict(extra="forbid")
    model_id: str = Field(examples=["dummy"])
    features: list[FeatureValue] = Field(
        description="Имена и значения признаков в порядке из feature_names в /info.",
    )


class ImageForwardRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model_id: str = Field(examples=["smallresnet", "hog-logreg"])
    image_base64: str = Field(
        min_length=1,
        max_length=4 * ((MAX_IMAGE_BYTES + 2) // 3),
        description="JPEG или PNG в Base64, до 5 МиБ и 16 Мп.",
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


MetricValue = Annotated[float, Field(strict=True, ge=0, le=1, allow_inf_nan=False)]


class ExperimentCreate(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    model: str = Field(min_length=1, max_length=256)
    augmentation: str = Field(min_length=1, max_length=256)
    macro_f1: MetricValue
    accuracy: MetricValue
    roc_auc: MetricValue
