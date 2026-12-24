from pathlib import Path
from typing import Literal, Protocol

from fastapi import HTTPException

from face_service.models import ForwardRequest, ImageForwardRequest
from face_service.smallresnet import SmallResNetPredictor


class Predictor(Protocol):
    id: str
    feature_names: list[str]
    input_type: Literal["features"]

    def predict(self, features: list[float]) -> int: ...


class DummyPredictor:
    id = "dummy"
    feature_names: list[str] = []
    input_type: Literal["features"] = "features"

    def predict(self, features: list[float]) -> int:
        return 1


class PredictorResolver:
    def __init__(self) -> None:
        self.predictors: dict[str, Predictor | SmallResNetPredictor] = {}

    def register(self, predictor: Predictor | SmallResNetPredictor) -> None:
        self.predictors[predictor.id] = predictor

    def predict(self, request: ImageForwardRequest | ForwardRequest) -> int:
        predictor = self.predictors.get(request.model_id)
        if predictor is None:
            raise HTTPException(status_code=404, detail="Модель не найдена")
        if isinstance(predictor, SmallResNetPredictor):
            if not isinstance(request, ImageForwardRequest):
                raise HTTPException(
                    status_code=422, detail="Передайте фото в image_base64"
                )
            return predictor.predict(request.image_base64)
        if not isinstance(request, ForwardRequest):
            raise HTTPException(status_code=422, detail="Передайте признаки в features")
        feature_names = [feature.name for feature in request.features]
        if feature_names != predictor.feature_names:
            raise HTTPException(
                status_code=422,
                detail=f"Ожидаемый список имён признаков — {predictor.feature_names}",
            )
        return predictor.predict([feature.value for feature in request.features])


predictor_resolver = PredictorResolver()
predictor_resolver.register(
    SmallResNetPredictor(Path(__file__).with_name("weights") / "smallresnet_0.pt")
)
predictor_resolver.register(DummyPredictor())
