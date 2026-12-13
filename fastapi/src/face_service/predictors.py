from typing import Protocol

from fastapi import HTTPException


class Predictor(Protocol):
    id: str
    feature_names: list[str]

    def predict(self, features: list[float]) -> int: ...


class DummyPredictor:
    id = "dummy"
    feature_names: list[str] = []

    def predict(self, features: list[float]) -> int:
        return 1


class PredictorResolver:
    def __init__(self) -> None:
        self.predictors: dict[str, Predictor] = {}

    def register(self, predictor: Predictor) -> None:
        self.predictors[predictor.id] = predictor

    def resolve(self, model_id: str, feature_names: list[str]) -> Predictor:
        predictor = self.predictors.get(model_id)
        if predictor is None:
            raise HTTPException(status_code=404, detail="Модель не найдена")
        if feature_names != predictor.feature_names:
            raise HTTPException(
                status_code=422,
                detail=f"Ожидаемый список имён признаков — {predictor.feature_names}",
            )
        return predictor


# TODO: Добавить сюда обученные модели
predictor_resolver = PredictorResolver()
predictor_resolver.register(DummyPredictor())
