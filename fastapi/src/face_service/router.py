from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import PlainTextResponse
from fastapi.security import HTTPAuthorizationCredentials
from sqlalchemy import select
from sqlalchemy.orm import Session

from face_service import auth
from face_service.db import Experiment, db_session
from face_service.models import (
    AuthCredentials,
    ExperimentInfo,
    ExperimentResult,
    ForwardRequest,
    ForwardResponse,
    ModelInfo,
    RegisteredUser,
    ServiceInfo,
    TokenResponse,
)
from face_service.predictors import predictor_resolver

router = APIRouter()
DbSession = Annotated[Session, Depends(db_session)]


def depends_jwt(
    token: Annotated[HTTPAuthorizationCredentials, Depends(auth.HTTP_BEARER)],
) -> None:
    auth.auth_repository.require_token(token.credentials)


# default
@router.get(
    "/health",
    response_class=PlainTextResponse,
    summary="Проверка доступности сервиса",
)
def health() -> str:
    return "ok"


@router.get("/info", response_model=ServiceInfo, summary="Описание сервиса")
def info() -> ServiceInfo:
    return ServiceInfo(
        name="Face Recognition",
        purpose=(
            "Сравнение моделей на CelebA и предсказание identity по готовым признакам."
        ),
        input_format="json",
        models=[
            ModelInfo(id=predictor.id, feature_names=predictor.feature_names)
            for predictor in predictor_resolver.predictors.values()
        ],
    )


# auth
@router.post(
    "/auth/register",
    response_model=RegisteredUser,
    status_code=201,
    summary="Зарегистрировать пользователя",
    tags=["auth"],
)
def auth_register(request: AuthCredentials) -> RegisteredUser:
    auth.auth_repository.register(
        username=request.username,
        password=request.password,
    )
    return RegisteredUser(username=request.username)


@router.post(
    "/auth/token",
    response_model=TokenResponse,
    summary="Получить JWT",
    tags=["auth"],
)
def auth_token(request: AuthCredentials) -> TokenResponse:
    access_token = auth.auth_repository.create_token(
        username=request.username,
        password=request.password,
    )
    return TokenResponse(access_token=access_token)


# models
@router.post(
    "/forward",
    response_model=ForwardResponse,
    dependencies=[Depends(depends_jwt)],
    summary="Предсказание по готовым признакам",
    tags=["models"],
)
def forward(request: ForwardRequest) -> ForwardResponse:
    feature_names = [feature.name for feature in request.features]
    predictor = predictor_resolver.resolve(request.model_id, feature_names)
    feature_values = [feature.value for feature in request.features]
    return ForwardResponse(
        model_id=request.model_id,
        identity=predictor.predict(feature_values),
    )


# experiments
@router.get(
    "/experiments",
    response_model=list[ExperimentInfo],
    dependencies=[Depends(depends_jwt)],
    summary="Список экспериментов",
    tags=["experiments"],
)
def experiments(session: DbSession) -> list[Experiment]:
    query = select(Experiment).order_by(Experiment.id)
    return list(session.scalars(query))


@router.get(
    "/experiments/{experiment_id}/metrics",
    response_model=ExperimentResult,
    summary="Метрики эксперимента",
    tags=["experiments"],
)
def experiment_metrics(
    session: DbSession,
    experiment_id: int,
) -> Experiment:
    experiment = session.get(Experiment, experiment_id)
    if experiment is None:
        raise HTTPException(status_code=404, detail="Эксперимент не найден")
    return experiment


@router.get(
    "/models/compare",
    response_model=list[ExperimentResult],
    summary="Сравнение моделей",
    tags=["experiments"],
)
def models_compare(
    session: DbSession,
    metric: Literal["macro_f1", "accuracy", "roc_auc"],
) -> list[Experiment]:
    metric_column = getattr(Experiment, metric)
    query = select(Experiment).order_by(metric_column.desc(), Experiment.id)
    return list(session.scalars(query))
