import logging
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import PlainTextResponse
from fastapi.security import HTTPAuthorizationCredentials
from sqlalchemy.orm import Session

from face_service import auth
from face_service import experiments as experiment_store
from face_service.db import Experiment, db_session
from face_service.models import (
    AuthCredentials,
    ExperimentCreate,
    ExperimentInfo,
    ExperimentResult,
    ForwardRequest,
    ForwardResponse,
    ImageForwardRequest,
    ModelInfo,
    RegisteredUser,
    ServiceInfo,
    TokenResponse,
)
from face_service.predictors import predictor_resolver

logger = logging.getLogger(__name__)
router = APIRouter()
DbSession = Annotated[Session, Depends(db_session)]


def depends_jwt(
    token: Annotated[HTTPAuthorizationCredentials, Depends(auth.HTTP_BEARER)],
) -> str:
    return auth.auth_repository.require_token(token.credentials)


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
            "Сравнение моделей на CelebA и предсказание identity по фотографии."
        ),
        input_format="json",
        models=[
            ModelInfo(
                id=predictor.id,
                feature_names=predictor.feature_names,
                input_type=predictor.input_type,
            )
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
    summary="Предсказание identity по фото или готовым признакам",
    tags=["models"],
)
def forward(request: ImageForwardRequest | ForwardRequest) -> ForwardResponse:
    return ForwardResponse(
        model_id=request.model_id,
        identity=predictor_resolver.predict(request),
    )


# experiments
@router.post(
    "/experiments",
    response_model=ExperimentResult,
    status_code=201,
    summary="Сохранить результат эксперимента",
    tags=["experiments"],
)
def save_experiment(
    request: ExperimentCreate,
    session: DbSession,
    username: Annotated[str, Depends(depends_jwt)],
) -> Experiment:
    result = experiment_store.save_result(session, request)
    logger.info("Experiment %d saved by %r", result.id, username)
    return result


@router.get(
    "/experiments",
    response_model=list[ExperimentInfo],
    dependencies=[Depends(depends_jwt)],
    summary="Список экспериментов",
    tags=["experiments"],
)
def experiments(
    session: DbSession,
    model: str | None = None,
    limit: Annotated[int | None, Query(gt=0)] = None,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> list[Experiment]:
    return experiment_store.list_experiments(session, model, limit, offset)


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
    return experiment_store.compare_models(session, metric)
