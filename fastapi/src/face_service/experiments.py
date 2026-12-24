from typing import Literal

from sqlalchemy import select
from sqlalchemy.orm import Session

from face_service.db import Experiment
from face_service.models import ExperimentCreate


def save_result(session: Session, result: ExperimentCreate) -> Experiment:
    with session.begin():
        experiment = Experiment(**result.model_dump())
        session.add(experiment)
    return experiment


def list_experiments(
    session: Session, model: str | None, limit: int | None, offset: int
) -> list[Experiment]:
    query = select(Experiment)
    if model is not None:
        query = query.where(Experiment.model == model)
    return list(
        session.scalars(query.order_by(Experiment.id).limit(limit).offset(offset))
    )


def compare_models(
    session: Session, metric: Literal["macro_f1", "accuracy", "roc_auc"]
) -> list[Experiment]:
    query = select(Experiment).order_by(
        getattr(Experiment, metric).desc(), Experiment.id
    )
    return list(session.scalars(query))
