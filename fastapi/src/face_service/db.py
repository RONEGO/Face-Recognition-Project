import os
from collections.abc import Iterator

from sqlalchemy import Float, create_engine
from sqlalchemy.engine import URL
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

DATA_DB = os.getenv("DATA_DB") or "data.db"
engine = create_engine(URL.create("sqlite", database=DATA_DB))


def db_session() -> Iterator[Session]:
    with Session(engine) as session:
        yield session


class Base(DeclarativeBase):
    pass


class Experiment(Base):
    __tablename__ = "experiments"

    id: Mapped[int] = mapped_column(primary_key=True)
    model: Mapped[str]
    augmentation: Mapped[str]
    macro_f1: Mapped[float] = mapped_column(Float)
    accuracy: Mapped[float] = mapped_column(Float)
    roc_auc: Mapped[float] = mapped_column(Float)
