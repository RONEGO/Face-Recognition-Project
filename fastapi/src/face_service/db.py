import os
from collections.abc import Iterator

from sqlalchemy import Float, create_engine
from sqlalchemy.engine import URL
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

if host := os.getenv("POSTGRES_HOST"):
    database_url = URL.create(
        "postgresql+psycopg",
        host=host,
        database=os.environ["POSTGRES_DB"],
        username=os.environ["POSTGRES_USER"],
        password=os.environ["POSTGRES_PASSWORD"],
    )
else:
    database_url = URL.create("sqlite", database=os.getenv("DATA_DB") or "data.db")
engine = create_engine(database_url)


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
