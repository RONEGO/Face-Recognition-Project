from pathlib import Path

from sqlalchemy import Float, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

CACHE_DIR = Path(".cache")
CACHE_DIR.mkdir(exist_ok=True)
engine = create_engine(f"sqlite:///{CACHE_DIR / 'data.db'}")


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
