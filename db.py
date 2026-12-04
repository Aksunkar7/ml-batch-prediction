"""
Data access layer: database connection and the two tables from the task.

Why SQLAlchemy instead of plain sqlite3: all coupling to a specific DBMS
lives in a single DATABASE_URL. The default is a local SQLite file, but the
pipeline moves to PostgreSQL without touching the code:

    export DATABASE_URL="postgresql+psycopg2://user:pass@localhost:5432/mldb"
"""

import os
from datetime import datetime, timezone

from sqlalchemy import Column, DateTime, Float, Integer, String, create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///pipeline.db")

engine = create_engine(DATABASE_URL, future=True)
SessionLocal = sessionmaker(bind=engine, future=True)
Base = declarative_base()

# Feature order is critical: the model was trained on a matrix with exactly
# this column order and expects the same at inference time. Keeping the order
# in one place makes it impossible for train.py and batch_predict.py to drift
# apart.
FEATURE_COLUMNS = ["sepal_length", "sepal_width", "petal_length", "petal_width"]


def utcnow() -> datetime:
    """Naive UTC — behaves identically on SQLite and PostgreSQL."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


class InputData(Base):
    """Input data: id + every feature in its own column (as the task asks)."""

    __tablename__ = "input_data"

    id = Column(Integer, primary_key=True, autoincrement=True)
    sepal_length = Column(Float, nullable=False)
    sepal_width = Column(Float, nullable=False)
    petal_length = Column(Float, nullable=False)
    petal_width = Column(Float, nullable=False)
    created_at = Column(DateTime, nullable=False, default=utcnow)

    def features(self) -> dict:
        return {col: getattr(self, col) for col in FEATURE_COLUMNS}


class Prediction(Base):
    """
    Results: id + prediction + prediction_timestamp (as the task asks).

    `id` here is not auto-incremented: it is the id of the corresponding
    input_data row. That gives a one-to-one link between input and prediction,
    and a free way to tell what is still unprocessed — the ids present in
    input_data but missing from predictions.
    """

    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, autoincrement=False)
    prediction = Column(String, nullable=False)
    prediction_timestamp = Column(DateTime, nullable=False, default=utcnow)


def init_db() -> None:
    """Create the tables if they do not exist yet (idempotent)."""
    Base.metadata.create_all(engine)
