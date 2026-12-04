"""
The core of the task: a single batch prediction run.

    database (input_data) -> model -> database (predictions)

Runs both manually (python batch_predict.py) and from the scheduler.

Key property: the script is idempotent — it only processes rows that have no
prediction yet. Otherwise a job firing every 5 minutes would recompute the
same rows forever and pile up duplicate results.
"""

import logging
import os

import joblib
import pandas as pd
from sqlalchemy import select

from db import FEATURE_COLUMNS, InputData, Prediction, SessionLocal, init_db, utcnow

MODEL_PATH = os.getenv("MODEL_PATH", "model.pkl")
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "500"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("batch_predict")


def load_model(path: str = MODEL_PATH):
    """Load the model artifact (once per run, not once per row)."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. Train the model first: python train.py"
        )
    artifact = joblib.load(path)
    return artifact["model"], artifact["target_names"]


def fetch_unprocessed(session, limit: int = BATCH_SIZE) -> list[InputData]:
    """
    Rows from input_data that are not in predictions yet.

    An anti-join on id: the link between the tables is the shared id, so no
    separate "processed" flag column is needed in input_data.
    """
    stmt = (
        select(InputData)
        .where(InputData.id.not_in(select(Prediction.id)))
        .order_by(InputData.id)
        .limit(limit)
    )
    return list(session.scalars(stmt).all())


def run_once() -> int:
    """Execute one batch. Returns the number of predictions written."""
    init_db()
    model, target_names = load_model()

    with SessionLocal() as session:
        rows = fetch_unprocessed(session)
        if not rows:
            logger.info("No new data — skipping this run")
            return 0

        logger.info("Rows picked up for processing: %d", len(rows))

        # Build the DataFrame strictly in FEATURE_COLUMNS order: the model
        # was trained with those column names and validates them.
        X = pd.DataFrame([row.features() for row in rows], columns=FEATURE_COLUMNS)

        # One vectorised call for the whole batch instead of a per-row loop —
        # that is the point of batch inference: the fixed overhead is spread
        # across the entire batch.
        labels = model.predict(X)

        timestamp = utcnow()
        session.add_all(
            [
                Prediction(
                    id=row.id,
                    prediction=target_names[int(label)],
                    prediction_timestamp=timestamp,
                )
                for row, label in zip(rows, labels)
            ]
        )
        # A single commit for the whole batch: either every prediction of this
        # run lands in the database or none does — no half-written state.
        session.commit()

    logger.info("Predictions written: %d", len(rows))
    return len(rows)


if __name__ == "__main__":
    run_once()
