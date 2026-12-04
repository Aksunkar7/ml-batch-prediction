"""Small utility: show the current state of the database."""

from sqlalchemy import func, select

from db import InputData, Prediction, SessionLocal, init_db


def main() -> None:
    init_db()
    with SessionLocal() as session:
        total = session.scalar(select(func.count()).select_from(InputData))
        done = session.scalar(select(func.count()).select_from(Prediction))

        print(f"input_data:  {total} rows")
        print(f"predictions: {done} rows")
        print(f"waiting to be processed: {total - done}\n")

        rows = session.execute(
            select(
                Prediction.id, Prediction.prediction, Prediction.prediction_timestamp
            )
            .order_by(Prediction.prediction_timestamp.desc(), Prediction.id.desc())
            .limit(10)
        ).all()

        print("Latest predictions:")
        print(f"{'id':>5} | {'prediction':<12} | prediction_timestamp")
        print("-" * 50)
        for row in rows:
            print(f"{row.id:>5} | {row.prediction:<12} | {row.prediction_timestamp}")


if __name__ == "__main__":
    main()
