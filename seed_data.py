"""
Inserts new rows into input_data — simulating a source that keeps supplying
fresh records (orders, customers, transactions).

This is what makes the schedule visible: add rows, and a few minutes later
new entries show up in the predictions table.

    python seed_data.py          # 10 rows
    python seed_data.py -n 50    # 50 rows
"""

import argparse
import random

from sklearn.datasets import load_iris

from db import FEATURE_COLUMNS, InputData, SessionLocal, init_db


def generate_rows(n: int) -> list[dict]:
    """Take real Iris samples and add a small amount of noise."""
    data = load_iris()
    rows = []
    for _ in range(n):
        sample = random.choice(data.data)
        rows.append(
            {
                col: round(float(value) + random.gauss(0, 0.15), 2)
                for col, value in zip(FEATURE_COLUMNS, sample)
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Insert rows into input_data")
    parser.add_argument("-n", "--count", type=int, default=10)
    args = parser.parse_args()

    init_db()
    rows = generate_rows(args.count)

    with SessionLocal() as session:
        session.add_all([InputData(**row) for row in rows])
        session.commit()

    print(f"Rows inserted into input_data: {len(rows)}")


if __name__ == "__main__":
    main()
