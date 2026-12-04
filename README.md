# Practical Task 7 — Batch Prediction Pipeline

A batch prediction pipeline that reads input data from a database, runs a
trained ML model on it, writes the predictions back into the database, and
does all of this automatically on a schedule.

Model/dataset: Iris classifier (`RandomForestClassifier`), the same dataset as
in practice-6.

## Architecture

```
  seed_data.py                 batch_predict.py                 check_db.py
  (data source)                (the pipeline)                   (inspection)
       │                              │                              │
       ▼                              │                              ▼
┌──────────────┐    1. read     ┌───────────┐                 ┌──────────────┐
│  input_data  │ ─────────────► │   model   │                 │ predictions  │
│   (table)    │                │ model.pkl │                 │   (table)    │
└──────────────┘                └───────────┘                 └──────────────┘
                                      │ 2. predict
                                      ▼ 3. write
                                ┌──────────────┐
                                │ predictions  │
                                └──────────────┘
                                      ▲
                                      │ every 5 minutes
                                ┌──────────────┐
                                │ scheduler.py │  (or cron)
                                └──────────────┘
```

The pipeline is **idempotent**: each run only processes rows from `input_data`
that have no row in `predictions` yet (anti-join on `id`). Without this, a job
running every 5 minutes would re-predict the same rows forever and duplicate
results.

## Database schema

Default storage is SQLite (`pipeline.db`), created automatically on first run.
All database coupling lives in a single `DATABASE_URL` variable, so the same
code runs on PostgreSQL without changes:

```bash
export DATABASE_URL="postgresql+psycopg2://user:pass@localhost:5432/mldb"
```

**input_data** — id + every feature in its own column

| column | type | description |
|---|---|---|
| id | INTEGER PK | row identifier |
| sepal_length | FLOAT | feature |
| sepal_width | FLOAT | feature |
| petal_length | FLOAT | feature |
| petal_width | FLOAT | feature |
| created_at | DATETIME | when the row arrived |

**predictions**

| column | type | description |
|---|---|---|
| id | INTEGER PK | same id as the `input_data` row |
| prediction | TEXT | predicted class (`setosa` / `versicolor` / `virginica`) |
| prediction_timestamp | DATETIME | when the prediction was made |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python train.py            # 1. train the model -> model.pkl
python seed_data.py -n 20  # 2. put 20 rows into input_data
python batch_predict.py    # 3. one batch run: read -> predict -> write
python check_db.py         # 4. inspect the tables
```

Then start the schedule:

```bash
python scheduler.py        # runs the batch now and every 5 minutes after
```

To watch it work, add more rows while the scheduler is running
(`python seed_data.py -n 10` in another terminal) — the next cycle picks them
up and `check_db.py` shows the new predictions.

Interval is configurable: `INTERVAL_MINUTES=10 python scheduler.py`

## Scheduling with cron (alternative)

`crontab.example` contains a ready line for `crontab -e`:

```
*/5 * * * * cd /path/to/pt7-batch-prediction && /usr/bin/python3 batch_predict.py >> logs/cron.log 2>&1
```

`batch_predict.py` is a plain one-shot script, so cron and APScheduler are
interchangeable — nothing in the pipeline depends on which one triggers it.

## Docker (optional, not required by the task)

```bash
docker build -t pt7-batch .
docker run --rm pt7-batch
```

The image trains the model at build time and runs `scheduler.py` as its
entrypoint.

## How the requirements are covered

| Requirement | Where |
|---|---|
| Reads input data from a database | `batch_predict.py` → `fetch_unprocessed()` |
| Runs a trained ML model on this data | `batch_predict.py` → `load_model()`, `model.predict()` |
| Stores prediction results back into the database | `batch_predict.py` → `predictions` insert + commit |
| Executes automatically on a schedule | `scheduler.py` (APScheduler, every 5 min) / `crontab.example` |
| `input_data` table: id + features in columns | `db.py` → `InputData` |
| `predictions` table: id, prediction, prediction_timestamp | `db.py` → `Prediction` |
| Script connects to the database | `db.py` → `create_engine(DATABASE_URL)` |
| Model training | `train.py` |

## Files

| file | purpose |
|---|---|
| `db.py` | connection + table definitions (`input_data`, `predictions`) |
| `train.py` | trains the classifier, saves `model.pkl` |
| `seed_data.py` | inserts new rows into `input_data` (simulates a data source) |
| `batch_predict.py` | the batch job: read → predict → write |
| `scheduler.py` | periodic execution via APScheduler |
| `crontab.example` | the same schedule via system cron |
| `check_db.py` | prints table counts and the latest predictions |
| `Dockerfile` | optional containerised run |

## Design notes

- **Batch, not online.** Unlike a FastAPI service (practice-6), nothing calls
  the model here. The job wakes up on a schedule, pulls a batch of rows,
  predicts in one vectorised call, and writes the results back. This is how
  most production ML runs: cheaper per row, and the answer is not needed
  within the same second.
- **One commit per batch.** Either all predictions of a run land in the
  database, or none — no half-written state if the process dies mid-run.
- **Feature order is pinned.** `FEATURE_COLUMNS` in `db.py` is the single
  source of truth, and the model is trained on a DataFrame with those names,
  so scikit-learn itself raises an error if the inference-time columns ever
  drift instead of silently producing wrong predictions.
- **The scheduler survives failures.** A failing run is logged and the
  scheduler continues with the next interval; `max_instances=1` prevents two
  overlapping batches.
- **Production would add** an `input_id` foreign key plus a model-version
  column in `predictions` (to keep a history of several predictions per row),
  and batch-level run metadata — left out here to match the schema the task
  asks for.
