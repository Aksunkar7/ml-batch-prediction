"""
Scheduler: runs the batch job every N minutes inside a single process.

The alternative is system cron (see crontab.example). APScheduler is more
convenient here because the schedule lives in the repository and works the
same way inside Docker, where system cron is usually absent.
"""

import logging
import os
from datetime import datetime, timezone

from apscheduler.schedulers.blocking import BlockingScheduler

from batch_predict import run_once

INTERVAL_MINUTES = int(os.getenv("INTERVAL_MINUTES", "5"))

logger = logging.getLogger("scheduler")


def job() -> None:
    try:
        run_once()
    except Exception:
        # A failed run must not kill the scheduler: log it and wait for the
        # next interval.
        logger.exception("Batch run failed")


def main() -> None:
    scheduler = BlockingScheduler(timezone="UTC")
    scheduler.add_job(
        job,
        trigger="interval",
        minutes=INTERVAL_MINUTES,
        # Fire once at startup instead of waiting out the first interval.
        # The timestamp must be timezone-aware (UTC): the scheduler runs in
        # UTC and would read a naive datetime.now() as a UTC time, delaying
        # the first run by the local UTC offset.
        next_run_time=datetime.now(timezone.utc),
        # If the previous run is still going, do not start a second one.
        max_instances=1,
        coalesce=True,
        id="batch_prediction",
    )

    logger.info("Scheduler started, interval: %d min", INTERVAL_MINUTES)
    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        logger.info("Scheduler stopped")


if __name__ == "__main__":
    main()
