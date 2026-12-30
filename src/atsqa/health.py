"""Compare what a health log says with what the counts actually look like."""
from __future__ import annotations

import pandas as pd

from .checks import CHECKS


def scats_health(report: pd.DataFrame, expected_records: int = 96) -> pd.Series:
    """A SCATS detector-day is "healthy" when it logged no alarm and every interval."""
    return (report.alarms == 0) & (report.records == expected_records)


def attach_health(report: pd.DataFrame, health_log: pd.DataFrame) -> pd.DataFrame:
    """Join an external health log. Sensor-days absent from the log are dropped."""
    return report.merge(health_log, on=["sensor_id", "date"], how="inner")


def confusion(report: pd.DataFrame) -> pd.DataFrame:
    """2x2 counts: rows = what the log says, columns = what the data shows."""
    table = pd.crosstab(report.healthy.map({True: "Log: healthy", False: "Log: fault"}),
                        report.degraded.map({True: "Data: degraded", False: "Data: clean"}))
    return table.reindex(index=["Log: healthy", "Log: fault"],
                         columns=["Data: clean", "Data: degraded"], fill_value=0)


def summarize(report: pd.DataFrame) -> dict:
    healthy = report[report.healthy]
    faulted = report[~report.healthy]
    degraded = report[report.degraded]
    share = lambda frame, col: float(frame[col].mean()) if len(frame) else float("nan")
    return {
        "sensor_days": int(len(report)),
        "healthy_days": int(len(healthy)),
        "fault_days": int(len(faulted)),
        "degraded_share_of_healthy": share(healthy, "degraded"),
        "degraded_share_of_fault": share(faulted, "degraded"),
        "share_of_degraded_logged_healthy": share(degraded, "healthy"),
        "healthy_degraded_by_check": {c: int(healthy[c].sum()) for c in CHECKS},
    }


def mismatch_scores(report: pd.DataFrame) -> pd.DataFrame:
    """Per sensor: share of "healthy" days whose data is nevertheless degraded."""
    healthy = report[report.healthy]
    out = healthy.groupby("sensor_id").degraded.agg(healthy_days="size", degraded_days="sum")
    out["mismatch_score"] = out.degraded_days / out.healthy_days
    return out.sort_values(["mismatch_score", "degraded_days"], ascending=False).reset_index()
