"""Load public traffic-count files into one canonical "sensor-day" layout.

A :class:`DayData` holds one row per sensor per day in ``meta`` and the matching
24 hourly volumes in ``hours`` (NaN marks a missing or invalid hour).
"""
from __future__ import annotations

import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

HOUR_COLS = [f"hour_{h:02d}" for h in range(24)]


@dataclass
class DayData:
    meta: pd.DataFrame  # sensor_id, station_id, date (+ source-specific columns)
    hours: np.ndarray   # shape (len(meta), 24), float32, NaN = missing

    def __len__(self) -> int:
        return len(self.meta)

    def subset(self, mask) -> "DayData":
        mask = np.asarray(mask)
        return DayData(self.meta[mask].reset_index(drop=True), self.hours[mask])


def _clean(values: np.ndarray) -> np.ndarray:
    values = np.array(values, dtype="float32")
    values[values < 0] = np.nan
    return values


def load_tmas_wide(path, sep: str | None = None) -> DayData:
    """TMAS volume records: one row per station/direction/lane/day, 24 hour columns.

    Reads the CSV written by ``scripts/download_data.py`` and FHWA's
    pipe-delimited ``.VOL`` downloads that carry a header row.
    """
    path = Path(path)
    if sep is None:
        sep = "|" if path.suffix.lower() in {".vol", ".txt"} else ","
    df = pd.read_csv(path, sep=sep, dtype=str)
    df.columns = [c.strip().lower() for c in df.columns]
    year = df["year_record"].astype(int)
    year = year.where(year > 99, year + 2000)
    date = pd.to_datetime(dict(year=year, month=df["month_record"].astype(int),
                               day=df["day_record"].astype(int)))
    station = df["station_id"].str.strip()
    direction, lane = df["travel_dir"].astype(int), df["travel_lane"].astype(int)
    meta = pd.DataFrame({
        "sensor_id": station + "-" + direction.astype(str) + "-" + lane.astype(str),
        "station_id": station,
        "direction": direction,
        "lane": lane,
        "f_system": df["f_system"].str.strip(),
        "date": date,
    })
    return DayData(meta, _clean(df[HOUR_COLS].apply(pd.to_numeric, errors="coerce").to_numpy()))


def _from_long(df: pd.DataFrame) -> DayData:
    """Pivot long rows (sensor_id, station_id, date, hour, volume) to sensor-days."""
    wide = df.pivot_table(index=["sensor_id", "station_id", "date"], columns="hour",
                          values="volume", aggfunc="sum", min_count=1)
    wide = wide.reindex(columns=range(24))
    return DayData(wide.index.to_frame(index=False), _clean(wide.to_numpy()))


def load_dot_long(path) -> DayData:
    """CSV export of the TMAS volume datasets on data.transportation.gov."""
    df = pd.read_csv(path, dtype={"station_id": str})
    df["sensor_id"] = df.station_id + "-" + df.direction.astype(str) + "-" + df.lane.astype(str)
    df["date"] = pd.to_datetime(df[["year", "month", "day"]])
    df["hour"] = df.hours.astype(str).str.slice(0, 2).astype(int)
    df["volume"] = pd.to_numeric(df.veh_count, errors="coerce")
    return _from_long(df)


def load_generic(path, station_col="station_id", time_col="timestamp",
                 volume_col="volume", sensor_col=None) -> DayData:
    """Any municipal/GDOT CSV with one row per station per timestamp.

    Sub-hourly rows are summed to the hour.
    """
    raw = pd.read_csv(path)
    ts = pd.to_datetime(raw[time_col])
    station = raw[station_col].astype(str)
    df = pd.DataFrame({
        "station_id": station,
        "sensor_id": station if sensor_col is None else station + "-" + raw[sensor_col].astype(str),
        "date": ts.dt.normalize(),
        "hour": ts.dt.hour,
        "volume": pd.to_numeric(raw[volume_col], errors="coerce"),
    })
    df.loc[df.volume < 0, "volume"] = np.nan
    return _from_long(df)


def _scats_frame(handle) -> tuple[pd.DataFrame, np.ndarray]:
    df = pd.read_csv(handle)
    quarter = np.array(df[[f"V{i:02d}" for i in range(96)]], dtype="float32")  # writable copy
    quarter[quarter < 0] = np.nan
    hours = quarter.reshape(len(df), 24, 4).sum(axis=2)  # any bad quarter -> NaN hour
    site = df.NB_SCATS_SITE.astype(str)
    meta = pd.DataFrame({
        "sensor_id": site + "-" + df.NB_DETECTOR.astype(str),
        "station_id": site,
        "date": pd.to_datetime(df.QT_INTERVAL_COUNT.astype(str).str.slice(0, 10)),
        "records": df.CT_RECORDS.astype("int16"),
        "alarms": df.CT_ALARM_24HOUR.astype("int32"),
    })
    return meta, hours


def load_scats(path) -> DayData:
    """Victorian SCATS signal-volume CSV, or a monthly ZIP of daily CSVs.

    Keeps the controller's own health fields (``records``, ``alarms``).
    """
    path = Path(path)
    if path.suffix.lower() == ".zip":
        parts = []
        with zipfile.ZipFile(path) as zf:
            for name in sorted(n for n in zf.namelist() if n.lower().endswith(".csv")):
                with zf.open(name) as handle:
                    parts.append(_scats_frame(handle))
    else:
        parts = [_scats_frame(path)]
    meta = pd.concat([m for m, _ in parts], ignore_index=True)
    return DayData(meta, np.concatenate([h for _, h in parts]))


def load_health_log(path, sensor_col="sensor_id", date_col="date", status_col="status",
                    healthy_values=("ok", "healthy", "good", "operational")) -> pd.DataFrame:
    """A sensor health log: one row per sensor per day with a status string."""
    raw = pd.read_csv(path, dtype={sensor_col: str})
    return pd.DataFrame({
        "sensor_id": raw[sensor_col],
        "date": pd.to_datetime(raw[date_col]).dt.normalize(),
        "healthy": raw[status_col].astype(str).str.strip().str.lower().isin(healthy_values),
    })


def load(path, fmt: str = "auto", **kwargs) -> DayData:
    """Load ``path``, sniffing the format from its header when ``fmt='auto'``."""
    loaders = {"tmas": load_tmas_wide, "dot": load_dot_long,
               "scats": load_scats, "generic": load_generic}
    if fmt == "auto":
        if str(path).lower().endswith(".zip"):
            fmt = "scats"
        else:
            sep = "|" if str(path).lower().endswith((".vol", ".txt")) else ","
            cols = {c.strip().lower() for c in pd.read_csv(path, sep=sep, nrows=0).columns}
            if "hour_00" in cols:
                fmt = "tmas"
            elif "veh_count" in cols:
                fmt = "dot"
            elif "nb_scats_site" in cols:
                fmt = "scats"
            else:
                fmt = "generic"
    return loaders[fmt](path, **kwargs)
