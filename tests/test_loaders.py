import numpy as np
import pandas as pd

from atsqa import loaders


def test_generic_csv_sums_to_hours_and_drops_negatives(tmp_path):
    path = tmp_path / "city.csv"
    path.write_text("station_id,timestamp,volume\n"
                    "7,2025-01-01 08:00,10\n7,2025-01-01 08:15,15\n7,2025-01-01 09:00,-1\n")
    data = loaders.load(path)
    assert data.hours[0, 8] == 25
    assert np.isnan(data.hours[0, 9]) and np.isnan(data.hours[0, 10])


def test_federal_long_export(tmp_path):
    path = tmp_path / "dot.csv"
    path.write_text("state_cd,station_id,direction,lane,year,month,day,hours,veh_count\n"
                    "13,000078,1,1,2023,10,3,07:00,945\n")
    data = loaders.load(path)
    assert data.meta.sensor_id[0] == "000078-1-1" and data.hours[0, 7] == 945


def test_scats_file(tmp_path):
    row = {"NB_SCATS_SITE": 100, "QT_INTERVAL_COUNT": "2026-10-01", "NB_DETECTOR": 2}
    row.update({f"V{i:02d}": 5 for i in range(96)})
    row.update({"V04": -1, "CT_RECORDS": 96, "QT_VOLUME_24HOUR": 475, "CT_ALARM_24HOUR": 1})
    path = tmp_path / "scats.csv"
    pd.DataFrame([row]).to_csv(path, index=False)
    data = loaders.load(path)
    assert data.hours[0, 0] == 20 and np.isnan(data.hours[0, 1])
    assert data.meta.alarms[0] == 1 and data.meta.sensor_id[0] == "100-2"


def test_committed_atlanta_extract_loads():
    from atsqa.pipeline import GA_FILE

    data = loaders.load(GA_FILE)
    assert data.meta.station_id.nunique() == 20 and data.hours.shape[1] == 24


def test_health_log(tmp_path):
    path = tmp_path / "log.csv"
    path.write_text("sensor_id,date,status\nx,2025-01-01,OK\ny,2025-01-01,Broken\n")
    assert loaders.load_health_log(path).healthy.tolist() == [True, False]


def test_scats_float_columns_are_writable(tmp_path):
    row = {"NB_SCATS_SITE": 1, "QT_INTERVAL_COUNT": "2026-10-01", "NB_DETECTOR": 1}
    row.update({f"V{i:02d}": -1.0 if i == 0 else 2.0 for i in range(96)})
    row.update({"CT_RECORDS": 96, "CT_ALARM_24HOUR": 1})
    path = tmp_path / "scats.csv"
    pd.DataFrame([row]).to_csv(path, index=False)
    assert np.isnan(loaders.load(path).hours[0, 0])
