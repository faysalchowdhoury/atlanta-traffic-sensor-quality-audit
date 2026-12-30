import numpy as np
import pandas as pd

from atsqa import checks, health, impact


def test_confusion_and_mismatch_score():
    report = pd.DataFrame({"sensor_id": ["a", "a", "b", "b"],
                           "healthy": [True, True, True, False],
                           "degraded": [True, False, False, True]})
    for name in checks.CHECKS:
        report[name] = False
    table = health.confusion(report)
    assert table.loc["Log: healthy", "Data: degraded"] == 1
    assert table.loc["Log: fault", "Data: clean"] == 0
    summary = health.summarize(report)
    assert summary["degraded_share_of_healthy"] == 1 / 3
    assert summary["share_of_degraded_logged_healthy"] == 0.5
    scores = health.mismatch_scores(report).set_index("sensor_id").mismatch_score
    assert scores["a"] == 0.5 and scores["b"] == 0


def test_scats_health_needs_no_alarm_and_all_records():
    report = pd.DataFrame({"alarms": [0, 1, 0], "records": [96, 96, 95]})
    assert health.scats_health(report).tolist() == [True, False, False]


def test_delay_rises_with_volume():
    cycle, green = impact.timing(600, 2)
    low = impact.control_delay(300, cycle, green, 2)
    high = impact.control_delay(1200, cycle, green, 2)
    assert 0 < low < high


def test_repair_uses_approach_total_so_lane_shifts_are_not_double_counted(four_weeks):
    from atsqa.loaders import DayData

    lane1, lane2 = four_weeks.hours.copy(), four_weeks.hours.copy()
    lane2[14, 8] += lane1[14, 8]  # all traffic moves into lane 2 for one hour
    lane1[14, 8] = 1              # leaving lane 1 nearly empty
    meta = pd.concat([four_weeks.meta, four_weeks.meta.assign(lane=2, sensor_id="s-1-2")],
                     ignore_index=True)
    data = DayData(meta, np.concatenate([lane1, lane2]))
    masks = {"drop": np.zeros(data.hours.shape, dtype=bool)}
    masks["drop"][14, 8] = True
    _, recorded, repaired = impact.approaches(data, masks)
    assert abs(recorded[14, 8] - repaired[14, 8]) <= 5


def test_identical_series_have_no_excess_delay():
    meta = pd.DataFrame({"station_id": ["s"], "direction": [1], "lanes": [2]})
    volume = np.full((1, 24), 500.0)
    out = impact.evaluate(meta, volume, volume.copy())
    assert np.isclose(out.excess_delay_vh[0], 0) and not out.changed[0]
