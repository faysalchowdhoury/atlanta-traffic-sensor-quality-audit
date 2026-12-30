import numpy as np

from atsqa import checks


def flags(data, day, **kwargs):
    report, _ = checks.run_checks(data, **kwargs)
    return {name for name in checks.CHECKS if report[name].iloc[day]}


def test_clean_data_has_no_flags(four_weeks):
    report, _ = checks.run_checks(four_weeks)
    assert not report.degraded.any()


def test_missing_hour(four_weeks):
    four_weeks.hours[14, 8] = np.nan
    assert flags(four_weeks, 14) == {"missing"}


def test_stuck_needs_a_long_enough_run(four_weeks):
    four_weeks.hours[14, 9:12] = 355
    assert "stuck" not in flags(four_weeks, 14)
    four_weeks.hours[14, 9:13] = 355
    assert "stuck" in flags(four_weeks, 14)


def test_repeated_small_night_counts_are_not_stuck():
    hours = np.full((1, 24), 3, dtype="float32")
    assert not checks.stuck_mask(hours).any()


def test_daytime_zeros_and_dead_day(four_weeks):
    four_weeks.hours[14, 8:10] = 0
    four_weeks.hours[15] = 0
    assert flags(four_weeks, 14) == {"zero"}
    assert flags(four_weeks, 15) == {"zero"}


def test_spike_and_drop(four_weeks):
    four_weeks.hours[14, 12] = 1500
    four_weeks.hours[15, 16:18] = 60
    assert flags(four_weeks, 14) == {"spike"}
    assert flags(four_weeks, 15) == {"drop"}


def test_holiday_is_exempt_from_drop(four_weeks):
    four_weeks.hours[14, 16:18] = 60
    assert flags(four_weeks, 14, holidays=["2025-03-17"]) == set()


def test_capacity_ceiling_is_opt_in(four_weeks):
    four_weeks.hours[14, 17] = 3000
    assert "overcap" not in flags(four_weeks, 14)
    assert "overcap" in flags(four_weeks, 14, t=checks.Thresholds(max_hourly=2400))


def test_region_wide_low_day_is_not_blamed_on_sensors(four_weeks):
    from atsqa.loaders import DayData
    import pandas as pd

    metas, hours = [], []
    for k in range(10):
        meta = four_weeks.meta.assign(sensor_id=f"s{k}")
        h = four_weeks.hours.copy()
        h[14, 7:19] *= 0.1
        metas.append(meta)
        hours.append(h)
    data = DayData(pd.concat(metas, ignore_index=True), np.concatenate(hours))
    report, _ = checks.run_checks(data)
    day = report.date == four_weeks.meta.date[14]
    assert report[day].regional_event.all()
    assert not report[day]["drop"].any()
