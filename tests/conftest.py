"""Small hand-built inputs. They exercise the code and are not traffic data."""
import numpy as np
import pandas as pd
import pytest

from atsqa.loaders import DayData

PROFILE = np.array([20, 15, 10, 12, 30, 90, 250, 480, 520, 400, 350, 360,
                    380, 370, 390, 450, 560, 600, 420, 300, 220, 150, 90, 40], dtype="float32")


@pytest.fixture
def four_weeks():
    """One sensor, 28 days, a repeating profile with a little day-to-day variation."""
    dates = pd.date_range("2025-03-03", periods=28)  # starts on a Monday
    hours = np.stack([PROFILE + (i % 3) + np.arange(24) % 2 for i in range(28)]).astype("float32")
    meta = pd.DataFrame({"sensor_id": "s-1-1", "station_id": "s", "direction": 1,
                         "lane": 1, "date": dates})
    return DayData(meta, hours)
