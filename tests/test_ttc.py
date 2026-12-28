import numpy as np
import pytest

from src.ttc import DistanceFilter, filter_track


def approaching(speed, start=50.0, seconds=3.0, dt=0.1):
    times = np.arange(0, seconds, dt)
    return times, start - speed * times


def test_constant_approach_gives_the_right_speed_and_ttc():
    times, truth = approaching(speed=10)
    distance, speed, ttc = filter_track(times, truth)
    assert speed[-1] == pytest.approx(-10, abs=0.1)
    assert ttc[-1] == pytest.approx(truth[-1] / 10, abs=0.1)


def test_noisy_approach():
    times, truth = approaching(speed=10)
    noisy = truth * (1 + np.random.default_rng(0).normal(0, 0.05, len(truth)))
    distance, speed, ttc = filter_track(times, noisy)
    late = slice(15, None)
    assert np.abs(distance - truth)[late].mean() < np.abs(noisy - truth)[late].mean()
    assert speed[-1] == pytest.approx(-10, abs=2)
    assert ttc[-1] == pytest.approx(truth[-1] / 10, rel=0.25)


@pytest.mark.parametrize("speed", [0, -8])  # standing still, driving away
def test_no_ttc_unless_closing(speed):
    _, _, ttc = filter_track(*approaching(speed=speed))
    assert np.isnan(ttc).all()


def test_no_ttc_from_a_single_measurement():
    assert DistanceFilter(20).ttc() is None


def test_uneven_time_steps_and_a_missing_measurement():
    times = np.array([0, 0.1, 0.2, 0.5, 0.6, 1.0, 1.1, 1.2, 1.5, 2.0])
    measured = 40 - 5 * times
    measured[4] = np.nan
    distance, speed, _ = filter_track(times, measured)
    assert distance[4] == pytest.approx(37, abs=0.5)
    assert speed[-1] == pytest.approx(-5, abs=0.2)
