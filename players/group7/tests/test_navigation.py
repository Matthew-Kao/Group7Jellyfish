import random
from math import cos, hypot, radians, sin

import pytest

from players.group7.geometry import (
    dist,
    min_drift_mix,
    origin_in_hull,
    segment_disc_length,
    shift,
)
from players.group7.memory import quantize
from players.group7.planner import current_model, hold, search_waypoint, travel

SPEEDS = (40.0, 20.0, 10.0, 5.0)


def velocity(depth, heading):
    h = radians(heading)
    return SPEEDS[depth] * sin(h), -SPEEDS[depth] * cos(h)


def test_segment_disc_length_wraps():
    # A horizontal segment through a disc that sits across the x = 0 edge.
    assert segment_disc_length(
        (800.0, 500.0), (400.0, 0.0), (0.0, 500.0), 100.0
    ) == pytest.approx(200.0)
    assert segment_disc_length((300.0, 500.0), (100.0, 0.0), (0.0, 500.0), 100.0) == 0.0


def test_min_drift_mix():
    vels = [velocity(d, h) for d, h in enumerate((0, 90, 180, 270))]
    assert origin_in_hull(vels)
    half_plane = [velocity(d, h) for d, h in enumerate((222, 342, 300, 20))]
    assert not origin_in_hull(half_plane)
    a, b, f, w = min_drift_mix(half_plane)
    mixed = tuple(f * half_plane[a][i] + (1 - f) * half_plane[b][i] for i in range(2))
    assert mixed == pytest.approx(w)
    assert hypot(*w) < 5.0


def drift(pos, depth, headings):
    """Move one day with the exact current at `depth`."""
    return shift(pos, velocity(depth, headings[depth]))


@pytest.mark.parametrize("seed", range(20))
def test_travel_reaches_any_target(seed):
    """Includes current sets that all point into one half-plane, which
    defeated the old greedy steering."""
    rng = random.Random(seed)
    headings = [rng.uniform(0, 360) for _ in range(4)]
    start = (rng.uniform(0, 1000), rng.uniform(0, 1000))
    target = (rng.uniform(0, 1000), rng.uniform(0, 1000))
    model = current_model(tuple(quantize(h, 360.0, 8) for h in headings), 8)
    pos, best = start, dist(start, target)
    for day in range(400):
        pos = drift(pos, travel(pos, target, model, day, None), headings)
        best = min(best, dist(pos, target))
    assert best < 30


@pytest.mark.parametrize("seed", range(10))
def test_hold_stays_in_zone(seed):
    rng = random.Random(100 + seed)
    headings = [rng.uniform(0, 360) for _ in range(4)]
    model = current_model(tuple(quantize(h, 360.0, 8) for h in headings), 8)
    target = (500.0, 500.0)
    pos = target
    for day in range(60):  # get onto the track
        pos = drift(pos, hold(pos, target, model, day, None), headings)
    inside = 0
    for day in range(60, 150):
        pos = drift(pos, hold(pos, target, model, day, None), headings)
        inside += dist(pos, target) < 200
    assert inside >= 45  # at least half of a 90-day summer


def test_hold_waits_in_zone_when_drift_is_slow():
    """Fall, waiting for winter births where currents never cancel but the
    drift is slow (1.4 km/day): staying put is enough, so the jellyfish must
    not loop around the ocean, and must still be in the zone for the ten
    winter days it needs to give birth."""
    headings = (0.0, 100.0, 170.0, 60.0)
    model = current_model(tuple(quantize(h, 360.0, 12) for h in headings), 12)
    assert not model.spanning
    target = (500.0, 500.0)
    pos = target
    for doy in range(181, 281):
        lead = 271 - doy if doy < 271 else 0
        pos = drift(pos, hold(pos, target, model, doy, None, lead, need=10), headings)
        assert dist(pos, target) < 200, doy


def test_search_lattice_covers_every_zone():
    for variant in range(4):
        points = [search_waypoint(k, variant) for k in range(24)]
        for cx in range(0, 1000, 50):
            for cy in range(0, 1000, 50):
                assert min(dist((cx, cy), p) for p in points) < 260
