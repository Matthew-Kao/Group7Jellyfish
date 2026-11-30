import random

import pytest

from players.group7.bits import BIG_LAYOUT
from players.group7.geometry import RADIUS, dist
from players.group7.grid import GridConfig, estimate, memory_plan, observe, shift_frame


def test_memory_plan():
    layout, cfg = memory_plan(1024)
    assert layout == BIG_LAYOUT and cfg == GridConfig(40, (0, 1, 2), 22)
    layout, cfg = memory_plan(200)
    assert layout == BIG_LAYOUT and cfg.size == 20 and cfg.zones == (0, 1, 2)
    layout, cfg = memory_plan(64)  # 14-byte layout + 50-byte predator map
    assert layout.total_bytes == 14 and cfg == GridConfig(20, (2,), 14)
    assert not layout.breed_bits  # frame origin = breeding centre
    layout, cfg = memory_plan(8)
    assert layout.total_bytes == 8 and cfg is None
    assert memory_plan(4) == (None, None)
    for size in range(5, 1025, 7):
        layout, cfg = memory_plan(size)
        used = layout.total_bytes + (len(cfg.zones) * cfg.nbytes if cfg else 0)
        assert used <= size


@pytest.mark.parametrize("center", [(500.0, 500.0), (980.0, 20.0)])
def test_readings_pin_down_the_centre(center):
    """Random in/out readings around a hidden zone narrow the grid onto it
    (the second centre straddles the wrap-around edge)."""
    cfg = GridConfig(40, (2,), 0)
    memory = bytearray(cfg.nbytes)
    rng = random.Random(3)
    for _ in range(400):
        pos = (rng.uniform(0, 1000), rng.uniform(0, 1000))
        observe(memory, cfg, 2, pos, dist(pos, center) <= RADIUS)
    assert dist(estimate(memory, cfg, 2), center) < 30


def test_shift_frame_moves_the_map_with_the_origin():
    """Moving the origin by whole cells moves the centre estimate by exactly
    the same amount in the new frame."""
    cfg = GridConfig(20, (2,), 0)
    memory = bytearray(cfg.nbytes)
    center = (500.0, 300.0)
    rng = random.Random(5)
    for _ in range(300):
        pos = (rng.uniform(0, 1000), rng.uniform(0, 1000))
        observe(memory, cfg, 2, pos, dist(pos, center) <= RADIUS)
    before = estimate(memory, cfg, 2)
    shift_frame(memory, cfg, 3, -2)  # origin moved by (+150 km, -100 km)
    after = estimate(memory, cfg, 2)
    expected = ((before[0] - 150) % 1000, (before[1] + 100) % 1000)
    assert after == pytest.approx(expected)
