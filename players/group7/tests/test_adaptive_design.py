"""Seasonal routing at low memory, with spanning and one-way maps."""

from math import cos, radians, sin
from random import Random

import pytest

from core.depth import Depth
from core.seasons import Season
from core.snapshot import JellyfishSnapshot
from players.group7 import player as policy
from players.group7.memory import State, Zone, load, quantize, store

NORTHBOUND = (344, 341, 20, 31)
SPANNING = (5, 100, 190, 275)


def prepared(memory_size, headings):
    player = policy.Player7(memory_size, 1080, Random(123))
    state = State(player.layout)
    state.x, state.y = 100, 450
    state.feed_known = True
    state.set_center(Zone.FEED, (100, 460))
    state.headings[:] = [quantize(h, 360, player.layout.heading_bits) for h in headings]
    return player, state


def snapshot(size=64, **updates):
    fields = {
        "day_of_year": 181,
        "year": 1,
        "birth_day_of_year": 1,
        "birth_year": 1,
        "season": Season.FALL,
        "depth": Depth.SURFACE,
        "heading": 344.0,
        "speed": 40.0,
        "velocity": (-11.025, -38.45),
        "in_feeding_zone": True,
        "in_breeding_zone": False,
        "in_predator_zone": False,
        "reproduction_capacity": 2,
        "memory": bytearray(size),
    }
    return JellyfishSnapshot(**(fields | updates))


@pytest.mark.parametrize(
    ("size", "headings", "expected_call"),
    [(8, NORTHBOUND, "hold"), (64, SPANNING, "hold"), (64, NORTHBOUND, "travel")],
)
def test_fall_departure_from_player_entry(monkeypatch, size, headings, expected_call):
    player, state = prepared(size, headings)
    angle = radians(headings[0])
    snap = snapshot(
        size, heading=headings[0], velocity=(40 * sin(angle), -40 * cos(angle))
    )
    store(state, snap.memory)
    calls = []

    def record(name):
        def choose(*args):
            calls.append((name, args))
            return Depth.MEDIUM

        return choose

    monkeypatch.setattr(policy, "hold", record("hold"))
    monkeypatch.setattr(policy, "travel", record("travel"))
    action = player.act(snap)
    assert action.depth == Depth.MEDIUM
    assert [name for name, _ in calls] == [expected_call]
    if expected_call == "hold":
        args = calls[0][1]
        assert args[5] == 90  # From day 181 until the start of winter.
        assert args[7] == snap.reproduction_capacity + 5


def test_offspring_uses_inherited_currents_without_restarting_exploration(monkeypatch):
    player, state = prepared(64, NORTHBOUND)
    state.x, state.y = 25, 40
    memory = bytearray(64)
    store(state, memory)
    parent_bytes = bytes(memory)
    # A parent spawns and drifts away on day 271. Its child first acts on day
    # 272 from the inherited position, before drifting for the first time.
    angle = radians(NORTHBOUND[2])
    child = snapshot(
        64,
        day_of_year=272,
        season=Season.WINTER,
        birth_day_of_year=271,
        depth=Depth.MEDIUM,
        heading=NORTHBOUND[2],
        speed=10.0,
        velocity=(10 * sin(angle), -10 * cos(angle)),
        memory=bytearray(memory),
        in_feeding_zone=False,
        in_breeding_zone=True,
        reproduction_capacity=0,
    )
    inherited = load(child.memory, player.layout)
    observed = []

    def capture(self, st, s, model, day, pos, pred):
        observed.append((list(st.headings), pos, st.feed_known, s.age_days))
        return policy.ACTIONS[Depth.DEEP]

    monkeypatch.setattr(policy.Player7, "one_way_action", capture)
    assert player.act(child).depth == Depth.DEEP
    assert observed == [(list(inherited.headings), inherited.pos, True, 1)]
    assert bytes(memory) == parent_bytes


@pytest.mark.parametrize(
    ("codes", "expected"),
    [
        ((0, 0, 0, 0), False),
        ((250, 0, 3, 9), False),
        ((0, 1, 2, 128), True),
        ((0, 1, 2, 127), False),
        ((0, 64, 128, 192), True),
    ],
)
def test_observed_headings_and_antipodal_boundary(codes, expected):
    assert policy.can_hold_position(codes, 8) is expected
