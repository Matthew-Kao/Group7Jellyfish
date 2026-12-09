"""Strategies for memories too small for a map (1-3 bytes).

With no room for a position, a jellyfish can only react to what it senses.
What it *can* keep is which current found each zone. Lineages whose choice
works have young, and those young inherit it. (Random mutation at birth was
tried and lost: 25 vs 70 mean population over 12 oceans.)
"""

from __future__ import annotations

from math import cos, floor, radians

from core.action import Action
from core.depth import Depth
from core.seasons import Season
from core.snapshot import JellyfishSnapshot

ACTIONS = tuple(Action(d) for d in Depth)
SURFACE, DEEP = ACTIONS[0], ACTIONS[3]


def seasonal(s: JellyfishSnapshot) -> Action:
    """Sit (slowest current) where we need to be, race (fastest) otherwise."""
    if s.in_predator_zone:
        return SURFACE
    if s.season == Season.SUMMER and not s.in_feeding_zone:
        return SURFACE
    if s.season == Season.WINTER and s.reproduction_capacity and not s.in_breeding_zone:
        return SURFACE
    return DEEP


class Tiny:
    """Seasonal pacing that learns which current finds each zone."""

    def __init__(self, memory_size: int, rng):
        self.rng = rng
        self.size = memory_size

    def act(self, s: JellyfishSnapshot) -> Action:
        return self.learn(s)

    # ------------------------------------------------------------ learn
    def learn(self, s: JellyfishSnapshot) -> Action:
        """Seasonal pacing, but each jellyfish remembers which current found
        each zone, and tries another after LIMIT fruitless days of looking.
        Byte 0: bits 0-1 food depth, 2-3 home depth, 4-7 days spent looking
        (in units of STEP days). The young inherit the depths that worked."""
        mem = s.memory
        b = mem[0]
        if s.age_days == 1 and not (s.birth_year == 1 and s.birth_day_of_year == 1):
            b &= 0x0F  # newborn: keep the genes, reset the counter
        feed_d, home_d, count = b & 3, (b >> 2) & 3, b >> 4
        act = DEEP
        if s.in_predator_zone:
            act = SURFACE
            looking = None
        elif s.season == Season.SUMMER and not s.in_feeding_zone:
            looking = "feed"
        elif (
            s.season == Season.WINTER
            and s.reproduction_capacity
            and not s.in_breeding_zone
        ):
            looking = "home"
        else:
            looking = None
            act = DEEP
        if looking is None:
            if s.in_feeding_zone or s.in_breeding_zone:
                count = 0
        else:
            if s.day_of_year % STEP == 0:
                count += 1
            if count * STEP >= LIMIT:
                count = 0
                if looking == "feed":
                    feed_d = NEXT[feed_d]
                else:
                    home_d = NEXT[home_d]
            act = ACTIONS[feed_d if looking == "feed" else home_d]
        mem[0] = feed_d | (home_d << 2) | (min(count, 15) << 4)
        return act


STEP = 4  # days per tick of the looking-counter
LIMIT = 48  # days of fruitless looking before trying another current
NEXT = (1, 2, 0, 0)  # surface -> shallow -> medium -> surface


# ------------------------------------------------------------------ hover
# Two currents pointing (nearly) opposite ways cancel out when ridden in the
# ratio of their speeds, which lets even a 1-byte jellyfish sit still.
# Founders spend their first weeks measuring pairs with the compass.
# Byte 0 after the survey: bits 5-7 the holding pair + 1 (0 none, 7 all
# currents parallel), bits 0-1 cruise current for food, 2-3 for home.
# During the survey: bits 2-3 are 11 (never a cruise current), and bits
# 0-1 + 4-7 hold a 6-bit compass reading.

SPEEDS = (40.0, 20.0, 10.0, 5.0)
# slowest leftover drift first: (10,5) (20,5) (40,5) (20,10) (40,10) (40,20)
PAIRS = ((2, 3), (1, 3), (0, 3), (1, 2), (0, 2), (0, 1))
# thresholds (km/day of leftover drift) for the strict, middle and loose pass
PASSES = (1.0, 2.5, 4.5)
ANGLES = 64
SURVEYING = 0x0C
NO_PAIR, ALIGNED = 0, 7
CRUISE_SWITCH = 1 / 45  # chance per day of trying another cruise current
PARALLEL_DEG = 12.0
PENETRATE = 60.0  # km to ride on past a zone's edge before holding (tried 1-250)
WINDOW_FEED = 45  # no holding pair: search for food from this day
WINDOW_BREED = 240  # ... and for home from this day (with capacity)


def residual(a: int, b: int, gap_deg: float) -> float:
    """km/day left over when a and b, gap_deg away from exactly opposite,
    are ridden in the ratio that would cancel them."""
    va, vb = SPEEDS[a], SPEEDS[b]
    return va * vb / (va + vb) * (2 * (1 - cos(radians(gap_deg)))) ** 0.5


def hover_depth(pair: int, day: int) -> int:
    a, b = PAIRS[pair]
    f = SPEEDS[b] / (SPEEDS[a] + SPEEDS[b])  # share of days on the faster one
    return a if floor((day + 1) * f) - floor(day * f) >= 1 else b


def _pack_compass(q: int) -> int:
    return SURVEYING | (q & 3) | (q >> 2) << 4


def _unpack_compass(b: int) -> int:
    return (b & 3) | (b >> 4) << 2


class Hover:
    """Measure a holding pair, cruise on inherited currents to find each
    zone, then sit still in it with the pair."""

    def __init__(self, memory_size: int, rng):
        self.rng = rng

    def _settle(self, mem, pair_code: int) -> None:
        rng = self.rng
        mem[0] = pair_code << 5 | rng.randrange(3) << 2 | rng.randrange(3)

    def _survey(self, s: JellyfishSnapshot):
        """Founders only. Returns today's depth, or None once settled."""
        mem, age = s.memory, s.age_days
        q = round(s.heading * ANGLES / 360) % ANGLES
        if age == 0:  # on the surface: remember its heading, ride deep
            mem[0] = _pack_compass(q)
            return 3
        if mem[0] & SURVEYING != SURVEYING:
            return None
        prev = _unpack_compass(mem[0])
        gap = abs(q - prev) * 360 / ANGLES
        gap = min(gap, 360 - gap)  # angle between yesterday's and today's
        n = len(PAIRS)
        if age == 1:  # deep vs surface: everything parallel?
            if gap <= PARALLEL_DEG:
                self._settle(mem, ALIGNED)
                return None
            mem[0] = _pack_compass(q)
            return PAIRS[0][0]
        k, phase = divmod(age - 2, 2)
        a, b = PAIRS[k % n]
        if phase == 0:  # we rode a: remember it, ride b
            mem[0] = _pack_compass(q)
            return b
        if residual(a, b, 180 - gap) <= PASSES[min(k // n, len(PASSES) - 1)]:
            self._settle(mem, k % n + 1)
            return None
        if k + 1 >= n * len(PASSES):
            self._settle(mem, NO_PAIR)
            return None
        mem[0] = _pack_compass(q)
        return PAIRS[(k + 1) % n][0]

    def act(self, s: JellyfishSnapshot) -> Action:
        mem, rng = s.memory, self.rng
        if s.birth_year == 1 and s.birth_day_of_year == 1:
            depth = self._survey(s)
            if depth is not None:
                return ACTIONS[0] if s.in_predator_zone else ACTIONS[depth]
        b = mem[0]
        code, deep_in, home_d, feed_d = b >> 5, b >> 4 & 1, b >> 2 & 3, b & 3
        if code == ALIGNED:
            return seasonal(s)
        doy = s.day_of_year
        breed = s.reproduction_capacity > 0 and doy > 180
        inside = s.in_breeding_zone if breed else s.in_feeding_zone
        d = home_d if breed else feed_d
        if s.in_predator_zone:
            depth = 0
        elif inside:
            # ride on a little way past the edge before sitting still
            if not deep_in and d <= 2 and rng.random() * PENETRATE >= SPEEDS[d]:
                depth = d
            else:
                deep_in = 1
                depth = hover_depth(code - 1, doy) if code else 3
        elif code == NO_PAIR and not (
            (WINDOW_FEED <= doy <= 180) if not breed else doy >= WINDOW_BREED
        ):
            depth, deep_in = 3, 0  # can't sit still anywhere: wait for the season
        else:
            deep_in = 0
            if d > 2 or rng.random() < CRUISE_SWITCH:
                d = rng.randrange(3)
            if breed:
                home_d = d
            else:
                feed_d = d
            depth = d
        mem[0] = code << 5 | deep_in << 4 | home_d << 2 | feed_d
        return ACTIONS[depth]