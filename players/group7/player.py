"""Group 7 jellyfish.

Each jellyfish dead-reckons its position in its lineage's frame, learns
where the zones are from what it senses, and passes all of it to its
offspring through memory. How much it can remember depends on the memory
size (see grid.memory_plan): compact fields from 5 bytes, exact zone maps
when memory allows, and below 5 bytes it simply reacts to what it senses.

At 16 bytes and above, one-way maps use immediate fall departure.

Modes (derived from memory each day, never stored):
  EXPLORE  founders that have not found food yet: learn the currents, then
           search the ocean.
  ROUTINE  food known: feed all spring and summer, breed in fall and winter.
           Every in/out reading keeps refining the zone centres.
"""

from __future__ import annotations

from functools import lru_cache
from itertools import pairwise
from math import hypot, sqrt

from core.action import Action
from core.depth import Depth
from core.player import Player
from core.seasons import Season
from core.snapshot import JellyfishSnapshot
from players.group7 import grid
from players.group7.bits import Layout
from players.group7.geometry import RADIUS, Point, delta, dist, shift
from players.group7.memory import State, Zone, load, quantize, store
from players.group7.planner import (
    MAPPED_ROUTE_MARGIN,
    PRED_MARGIN,
    ROUTE_MARGIN,
    all_routes,
    current_model,
    hold,
    hold_target,
    search_points,
    search_waypoint,
    travel,
)

REACHED = 30.0  # km: close enough to a search waypoint
TOLERANCE_STEPS = 2  # position quantization steps of slack in refine_centers
FIRST_GUESS = 0.5 * RADIUS  # km: a zone's centre is guessed this far past its edge

# Actions are immutable, so one per depth is built once and reused.
ACTIONS = tuple(Action(depth) for depth in Depth)
ZONES = tuple(Zone)


WAIT_TO_SPAWN = tuple(Action(depth, reproduce=False) for depth in Depth)
# All candidate sites lie well inside a 200-km breeding zone.
SPAWN_OFFSETS = (
    (0, 0),
    (90, 0),
    (65, 65),
    (0, 90),
    (-65, 65),
    (-90, 0),
    (-65, -65),
    (0, -90),
    (65, -65),
)


def coarse(displacement: Point) -> Point:
    """Round a relative displacement to 25 km for reusable route calculations."""
    return (round(displacement[0] / 25) * 25, round(displacement[1] / 25) * 25)


@lru_cache(maxsize=4096)
def travel_days(model, displacement: Point) -> float:
    if displacement == (0, 0):
        return 0.0
    return min((route[0] for route in all_routes(displacement, model)), default=360.0)


@lru_cache(maxsize=2048)
def spawn_offset(model, food: Point, predator: Point | None) -> Point:
    """Choose a safe interior birthplace with a short current-assisted trip to food.

    Inputs are reconstructed from this jellyfish's memory. Only the result of
    the same geometric calculation is reused across identical inputs.
    """

    def score(offset):
        # Where a predator overlaps breeding, prefer sites clear of its margin.
        shortfall = 0.0
        if predator is not None:
            shortfall = max(0.0, RADIUS + PRED_MARGIN - dist(offset, predator))
        days = travel_days(model, coarse(delta(offset, food)))
        return shortfall, days + 0.02 * hypot(*offset)

    return min(SPAWN_OFFSETS, key=score)


@lru_cache(maxsize=256)
def can_hold_position(headings: tuple[int, ...], bits: int) -> bool:
    """A mix of positive-speed currents can cancel if no angular gap exceeds 180 degrees."""
    circle = 1 << bits
    ordered = sorted(headings)
    gaps = [b - a for a, b in pairwise(ordered)]
    gaps.append(circle + ordered[0] - ordered[-1])
    return 2 * max(gaps) <= circle


def project(center: Point, pos: Point, inside: bool, tol: float) -> Point | None:
    """Closest point to `center` that agrees with an in/out reading at pos,
    or None if it already agrees."""
    d = dist(center, pos)
    if inside and d > RADIUS + tol:
        target = RADIUS + tol
    elif not inside and d < RADIUS - tol:
        target = RADIUS - tol
    else:
        return None
    if d < 1e-6:
        return None
    return shift(pos, delta(pos, center), target / d)


def ahead(pos: Point, vel, km: float) -> Point:
    """The point km further along our direction of travel."""
    speed = hypot(*vel)
    return shift(pos, vel, km / speed) if speed > 1e-9 else pos


def escape(pos: Point, pred: Point, model) -> int:
    """Depth that carries us out of the predator zone soonest: either back
    out, or straight through if no current points away from its centre."""
    rel = delta(pred, pos)  # our position relative to the predator centre
    best, best_days = 0, float("inf")
    for depth, (vx, vy) in enumerate(model.vels):
        # Days t until |rel + t v| = R, i.e. until we leave the disc.
        a = vx * vx + vy * vy
        b = 2 * (rel[0] * vx + rel[1] * vy)
        c = rel[0] ** 2 + rel[1] ** 2 - (RADIUS + PRED_MARGIN) ** 2
        disc = b * b - 4 * a * c
        days = (-b + sqrt(max(disc, 0.0))) / (2 * a) if a > 1e-12 else float("inf")
        if 0 < days < best_days:
            best, best_days = depth, days
    return best  # no exit found (estimate off): surface, the fastest way through


class Player7(Player):
    def __init__(self, memory_size, lifetime_days, rng):
        super().__init__(memory_size, lifetime_days, rng)
        plan = grid.memory_plan(memory_size)
        self.layout: Layout | None = plan[0]
        self.grid: grid.GridConfig | None = plan[1]
        # The search index lives in the feeding-centre slot until food is found.
        self.cols = 8 if self.layout and self.layout.feed_bits >= 5 else 5
        self.mapped = tuple(ZONES[z] for z in self.grid.zones) if self.grid else ()
        self.margin = MAPPED_ROUTE_MARGIN if Zone.PRED in self.mapped else ROUTE_MARGIN
        if self.layout:
            # Slack for our own position error when checking in/out readings.
            self.tol = TOLERANCE_STEPS * 1000.0 / (1 << self.layout.pos_bits) + 5.0

    # ================================================================ turn
    def act(self, snapshot: JellyfishSnapshot) -> Action:
        s = snapshot
        if self.layout is None:
            return self.reactive(s)

        st = load(s.memory, self.layout)
        founder = s.birth_year == 1 and s.birth_day_of_year == 1
        age = s.age_days

        if founder and age == 0:
            st.feed_b = self.rng.randrange(4)  # search variant

        # Dead reckoning: we drifted yesterday with the current we feel now.
        # Founders on day 1 and newborns on their first turn have not moved.
        moved = not (age == 0 or (age == 1 and not founder))
        if moved:
            st.x = (st.x + s.velocity[0]) % 1000.0
            st.y = (st.y + s.velocity[1]) % 1000.0
        st.headings[int(s.depth)] = quantize(s.heading, 360.0, self.layout.heading_bits)

        if not st.feed_known and s.in_feeding_zone:
            st.feed_known = True  # found food: guess its centre lies ahead
            st.set_center(Zone.FEED, ahead(st.pos, s.velocity, FIRST_GUESS))
        if s.in_predator_zone and st.pred_center() is None:
            st.set_pred(ahead(st.pos, s.velocity, FIRST_GUESS))
        mapped = self.update_grids(st, s)
        self.refine_centers(st, s, skip=mapped)

        if founder and age < 3:
            action = ACTIONS[age + 1]  # sample each depth once
        else:
            action = self.decide(st, s)
        store(st, s.memory, self.rng)
        return action

    @staticmethod
    def goal(s: JellyfishSnapshot) -> Zone:
        if s.season in (Season.FALL, Season.WINTER) and s.reproduction_capacity > 0:
            return Zone.BREED
        return Zone.FEED

    # ======================================================= zone learning
    def update_grids(self, st: State, s: JellyfishSnapshot) -> tuple[Zone, ...]:
        """Feed today's readings to the candidate grids (if memory has room)
        and copy their estimates into the centre fields. Returns the zones
        the grids now take care of."""
        cfg = self.grid
        if cfg is None:
            return ()
        readings = (s.in_feeding_zone, s.in_breeding_zone, s.in_predator_zone)
        pos = st.pos
        for zone in self.mapped:
            if not grid.observe(s.memory, cfg, zone, pos, readings[zone]):
                continue
            if zone == Zone.FEED:
                seen = st.feed_known
            elif zone == Zone.PRED:
                seen = st.pred_center() is not None
            else:
                seen = True
            center = grid.estimate(s.memory, cfg, zone) if seen else None
            if center is not None and zone == Zone.PRED:
                st.set_pred(center)
            elif center is not None:
                st.set_center(zone, center)
        return self.mapped

    def refine_centers(self, st: State, s: JellyfishSnapshot, skip=()) -> None:
        """Nudge each centre estimate to agree with today's in/out reading.

        Inside a zone means its centre is within RADIUS of us; outside means
        it is farther. When the estimate breaks that, project it back onto the
        boundary (with a tolerance for our own position error). This needs no
        extra memory and keeps every estimate honest, the predator's included.
        """
        if len(skip) == 3:
            return  # the maps take care of every zone
        tol = self.tol
        pred = st.pred_center() if Zone.PRED not in skip else None
        if pred is not None:
            fixed = project(pred, st.pos, s.in_predator_zone, tol)
            if fixed is not None:
                st.set_pred(fixed)
        # Breeding last: on small layouts it moves the whole frame.
        for zone, inside in (
            (Zone.FEED, s.in_feeding_zone),
            (Zone.BREED, s.in_breeding_zone),
        ):
            if zone in skip or (zone == Zone.FEED and not st.feed_known):
                continue
            fixed = project(st.center(zone), st.pos, inside, tol)
            if fixed is not None:
                self.set_center(st, s, zone, fixed)

    def set_center(self, st: State, s: JellyfishSnapshot, zone: Zone, p: Point) -> None:
        """Store a centre; if that moved the frame, move the maps with it."""
        step = self.grid.cell if self.grid else 0.0
        moved = st.set_center(zone, p, step)
        if moved is not None and self.grid is not None:
            kx, ky = round(moved[0] / step), round(moved[1] / step)
            grid.shift_frame(s.memory, self.grid, kx, ky)

    # ============================================================ decisions
    def decide(self, st: State, s: JellyfishSnapshot) -> Action:
        headings = tuple(st.headings)
        model = current_model(headings, self.layout.heading_bits)
        day = (s.year - 1) * 360 + s.day_of_year - 1
        pos = st.pos
        pred = st.pred_center()
        if s.in_predator_zone and pred is not None and dist(pos, pred) > RADIUS:
            # We are inside, so the centre is within RADIUS: pull it closer.
            pred = shift(pos, delta(pos, pred), 0.5 * RADIUS / dist(pos, pred))
            st.set_pred(pred)
        if self.memory_size >= 16 and not can_hold_position(
            headings, self.layout.heading_bits
        ):
            return self.one_way_action(st, s, model, day, pos, pred)
        zone = self.goal(s)
        inside = s.in_feeding_zone if zone == Zone.FEED else s.in_breeding_zone

        busy = inside and (
            s.season == Season.SUMMER
            if zone == Zone.FEED
            else s.season == Season.WINTER
        )
        if s.in_predator_zone and pred is not None and not busy:
            return ACTIONS[escape(pos, pred, model)]
        # Without a predator map, at least get through it quickly.
        hurry = s.in_predator_zone and not busy

        if not st.feed_known:
            return ACTIONS[self.explore(st, model, day, pred, hurry)]

        # Days until the zone is needed: feeding opens on day 91, births on
        # day 271. Where currents never cancel, this lets us wait upstream
        # instead of drifting through the zone before it is any use.
        # `need` is how long we must then stay: the rest of summer, or a day
        # per offspring (plus slack) in winter.
        doy = s.day_of_year
        if zone == Zone.BREED:
            lead = 271 - doy if s.season == Season.FALL else 0
            need = s.reproduction_capacity + 5
        elif s.season == Season.SUMMER:
            lead, need = 0, 181 - doy
        else:
            lead, need = (91 - doy) % 360, 90
        target = hold_target(st.center(zone), pred)
        return ACTIONS[
            hold(pos, target, model, day, pred, lead, hurry, need, self.margin)
        ]

    def one_way_action(self, st, s, model, day, pos, pred) -> Action:
        """Use a safe birthplace with a short onward trip to food on one-way maps."""
        if s.in_predator_zone:
            return ACTIONS[escape(pos, pred, model)] if pred is not None else ACTIONS[0]

        if not st.feed_known:
            return ACTIONS[self.explore(st, model, day, pred, False)]

        doy = s.day_of_year
        food = hold_target(st.center(Zone.FEED), pred)
        if self.goal(s) == Zone.BREED:
            center = st.center(Zone.BREED)
            relative_pred = coarse(delta(center, pred)) if pred is not None else None
            offset = spawn_offset(model, coarse(delta(center, food)), relative_pred)
            spawn = shift(center, offset)
            # Waiting in fall spends time drifting. Start the breeding trip now.
            depth = travel(pos, spawn, model, day, pred, False, self.margin)
            # In the first four winter days allow a short approach to the
            # preferred birthplace; then spend capacity anywhere legal.
            if (
                s.season == Season.WINTER
                and s.in_breeding_zone
                and doy < 275
                and dist(pos, spawn) > 100
                and s.age_days + 5 < self.lifetime_days
            ):
                return WAIT_TO_SPAWN[depth]
            return ACTIONS[depth]
        if s.season == Season.SUMMER:
            lead, need = 0, 181 - doy
        else:
            lead, need = (91 - doy) % 360, 90
        depth = hold(pos, food, model, day, pred, lead, False, need, self.margin)
        return ACTIONS[depth]

    def explore(self, st: State, model, day: int, pred, hurry: bool) -> int:
        """Search for the feeding zone by sweeping a lattice of waypoints.
        (Chasing the nearest unexplored grid cell zig-zags and was worse.)"""
        total = search_points(self.cols)
        for _ in range(total):
            target = search_waypoint(st.feed_a, st.feed_b, self.cols)
            near = dist(st.pos, target) < REACHED
            risky = pred is not None and dist(pred, target) < RADIUS + PRED_MARGIN
            if not (near or risky):
                break
            st.feed_a = (st.feed_a + 1) % total
        return travel(st.pos, target, model, day, pred, hurry, self.margin)

    # ================================================= too little memory
    @staticmethod
    def reactive(s: JellyfishSnapshot) -> Action:
        """Under 5 bytes there is no room for a map: react to what we sense."""
        if s.in_predator_zone:
            return Action(Depth.SURFACE)  # cross it as fast as possible
        breed = s.season in (Season.FALL, Season.WINTER) and s.reproduction_capacity > 0
        if s.in_breeding_zone if breed else s.in_feeding_zone:
            return Action(Depth.DEEP)  # linger where we need to be
        return Action(Depth((s.day_of_year // 30) % 4))  # roam: vary the current
