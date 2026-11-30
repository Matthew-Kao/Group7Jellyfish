"""Choosing a depth to travel to a point, or to hold station near one.

Everything here is stateless: the route is re-planned every day from the
dead-reckoned position, which also corrects for any drift in our estimates.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import cos, floor, hypot, pi, sin

from core.constants import CURRENT_SPEEDS
from players.group7.geometry import (
    RADIUS,
    SIZE,
    Point,
    Vec,
    delta,
    dist,
    min_drift_mix,
    origin_in_hull,
    segment_disc_length,
    shift,
    unit,
)

NEAR = 45.0  # km: closer than about one day of surface travel -> greedy steps
HOLD_RADIUS = 50.0  # km: how far we let ourselves wander from a hold point
TRACK_HALF = 150.0  # km: half-length of the drift track through a hold point
TRACK_WIDTH = 60.0  # km: how far off the drift track we tolerate
MAX_LEAD = 60  # days: never wait further upstream than this
LATE_SLACK = 40.0  # km: how far behind schedule we tolerate before looping
PRED_MARGIN = 25.0  # km: safety margin around the predator zone
# How wide a berth routes give the predator estimate. Without a predator map
# the estimate is typically 70-120 km off when we clip the zone (we avoid
# it, so we rarely learn more), and a wide berth pays. A map is much more
# accurate, so the wide berth there only costs detours. Chosen by sweeping
# 25/50/75/110 km over 30 oceans.
ROUTE_MARGIN = 75.0  # km, no predator map
MAPPED_ROUTE_MARGIN = 25.0  # km, with a predator map
PRED_WEIGHT = 30.0  # cost of one day in the predator zone, in travel days

# Torus copies of the target, as offsets in km.
IMAGES_NEAR = tuple((i * SIZE, j * SIZE) for i in (-1, 0, 1) for j in (-1, 0, 1))
IMAGES_FAR = tuple(
    (i * SIZE, j * SIZE)
    for i in range(-3, 4)
    for j in range(-3, 4)
    if max(abs(i), abs(j)) >= 2
)
LONG_TRIP = 30.0  # days: routes longer than this also try wrapping further


def all_routes(d0: Vec, model: CurrentModel) -> list:
    """Routes to every nearby torus copy of the target; also the copies two
    or three wraps away when nothing close is quick (narrow current fans)."""
    options = _routes(d0, model, IMAGES_NEAR)
    if not options or min(options)[0] > LONG_TRIP:
        options += _routes(d0, model, IMAGES_FAR)
    return options


@dataclass(frozen=True)
class CurrentModel:
    """What we can do with the four currents, derived from their headings."""

    vels: tuple[Vec, ...]
    # (a, b, inverse matrix m00, m01, m10, m11) for each independent pair
    pairs: tuple[tuple[int, int, float, float, float, float], ...]
    spanning: bool  # True if some mix of currents can hold perfectly still
    mix: tuple[int, int, float]  # slowest drift: ride a a fraction f, else b
    drift: Vec  # velocity of that slowest mix


@lru_cache(maxsize=256)
def current_model(headings: tuple[int, ...], bits: int) -> CurrentModel:
    """Build (and cache) the model for quantized headings."""
    vels = []
    for depth, q in enumerate(headings):
        angle = q * 2 * pi / (1 << bits)
        speed = CURRENT_SPEEDS[depth]
        vels.append((speed * sin(angle), -speed * cos(angle)))
    pairs = []
    for a in range(4):
        for b in range(a + 1, 4):
            (ax, ay), (bx, by) = vels[a], vels[b]
            det = ax * by - bx * ay
            if abs(det) > 1e-6:
                pairs.append((a, b, by / det, -bx / det, -ay / det, ax / det))
    a, b, f, w = min_drift_mix(vels)
    spanning = origin_in_hull(vels) or hypot(*w) < 0.3
    return CurrentModel(tuple(vels), tuple(pairs), spanning, (a, b, f), w)


def bresenham(day: int, fraction: float) -> bool:
    """True on about `fraction` of days, spread out evenly over time."""
    return floor((day + 1) * fraction) - floor(day * fraction) >= 1


def greedy(
    d: Vec,
    model: CurrentModel,
    pos: Point | None = None,
    pred: Point | None = None,
    margin: float = ROUTE_MARGIN,
) -> int:
    """Depth whose current ends today closest to the displacement d,
    refusing (if possible) to end the day in known predator water."""
    best, best_err = 3, float("inf")
    for depth, (vx, vy) in enumerate(model.vels):
        err = hypot(d[0] - vx, d[1] - vy)
        if (
            pred is not None
            and pos is not None
            and dist(shift(pos, (vx, vy)), pred) <= RADIUS + margin
        ):
            err += 1000.0
        if err < best_err:
            best, best_err = depth, err
    return best


def travel(
    pos: Point,
    target: Point,
    model: CurrentModel,
    day: int,
    pred: Point | None,
    hurry: bool = False,
    margin: float = ROUTE_MARGIN,
) -> int:
    """Depth to ride today on the cheapest route to target.

    A route is a mix of two currents (a days on one, b on the other) that adds
    up to the displacement to some torus copy of the target. It can be ridden
    three ways: interleaved (a straight line), or all of one current first
    and then the other (two dog-legs that pass the predator zone on opposite
    sides). Its cost is its length in days plus a penalty for days spent near
    the predator zone. With `hurry` we take the faster current today.
    """
    d0 = delta(pos, target)
    if hypot(*d0) <= NEAR:
        return greedy(d0, model, pos, pred, margin)

    options = all_routes(d0, model)
    if not options:
        return greedy(d0, model)

    if pred is None:
        _, na, nb, a, b, _ = min(options)
        order = "mix"
    else:
        options.sort()
        best, best_cost = None, float("inf")
        for days, na, nb, a, b, d in options:
            if days >= best_cost:
                break
            for how, cost in _ride_costs(
                pos, d, days, na, nb, a, b, model, pred, margin
            ):
                if cost < best_cost:
                    best, best_cost = (na, nb, a, b, how), cost
        na, nb, a, b, order = best
    if hurry and na >= 1 and nb >= 1:
        return min(a, b)  # lower depth = faster current
    if order == "a first":
        return a if na >= 1 else b
    if order == "b first":
        return b if nb >= 1 else a
    return a if bresenham(day, na / (na + nb)) else b


def _ride_costs(pos, d, days, na, nb, a, b, model, pred, margin):
    """(how to ride, cost) for the three ways of riding one route."""
    r = RADIUS + margin
    va, vb = model.vels[a], model.vels[b]
    straight = segment_disc_length(pos, d, pred, r) * days / max(hypot(*d), 1e-9)
    yield "mix", days + PRED_WEIGHT * straight
    for order, (n1, v1), (n2, v2) in (
        ("a first", (na, va), (nb, vb)),
        ("b first", (nb, vb), (na, va)),
    ):
        if n1 < 1 or n2 < 1:
            continue
        leg1 = (v1[0] * n1, v1[1] * n1)
        corner = shift(pos, leg1)
        leg2 = (v2[0] * n2, v2[1] * n2)
        exposed = segment_disc_length(pos, leg1, pred, r) / hypot(*v1)
        exposed += segment_disc_length(corner, leg2, pred, r) / hypot(*v2)
        yield order, days + PRED_WEIGHT * exposed


def _routes(d0: Vec, model: CurrentModel, images) -> list:
    """(days, days on a, days on b, a, b, displacement) of every two-current
    route to each torus copy of the target. The hottest loop of the player."""
    out = []
    append = out.append
    x0, y0 = d0
    pairs = model.pairs
    for ox, oy in images:
        dx, dy = x0 + ox, y0 + oy
        for a, b, m00, m01, m10, m11 in pairs:
            na = m00 * dx + m01 * dy
            if na < -1e-9:
                continue
            nb = m10 * dx + m11 * dy
            if nb < -1e-9:
                continue
            days = na + nb
            if days > 1e-9:
                append(
                    (
                        days,
                        max(na, 0.0),
                        max(nb, 0.0),
                        a,
                        b,
                        (dx, dy),
                    )
                )
    return out


@lru_cache(maxsize=1024)
def loop_days(model: CurrentModel, tens_of_km: int) -> float:
    """Days to get back upstream by tens_of_km * 10 km along the drift
    track. Depends only on the currents and the distance, so it is cached."""
    u = unit(model.drift)
    back = (-u[0] * tens_of_km * 10.0, -u[1] * tens_of_km * 10.0)
    return min((o[0] for o in all_routes(back, model)), default=float("inf"))


def hold(
    pos: Point,
    target: Point,
    model: CurrentModel,
    day: int,
    pred: Point | None,
    lead: int = 0,
    hurry: bool = False,
    need: int = 90,
    margin: float = ROUTE_MARGIN,
) -> int:
    """Depth that keeps us near target.

    If some mix of currents cancels out, wander around target greedily.
    Otherwise ride the slowest mix along a track through target. `lead` is
    how many days remain before we must be in the zone, and `need` how many
    days we must then stay. We wait upstream so the drift carries us along
    the track for exactly that window. When we are too far downstream we
    loop back around, but only if we would otherwise drift off the end of
    the track before the job is done, and the loop fits in the lead time.
    """
    if model.spanning:
        d = delta(pos, target)
        if hypot(*d) > HOLD_RADIUS:
            return travel(pos, target, model, day, pred, hurry, margin)
        return greedy(d, model, pos, pred, margin)

    u = unit(model.drift)
    n = (-u[1], u[0])
    speed = hypot(*model.drift)
    rel = delta(target, pos)
    along = rel[0] * u[0] + rel[1] * u[1]
    across = rel[0] * n[0] + rel[1] * n[1]
    # Where we want to be when the window opens, then today (further upstream).
    at_open = max(-TRACK_HALF, TRACK_HALF - speed * need)
    start = at_open - speed * min(lead, MAX_LEAD)
    lowest = min(start, -TRACK_HALF) - NEAR
    on_track = abs(across) <= TRACK_WIDTH and lowest <= along <= TRACK_HALF
    if on_track and along > start + LATE_SLACK:
        # Behind schedule. Loop back only if staying would carry us off the
        # end of the track too early, and the loop fits before the window.
        too_late = along + speed * (lead + need) > TRACK_HALF
        loop = loop_days(model, round((along - start) / 10.0))
        if too_late and lead > loop + 5:
            return travel(pos, shift(target, u, start), model, day, pred, hurry, margin)
    if on_track:
        a, b, f = model.mix
        if f >= 0.999:
            return a
        if f <= 0.001:
            return b
        # The slowest mix drifts straight along the track; its two currents
        # push to opposite sides of it, so pick whichever steers us back.
        va = model.vels[a]
        a_across = va[0] * n[0] + va[1] * n[1]
        return a if (across > 0) == (a_across < 0) else b
    upstream = shift(target, u, start)
    return travel(pos, upstream, model, day, pred, hurry, margin)


def hold_target(center: Point, pred: Point | None) -> Point:
    """Zone centre, pushed away from an overlapping predator zone."""
    if pred is None:
        return center
    gap = dist(pred, center)
    if gap >= 2 * RADIUS + PRED_MARGIN or gap < 1e-6:
        return center
    push = min(120.0, (2 * RADIUS + PRED_MARGIN - gap) / 2)
    return shift(center, unit(delta(pred, center)), push)


# ---------------------------------------------------------------- search
SEARCH_ROWS = 3


def search_points(cols: int) -> int:
    return SEARCH_ROWS * cols


def search_waypoint(index: int, variant: int, cols: int = 8) -> Point:
    """Waypoint `index` of the founder's sweep, relative to its birth spot.

    Rows are 333 km apart, so every radius-200 zone crosses one of them;
    `cols` waypoints per row (fewer when memory only has room for a small
    index). Variants start at different points of the sweep and sweep along
    a different axis, so founders fan out instead of all searching alike.
    """
    total = search_points(cols)
    k = (index + (variant >> 1) * (total // 2)) % total
    row, col = divmod(k, cols)
    if row % 2:
        col = cols - 1 - col
    a = (col + 1) * SIZE / cols
    b = (row + 0.5) * SIZE / SEARCH_ROWS
    return (a % SIZE, b % SIZE) if variant & 1 == 0 else (b % SIZE, a % SIZE)
