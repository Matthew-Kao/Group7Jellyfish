"""Plane and torus geometry used by the planner and the zone estimator."""

from __future__ import annotations

from math import ceil, floor, hypot, sqrt

from core.constants import OCEAN_SIZE, ZONE_RADIUS

SIZE = OCEAN_SIZE
RADIUS = ZONE_RADIUS

Point = tuple[float, float]
Vec = tuple[float, float]


HALF = SIZE / 2

# delta / dist / shift run several times per turn, so they inline the
# arithmetic of core.geometry.torus_delta and wrap (same results, fewer calls).


def delta(p: Point, q: Point) -> Vec:
    """Shortest displacement from p to q on the torus."""
    dx = (q[0] - p[0]) % SIZE
    if dx > HALF:
        dx -= SIZE
    dy = (q[1] - p[1]) % SIZE
    if dy > HALF:
        dy -= SIZE
    return dx, dy


def dist(p: Point, q: Point) -> float:
    dx = (q[0] - p[0]) % SIZE
    if dx > HALF:
        dx -= SIZE
    dy = (q[1] - p[1]) % SIZE
    if dy > HALF:
        dy -= SIZE
    return hypot(dx, dy)


def shift(p: Point, v: Vec, scale: float = 1.0) -> Point:
    """p + scale * v, wrapped onto the torus."""
    x = (p[0] + scale * v[0]) % SIZE
    y = (p[1] + scale * v[1]) % SIZE
    # float modulo can return SIZE for tiny negative inputs
    return (0.0 if x >= SIZE else x), (0.0 if y >= SIZE else y)


def unit(v: Vec) -> Vec:
    n = hypot(*v)
    return (v[0] / n, v[1] / n) if n > 1e-12 else (0.0, 0.0)


def segment_disc_length(p: Point, d: Vec, center: Point, radius: float) -> float:
    """Length of the segment p -> p + d that lies inside the disc around
    `center`, counting every torus copy of the disc the segment passes."""
    seg_len = hypot(*d)
    if seg_len < 1e-9:
        return radius if dist(p, center) <= radius else 0.0
    x0, x1 = sorted((p[0], p[0] + d[0]))
    y0, y1 = sorted((p[1], p[1] + d[1]))
    total = 0.0
    a = d[0] * d[0] + d[1] * d[1]
    for i in range(
        floor((x0 - radius - center[0]) / SIZE),
        1 + ceil((x1 + radius - center[0]) / SIZE),
    ):
        cx = center[0] + i * SIZE
        if cx + radius < x0 or cx - radius > x1:
            continue
        for j in range(
            floor((y0 - radius - center[1]) / SIZE),
            1 + ceil((y1 + radius - center[1]) / SIZE),
        ):
            cy = center[1] + j * SIZE
            if cy + radius < y0 or cy - radius > y1:
                continue
            fx, fy = p[0] - cx, p[1] - cy
            b = 2 * (fx * d[0] + fy * d[1])
            c = fx * fx + fy * fy - radius * radius
            disc = b * b - 4 * a * c
            if disc <= 0:
                continue
            root = sqrt(disc)
            t0 = max(0.0, (-b - root) / (2 * a))
            t1 = min(1.0, (-b + root) / (2 * a))
            if t1 > t0:
                total += (t1 - t0) * seg_len
    return total


def _cross(a: Vec, b: Vec) -> float:
    return a[0] * b[1] - a[1] * b[0]


def origin_in_hull(vels: list[Vec]) -> bool:
    """Whether some mix of the velocities adds up to zero drift."""
    n = len(vels)
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                a, b, c = vels[i], vels[j], vels[k]
                s1 = _cross((b[0] - a[0], b[1] - a[1]), (-a[0], -a[1]))
                s2 = _cross((c[0] - b[0], c[1] - b[1]), (-b[0], -b[1]))
                s3 = _cross((a[0] - c[0], a[1] - c[1]), (-c[0], -c[1]))
                if (s1 >= 0 and s2 >= 0 and s3 >= 0) or (
                    s1 <= 0 and s2 <= 0 and s3 <= 0
                ):
                    return True
    return False


def min_drift_mix(vels: list[Vec]) -> tuple[int, int, float, Vec]:
    """Slowest net drift from mixing two currents: (a, b, f, drift) where
    riding `a` a fraction f of the days and `b` the rest drifts at `drift`."""
    best = (3, 3, 1.0, vels[3])
    best_norm = hypot(*vels[3])
    for a in range(4):
        for b in range(a + 1, 4):
            va, vb = vels[a], vels[b]
            e = (vb[0] - va[0], vb[1] - va[1])
            ee = e[0] * e[0] + e[1] * e[1]
            t = (
                0.0
                if ee < 1e-12
                else min(1.0, max(0.0, -(va[0] * e[0] + va[1] * e[1]) / ee))
            )
            w = (va[0] + t * e[0], va[1] + t * e[1])
            norm = hypot(*w)
            if norm < best_norm:
                best, best_norm = (a, b, 1.0 - t, w), norm
    return best
