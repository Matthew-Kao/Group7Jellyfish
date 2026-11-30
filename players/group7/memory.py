"""Decoded view of the jellyfish memory, and conversion to / from bits.

Every position lives in the lineage's own frame, which wraps onto
[0, 1000) km like the ocean. Positions and headings are stored as
fixed-point fractions of their full range (1000 km or 360 degrees), so
wrapping around is free integer overflow.

Small layouts store no breeding centre: the frame's origin *is* the breeding
centre estimate (a founder starts inside the breeding zone). Moving that
estimate shifts the whole frame instead.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from enum import IntEnum
from math import floor

from core.geometry import torus_delta
from players.group7.bits import Layout, pack, unpack

SIZE = 1000.0

Point = tuple[float, float]


class Zone(IntEnum):
    FEED = 0
    BREED = 1
    PRED = 2


def quantize(value: float, full_range: float, bits: int) -> int:
    """Nearest fixed-point step of `value` in [0, full_range), wrapping."""
    steps = 1 << bits
    return round(value / full_range * steps) % steps


def dequantize(q: int, full_range: float, bits: int) -> float:
    return q * full_range / (1 << bits)


def to_point(qx: int, qy: int, bits: int) -> Point:
    return dequantize(qx, SIZE, bits), dequantize(qy, SIZE, bits)


def from_point(p: Point, bits: int) -> tuple[int, int]:
    return quantize(p[0], SIZE, bits), quantize(p[1], SIZE, bits)


@dataclass(slots=True)
class State:
    """Everything a jellyfish remembers, decoded into plain numbers.

    Centres are kept as raw fixed-point integers; use the helper methods to
    read or write them as km.
    """

    layout: Layout
    x: float = 0.0
    y: float = 0.0
    headings: list[int] = field(default_factory=lambda: [0, 0, 0, 0])
    feed_known: bool = False
    feed_a: int = 0  # feeding centre x, or search waypoint index when unknown
    feed_b: int = 0  # feeding centre y, or search variant when unknown
    breed_x: int = 0
    breed_y: int = 0
    pred_x: int = 0  # (0, 0) = predator zone not seen yet
    pred_y: int = 0

    @property
    def pos(self) -> Point:
        return self.x, self.y

    def center(self, zone: Zone) -> Point:
        lay = self.layout
        if zone == Zone.FEED:
            steps = 1 << lay.feed_bits
            return self.feed_a * SIZE / steps, self.feed_b * SIZE / steps
        if lay.breed_bits:
            steps = 1 << lay.breed_bits
            return self.breed_x * SIZE / steps, self.breed_y * SIZE / steps
        return 0.0, 0.0  # the frame's origin

    def set_center(self, zone: Zone, p: Point, step: float = 0.0) -> Point | None:
        """Store a centre. On layouts whose breeding centre is the frame's
        origin, this moves the frame instead and returns the shift applied."""
        if zone == Zone.FEED:
            self.feed_a, self.feed_b = from_point(p, self.layout.feed_bits)
        elif self.layout.breed_bits:
            self.breed_x, self.breed_y = from_point(p, self.layout.breed_bits)
        else:
            return self.rebase(p, step)
        return None

    def rebase(self, p: Point, step: float = 0.0) -> Point | None:
        """Move the frame's origin to p, shifting everything stored with it,
        and return the shift (None if it rounds to nothing).

        The shift is rounded to the coarsest stored grid (or to `step`, e.g.
        a map cell) so every stored point moves exactly."""
        lay = self.layout
        coarsest = SIZE / (1 << min(b for b in (lay.feed_bits, lay.pred_bits) if b))
        step = max(step, coarsest)
        dx = round(torus_delta(0.0, p[0]) / step) * step
        dy = round(torus_delta(0.0, p[1]) / step) * step
        if dx == 0 and dy == 0:
            return None
        self.x, self.y = (self.x - dx) % SIZE, (self.y - dy) % SIZE
        if self.feed_known:
            fx, fy = self.center(Zone.FEED)
            self.set_center(Zone.FEED, ((fx - dx) % SIZE, (fy - dy) % SIZE))
        pred = self.pred_center()
        if pred is not None:
            self.set_pred(((pred[0] - dx) % SIZE, (pred[1] - dy) % SIZE))
        return dx, dy

    def pred_center(self) -> Point | None:
        bits = self.layout.pred_bits
        if not bits or not (self.pred_x or self.pred_y):
            return None
        steps = 1 << bits
        return self.pred_x * SIZE / steps, self.pred_y * SIZE / steps

    def set_pred(self, p: Point) -> None:
        if self.layout.pred_bits:
            qx, qy = from_point(p, self.layout.pred_bits)
            self.pred_x, self.pred_y = qx, qy or (0 if qx else 1)  # never (0, 0)


def load(buffer: bytearray, layout: Layout) -> State:
    """Decode the memory bytes into a State."""
    f = unpack(buffer, layout)
    steps = 1 << layout.pos_bits
    s = State(
        layout, f[0] * SIZE / steps, f[1] * SIZE / steps, f[2:6], bool(f[6]), f[7], f[8]
    )
    i = 9
    if layout.breed_bits:
        s.breed_x, s.breed_y = f[9], f[10]
        i = 11
    if layout.pred_bits:
        s.pred_x, s.pred_y = f[i], f[i + 1]
    return s


def encode_position(value: float, bits: int, rng: random.Random | None) -> int:
    """Fixed-point position. With an rng, round stochastically so the
    rounding error averages out instead of adding the same bias every day."""
    q = value / SIZE * (1 << bits)
    jitter = rng.random() if rng is not None else 0.5
    return floor(q + jitter) % (1 << bits)


def store(s: State, buffer: bytearray, rng: random.Random | None = None) -> None:
    """Encode the State back into the memory bytes."""
    layout = s.layout
    steps = 1 << layout.pos_bits
    # Same as encode_position, inlined: this runs every turn.
    jx = rng.random() if rng is not None else 0.5
    qx = floor(s.x / SIZE * steps + jx) % steps
    jy = rng.random() if rng is not None else 0.5
    qy = floor(s.y / SIZE * steps + jy) % steps
    f = [qx, qy, *s.headings, int(s.feed_known), s.feed_a, s.feed_b]
    if layout.breed_bits:
        f += [s.breed_x, s.breed_y]
    if layout.pred_bits:
        f += [s.pred_x, s.pred_y]
    pack(f, buffer, layout)
