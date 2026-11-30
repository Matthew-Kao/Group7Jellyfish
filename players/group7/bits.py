"""Bit-level packing of the jellyfish memory.

The memory bytearray is treated as one long bit string (bit 0 is the most
significant bit of byte 0). Fields are written back to back, so a field can
straddle byte boundaries. Which fields exist, and how many bits each gets,
is decided by a `Layout` picked from the memory size. Memory left over
after the layout holds candidate-centre grids (see grid.py).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True)
class Layout:
    """How many bits each memory field gets (0 = field not stored)."""

    pos_bits: int  # per axis, dead-reckoned position
    heading_bits: int  # per depth, direction of that depth's current
    feed_bits: int  # per axis, feeding centre (or search state while unknown)
    breed_bits: int  # per axis; 0 = the breeding centre is the map's origin
    pred_bits: int  # per axis; 0 = no predator map

    @property
    def total_bits(self) -> int:
        return _codec(self)[0]

    @property
    def total_bytes(self) -> int:
        return _codec(self)[1]


def field_widths(layout: Layout) -> tuple[int, ...]:
    """Width of every stored field, in storage order."""
    widths = [layout.pos_bits] * 2 + [layout.heading_bits] * 4
    widths += [1, layout.feed_bits, layout.feed_bits]  # known flag + centre
    if layout.breed_bits:
        widths += [layout.breed_bits] * 2
    if layout.pred_bits:
        widths += [layout.pred_bits] * 2
    return tuple(widths)


# Used beside full grid maps (grid.memory_plan): an explicit breeding centre,
# so the frame never moves under the maps.
BIG_LAYOUT = Layout(24, 12, 12, 12, 12)  # 22 bytes

# Richest first; the breeding centre is the frame's origin in all of them.
# The 8-byte row was picked by comparing candidate splits over 30 oceans:
# fine current headings (6 bits) beat precise positions and zone centres,
# because the planner routes with the headings every single day.
LAYOUTS: tuple[Layout, ...] = (
    Layout(24, 12, 12, 0, 12),  # 19 bytes
    Layout(16, 8, 10, 0, 10),  # 14 bytes
    Layout(14, 7, 9, 0, 9),  # 12 bytes
    Layout(12, 6, 8, 0, 7),  # 10 bytes
    Layout(9, 6, 6, 0, 4),  # 8 bytes
    Layout(8, 4, 6, 0, 5),  # 7 bytes
    Layout(8, 3, 5, 0, 4),  # 6 bytes
    Layout(8, 3, 5, 0, 0),  # 5 bytes
)


def choose_layout(memory_size: int) -> Layout | None:
    """Best layout that fits in `memory_size` bytes, or None if none fits."""
    for layout in LAYOUTS:
        if layout.total_bytes <= memory_size:
            return layout
    return None


@lru_cache(maxsize=32)
def _codec(layout: Layout) -> tuple[int, int, tuple[tuple[int, int], ...]]:
    """(total bits, total bytes, (shift, mask) of every field inside the
    big-endian memory integer). Cached: this runs twice every turn."""
    bits = sum(field_widths(layout))
    nbytes = (bits + 7) // 8
    specs = []
    remaining = nbytes * 8
    for width in field_widths(layout):
        remaining -= width
        specs.append((remaining, (1 << width) - 1))
    return bits, nbytes, tuple(specs)


def field_specs(layout: Layout) -> tuple[tuple[int, int], ...]:
    return _codec(layout)[2]


def unpack(buffer: bytearray, layout: Layout) -> list[int]:
    """All fields of the memory, as unsigned integers in storage order."""
    _, nbytes, specs = _codec(layout)
    value = int.from_bytes(buffer[:nbytes], "big")
    return [(value >> shift) & mask for shift, mask in specs]


def pack(fields: list[int], buffer: bytearray, layout: Layout) -> None:
    """Write fields (in storage order) into the start of the buffer."""
    _, nbytes, specs = _codec(layout)
    value = 0
    for field, (shift, mask) in zip(fields, specs, strict=True):
        value |= (field & mask) << shift
    buffer[:nbytes] = value.to_bytes(nbytes, "big")
