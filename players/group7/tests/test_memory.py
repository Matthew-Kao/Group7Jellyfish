import random

import pytest

from players.group7.bits import BIG_LAYOUT, LAYOUTS, choose_layout
from players.group7.memory import State, Zone, load, quantize, store


@pytest.mark.parametrize("layout", LAYOUTS)
def test_layout_fits_its_size(layout):
    assert layout.total_bits <= layout.total_bytes * 8
    assert choose_layout(layout.total_bytes) == layout


def test_choose_layout_by_size():
    assert choose_layout(4) is None  # too small for a map: reactive player
    for size in range(5, 30):
        assert choose_layout(size).total_bytes <= size
    assert choose_layout(1024) == LAYOUTS[0]


def test_worked_example_8_bytes():
    """Field-by-field encoding of the 8-byte layout."""
    layout = choose_layout(8)
    st = State(layout, x=250.0, y=731.0)
    st.headings = [quantize(h, 360.0, 6) for h in (222, 342, 300, 20)]
    assert st.headings == [39, 61, 53, 4]
    st.feed_known = True
    st.set_center(Zone.FEED, (560.7, 344.6))
    st.set_pred((965.9, 854.2))
    buf = bytearray(8)
    store(st, buf)  # no rng: round to nearest

    fields = [
        (128, 9), (374, 9),  # position x, y: 250 km, 731 km (1.95 km steps)
        (39, 6), (61, 6), (53, 6), (4, 6),  # headings in 5.6-degree steps
        (1, 1), (36, 6), (22, 6),  # feeding known, centre (15.6 km steps)
        (15, 4), (14, 4),  # predator centre (62.5 km steps)
    ]  # fmt: skip
    bits = "".join(format(v, f"0{w}b") for v, w in fields)
    assert len(bits) == 63  # one spare bit
    assert buf == (int(bits, 2) << 1).to_bytes(8, "big")


@pytest.mark.parametrize("layout", (BIG_LAYOUT, *LAYOUTS))
def test_round_trip(layout):
    rng = random.Random(1)
    st = State(layout, x=123.4, y=987.6)
    st.headings = [1, 2, 3, 0]
    st.feed_known = True
    st.set_center(Zone.FEED, (400.0, 600.0))
    st.set_pred((300.0, 300.0))
    if layout.breed_bits:
        st.set_center(Zone.BREED, (10.0, 20.0))
    buf = bytearray(layout.total_bytes + 3)
    store(st, buf, rng)
    back = load(buf, layout)
    step = 1000 / (1 << layout.pos_bits)
    assert abs(back.x - 123.4) <= step and abs(back.y - 987.6) <= step
    for field in ("headings", "feed_known", "feed_a", "feed_b", "breed_x", "pred_x"):
        assert getattr(back, field) == getattr(st, field), field
    assert buf[layout.total_bytes :] == bytearray(3)  # untouched tail


def test_stochastic_rounding_is_unbiased():
    """Adding the same small step every day must not drift away."""
    layout = choose_layout(5)  # coarsest positions: 3.9 km steps
    rng = random.Random(7)
    buf = bytearray(5)
    store(State(layout), buf, rng)
    for _ in range(1000):
        st = load(buf, layout)
        st.x = (st.x + 2.7) % 1000.0
        store(st, buf, rng)
    assert abs(load(buf, layout).x - 2700 % 1000) < 150


def test_predator_unknown_until_set():
    st = State(choose_layout(8))
    assert st.pred_center() is None  # all-zero slot means unknown
    st.set_pred((0.0, 0.0))  # a real estimate at the origin stays "known"
    assert st.pred_center() is not None
    assert State(choose_layout(5)).pred_center() is None  # no predator slot


def test_implicit_breeding_centre_moves_the_frame():
    """Small layouts: the origin is the breeding centre; moving it shifts
    our position and every stored point by the same (grid-rounded) amount."""
    st = State(choose_layout(6), x=100.0, y=900.0)  # feed 5 bits, predator 4
    assert st.center(Zone.BREED) == (0.0, 0.0)
    st.feed_known = True
    st.set_center(Zone.FEED, (500.0, 500.0))
    st.set_pred((250.0, 750.0))
    st.set_center(Zone.BREED, (125.0, 937.5))  # 2 steps east, 1 north (62.5 km)
    assert st.center(Zone.BREED) == (0.0, 0.0)
    assert st.pos == pytest.approx((-25.0 % 1000, 962.5))
    assert st.center(Zone.FEED) == pytest.approx((375.0, 562.5))
    assert st.pred_center() == pytest.approx((125.0, 812.5))
