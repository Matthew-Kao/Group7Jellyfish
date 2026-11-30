"""Group 7 jellyfish: map the zones, design one safe yearly loop, ride it.

1. Position: add up the current we rode each day (dead reckoning).
2. Currents: ride each depth once at the start to learn all four.
3. Zones are circles of radius 200 km. Every in/out reading rules out
   possible centres, so each zone (feeding, breeding, predator) gets
   pinned down over time.
4. Once feeding and breeding are known, design a 360-day loop: stay in the
   feeding zone all summer, travel, stay in the breeding zone in early
   winter, travel back, keeping clear of the predator zone.
   If the currents can cancel out we sit still; if not, we drift as slowly
   as possible and the loop wraps around the ocean.
5. Everyone follows the loop. Babies are born on it and inherit it.
6. Founders search a 4x4 grid of points until they find food.
"""

import struct
from itertools import pairwise
from math import cos, hypot, inf, pi, sin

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


SIZE = 1000.0
HALF = SIZE / 2
R = 200.0  # zone radius
YEAR = 360

# ---- tuning ---------------------------------------------------------------
GS = 20.0  # spacing of candidate zone centres (km)
WH = 11  # candidate window half-width, in cells
WN = 2 * WH + 1
TOL = 15.0  # >= half-diagonal of a candidate cell
NREPS = 16  # candidate centres kept as a summary of each zone
HEAD = 1.12  # plans use at most 1/HEAD of top speed (room to catch up)
JOIN_KM = 70.0  # further than this from the loop: plan a way back
PRED_KM = 45.0  # design margin around the predator zone
IN_KM = 20.0  # design margin inside feeding/breeding zones
UNKNOWN = 0.002  # design risk per day in water we never visited
VGRID = 32  # visited map is 32 x 32 cells

OFFS = [((i % WN - WH) * GS, (i // WN - WH) * GS) for i in range(WN * WN)]
MASKB = (WN * WN + 7) // 8
RING = [(cos(a * pi / 4), sin(a * pi / 4)) for a in range(8)]

# ---- memory layout --------------------------------------------------------
# core: magic, birth year/day, x, y, 4 velocities, known mask, can-hover,
#       slowest drift (wx, wy), flags
CORE = struct.Struct("<BHHff8fBBffB")
# state: explore node, nodes done, last design day, loop score, loop ok,
#        plan kind, probe flip
STATE = struct.Struct("<BHifBBB")
PLAN = struct.Struct("<B12f")  # up to 4 keyframes (day, x, y)
CYCLE = struct.Struct("<B44f")  # up to 14 keyframes, then loop shift (Lx, Ly)
# zone: active, window origin, n alive, centroid, spread, n reps,
#       n alive at last design, rep indices; followed by the alive bitmask
ZHEAD = struct.Struct("<BffHfffBH16H")
O_STATE = CORE.size
O_PLAN = O_STATE + STATE.size
O_CYCLE = O_PLAN + PLAN.size
O_ZONE = O_CYCLE + CYCLE.size
ZSIZE = ZHEAD.size + MASKB
O_VIS = O_ZONE + 3 * ZSIZE
NEED = O_VIS + VGRID * VGRID // 8

X, Y, VEL, KNOWN, HOVER, WX, WY, FLAGS = 3, 4, 5, 13, 14, 15, 16, 17
NODE, DONE, LAST, SCORE, CYC_OK, PKIND, FLIP = range(7)
FEED_Z, BREED_Z, PRED_Z = 0, 1, 2
JOIN, EXPLORE, PROBE, CHASE = 1, 2, 3, 4  # plan kinds

def ahead(pos: Point, vel, km: float) -> Point:
    """The point km further along our direction of travel."""
    speed = hypot(*vel)
    return shift(pos, vel, km / speed) if speed > 1e-9 else pos

# ---- geometry -------------------------------------------------------------
def td(a, b):
    """Shortest signed distance from a to b on the wrapping ocean."""
    d = (b - a) % SIZE
    return d - SIZE if d > HALF else d


def tdist(ax, ay, bx, by):
    return hypot(td(ax, bx), td(ay, by))


def cross(ox, oy, ax, ay, bx, by):
    return (ax - ox) * (by - oy) - (ay - oy) * (bx - ox)


def convex_hull(pts):
    pts = sorted(set(pts))
    if len(pts) < 3:
        return pts
    lo, up = [], []
    for p in pts:
        while len(lo) >= 2 and cross(*lo[-2], *lo[-1], *p) <= 0:
            lo.pop()
        lo.append(p)
    for p in reversed(pts):
        while len(up) >= 2 and cross(*up[-2], *up[-1], *p) <= 0:
            up.pop()
        up.append(p)
    return lo[:-1] + up[:-1]


class Geo:
    """What the four currents allow (built from memory, never stored)."""

    def __init__(self, c):
        self.v = [(c[VEL + 2 * d], c[VEL + 2 * d + 1]) for d in range(4)]
        h = self.hull = convex_hull(self.v)
        n = len(h)
        # we can sit still iff mixing currents can cancel out
        self.hover = n >= 3 and all(
            cross(h[i][0], h[i][1], h[(i + 1) % n][0], h[(i + 1) % n][1], 0.0, 0.0)
            > 1e-6
            for i in range(n)
        )
        self.w = (0.0, 0.0)  # slowest average velocity
        if not self.hover:
            best = min(self.v, key=lambda p: hypot(*p))
            for i in range(n):
                (ax, ay), (bx, by) = h[i], h[(i + 1) % n]
                ex, ey = bx - ax, by - ay
                ll = ex * ex + ey * ey
                f = 0.0 if ll == 0 else max(0.0, min(1.0, -(ax * ex + ay * ey) / ll))
                p = (ax + f * ex, ay + f * ey)
                if hypot(*p) < hypot(*best):
                    best = p
            self.w = best

    def interval(self, dx, dy):
        """(fewest, most) days to cover (dx, dy) at a steady average velocity,
        or None if impossible."""
        dist = hypot(dx, dy)
        if dist < 1e-6:
            return (0.0, inf) if self.hover else None
        ux, uy = dx / dist, dy / dist
        h = self.hull
        n = len(h)
        ts = []
        for i in range(n):
            ax, ay = h[i]
            bx, by = h[(i + 1) % n]
            ex, ey = bx - ax, by - ay
            den = ux * ey - uy * ex
            if abs(den) < 1e-12:
                continue
            t = (ax * ey - ay * ex) / den
            s = (ax * uy - ay * ux) / den
            if t >= -1e-9 and -1e-9 <= s <= 1 + 1e-9:
                ts.append(max(t, 0.0))
        if not ts or max(ts) < 1e-9:
            return None
        rmin = 0.0 if self.hover else min(ts)
        return dist / max(ts), (inf if rmin < 1e-9 else dist / rmin)


# ---- zones: candidate centres --------------------------------------------
def zone_read(mem, k):
    """(reps, cx, cy, spread, n_alive, n_at_design) or None if never seen."""
    h = ZHEAD.unpack_from(mem, O_ZONE + k * ZSIZE)
    if not h[0]:
        return None
    reps = [(h[1] + OFFS[i][0], h[2] + OFFS[i][1]) for i in h[9 : 9 + h[7]]]
    return reps, h[4], h[5], h[6], h[3], h[8]


def pick_reps(alive):
    if len(alive) <= NREPS:
        return alive
    pos = {(i % WN, i // WN): i for i in alive}
    hull = [pos[p] for p in convex_hull(list(pos))]
    if len(hull) >= NREPS:
        step = len(hull) / NREPS
        return [hull[int(j * step)] for j in range(NREPS)]
    rest = [i for i in alive if i not in hull]
    step = len(rest) / (NREPS - len(hull))
    return hull + [rest[int(j * step)] for j in range(NREPS - len(hull))]


def zone_store(mem, k, p0x, p0y, mask, nad):
    alive = [i for i in range(WN * WN) if mask >> i & 1]
    n = len(alive)
    mx = sum(OFFS[i][0] for i in alive) / n
    my = sum(OFFS[i][1] for i in alive) / n
    sp = max(hypot(OFFS[i][0] - mx, OFFS[i][1] - my) for i in alive)
    reps = pick_reps(alive)
    off = O_ZONE + k * ZSIZE
    ZHEAD.pack_into(
        mem, off, 1, p0x, p0y, n, (p0x + mx) % SIZE, (p0y + my) % SIZE, sp,
        len(reps), nad, *(reps + [0] * (NREPS - len(reps))),
    )  # fmt: skip
    mem[off + ZHEAD.size : off + ZSIZE] = mask.to_bytes(MASKB, "little")


def zone_init(mem, k, x, y):
    lim = (R + TOL) ** 2
    mask = sum(1 << i for i, (ox, oy) in enumerate(OFFS) if ox * ox + oy * oy <= lim)
    zone_store(mem, k, x, y, mask, 0)


def zone_observe(mem, k, inside, x, y, cheap):
    """Rule out centres that disagree with today's reading. True if changed."""
    off = O_ZONE + k * ZSIZE
    h = ZHEAD.unpack_from(mem, off)
    if not h[0]:
        if inside:
            zone_init(mem, k, x, y)
            return True
        return False
    d, sp = tdist(x, y, h[4], h[5]), h[6]
    if inside:
        if d + sp <= R + TOL - 0.5:
            return False
    elif d - sp >= R - TOL + 0.5 or (cheap and h[3] > 40):
        return False
    mask = int.from_bytes(mem[off + ZHEAD.size : off + ZSIZE], "little")
    p0x, p0y = h[1], h[2]
    new = m = mask
    while m:
        low = m & -m
        m ^= low
        ox, oy = OFFS[low.bit_length() - 1]
        dd = tdist(x, y, p0x + ox, p0y + oy)
        if (dd > R + TOL) if inside else (dd < R - TOL):
            new ^= low
    if new == mask:
        return False
    if not new:  # readings disagree (should not happen): start over
        if inside:
            zone_init(mem, k, x, y)
        else:
            mem[off] = 0
        return True
    zone_store(mem, k, p0x, p0y, new, h[8])
    return True


def pred_replay(mem):
    """Every cell we visited safely had a point outside the predator zone:
    rule out centres that would have covered all of it."""
    off = O_ZONE + PRED_Z * ZSIZE
    h = ZHEAD.unpack_from(mem, off)
    if not h[0] or h[3] <= 1:
        return False
    cell = SIZE / VGRID
    lim = R - TOL - 0.71 * cell
    reach = R + h[6] + cell
    pts = []
    for b in range(VGRID * VGRID):
        if mem[O_VIS + (b >> 3)] >> (b & 7) & 1:
            px, py = (b % VGRID + 0.5) * cell, (b // VGRID + 0.5) * cell
            if tdist(px, py, h[4], h[5]) <= reach:
                pts.append((px, py))
    mask = int.from_bytes(mem[off + ZHEAD.size : off + ZSIZE], "little")
    new = m = mask
    while m:
        low = m & -m
        m ^= low
        ox, oy = OFFS[low.bit_length() - 1]
        cx, cy = h[1] + ox, h[2] + oy
        if any(tdist(px, py, cx, cy) < lim for px, py in pts):
            new ^= low
    if new == mask or not new:
        return False
    zone_store(mem, PRED_Z, h[1], h[2], new, h[8])
    return True


def sure_margin(z, x, y):
    """How far inside zone z the point surely is (negative: maybe outside)."""
    return R - max(tdist(x, y, rx, ry) for rx, ry in z[0])


def pred_margin(zp, x, y):
    if zp is None:
        return inf
    return min(tdist(x, y, rx, ry) for rx, ry in zp[0]) - R


def pred_frac(zp, x, y, margin):
    """Rough chance that (x, y) is in the predator zone (plus margin)."""
    if zp is None:
        return 0.0
    reps, cx, cy, sp = zp[:4]
    if tdist(x, y, cx, cy) > R + margin + sp:
        return 0.0
    lim = R + margin
    return sum(1 for rx, ry in reps if tdist(x, y, rx, ry) <= lim) / len(reps)


def vis_bit(x, y):
    return (int(y % SIZE * VGRID / SIZE) % VGRID) * VGRID + int(
        x % SIZE * VGRID / SIZE
    ) % VGRID


def known(vis, x, y):
    b = vis_bit(x, y)
    return vis[b >> 3] >> (b & 7) & 1


# ---- loops and plans ------------------------------------------------------
def cycle_read(mem):
    v = CYCLE.unpack_from(mem, O_CYCLE)
    return (
        [(v[1 + 3 * i], v[2 + 3 * i], v[3 + 3 * i]) for i in range(v[0])],
        v[43],
        v[44],
    )


def cycle_write(mem, cyc):
    ks, lx, ly = cyc
    flat = [a for k in ks for a in k]
    CYCLE.pack_into(mem, O_CYCLE, len(ks), *(flat + [0.0] * (42 - len(flat))), lx, ly)


def cycle_ref(cyc, tau):
    """Where the loop is on (absolute) day tau."""
    ks, lx, ly = cyc
    t0 = ks[0][0]
    tt = t0 + (tau - t0) % YEAR
    n = len(ks)
    for i in range(n):
        ta, xa, ya = ks[i]
        if i + 1 < n:
            tb, xb, yb = ks[i + 1]
        else:
            tb, xb, yb = t0 + YEAR, ks[0][1] + lx, ks[0][2] + ly
        if tt < tb or i == n - 1:
            f = 0.0 if tb <= ta else min(1.0, (tt - ta) / (tb - ta))
            return (xa + f * (xb - xa)) % SIZE, (ya + f * (yb - ya)) % SIZE
    return 0.0, 0.0  # no keyframes (never expected)


def plan_read(mem):
    v = PLAN.unpack_from(mem, O_PLAN)
    return [(v[1 + 3 * i], v[2 + 3 * i], v[3 + 3 * i]) for i in range(v[0])]


def plan_write(mem, ks):
    flat = [a for k in ks[:4] for a in k]
    PLAN.pack_into(mem, O_PLAN, len(ks[:4]), *(flat + [0.0] * (12 - len(flat))))


def plan_ref(ks, tau):
    if tau <= ks[0][0]:
        return ks[0][1] % SIZE, ks[0][2] % SIZE
    for (ta, xa, ya), (tb, xb, yb) in pairwise(ks):
        if tau <= tb:
            f = 0.0 if tb <= ta else (tau - ta) / (tb - ta)
            return (xa + f * (xb - xa)) % SIZE, (ya + f * (yb - ya)) % SIZE
    return ks[-1][1] % SIZE, ks[-1][2] % SIZE


def durations(ivs, span, exact):
    """Days per segment. exact: they must add up to span."""
    base = [min(a * HEAD, b) for a, b in ivs]
    if not exact:
        return base
    if sum(base) > span + 1e-6 or sum(b for _, b in ivs) < span - 1e-6:
        return None
    extra = span - sum(base)
    caps = [min(b, span) - c for (_, b), c in zip(ivs, base)]
    tot = sum(caps)
    if tot <= 1e-9:
        return base if abs(extra) < 1e-6 else None
    return [c + extra * cp / tot for c, cp in zip(base, caps)]


def path_risk(sx, sy, segs, durs, zp, vis):
    risk = 0.0
    x, y = sx, sy
    for (dx, dy), days in zip(segs, durs):
        n = max(1, int(days / 3))
        for k in range(1, n + 1):
            px, py = x + dx * k / n, y + dy * k / n
            r = pred_frac(zp, px, py, PRED_KM)
            if not known(vis, px, py):
                r += UNKNOWN
            risk += r * days / n
        x, y = x + dx, y + dy
    return risk


def plan_leg(geo, zp, vis, sx, sy, t0, qx, qy, t1, exact):
    """Cheapest path (1 or 2 straight segments) from (sx, sy) on day t0 to
    torus point (qx, qy). exact: arrive exactly on day t1; otherwise go
    near top speed. Returns (segments, days, risk, late) or None."""
    span = t1 - t0
    dx0, dy0 = td(sx, qx), td(sy, qy)
    opts = [
        [(dx0 + SIZE * i, dy0 + SIZE * j)] for i in range(-2, 3) for j in range(-2, 3)
    ]
    wps = []
    if zp is not None:  # detours around the predator zone
        rr = R + zp[3] + 110
        wps += [(zp[1] + rr * cx, zp[2] + rr * cy) for cx, cy in RING]
    dd = hypot(dx0, dy0) or 1.0
    nx, ny = -dy0 / dd, dx0 / dd
    for o in (-300, -150, 150, 300):  # sideways detours
        wps.append((sx + dx0 / 2 + nx * o, sy + dy0 / 2 + ny * o))
    if exact and not geo.hover:  # go fast, then drift slowly (or the reverse)
        wx, wy = geo.w
        fast = [geo.interval(dx0 + SIZE * i, dy0 + SIZE * j) for i in (-1, 0, 1) for j in (-1, 0, 1)]  # fmt: skip
        slack = span - HEAD * min((iv[0] for iv in fast if iv), default=span)
        for s in {15.0, 45.0, slack, 0.6 * slack, 0.3 * slack}:
            if s > 1:
                wps += [(qx - wx * s, qy - wy * s), (sx + wx * s, sy + wy * s)]
    for px, py in wps:
        ax, ay = td(sx, px), td(sy, py)
        bx, by = td(px, qx), td(py, qy)
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                opts.append([(ax, ay), (bx + SIZE * i, by + SIZE * j)])
    cands = []
    for segs in opts:
        ivs = [geo.interval(dx, dy) for dx, dy in segs]
        if None in ivs:
            continue
        durs = durations(ivs, span, exact)
        if durs is None:
            continue
        length = sum(hypot(dx, dy) for dx, dy in segs)
        late = 0.0 if exact else max(0.0, sum(durs) - span)
        cands.append((5 * late + 0.003 * length, segs, durs, late))
    if not cands:
        return None
    cands.sort(key=lambda c: c[0])
    best, bcost = None, inf
    for base, segs, durs, late in cands[:15]:
        if base >= bcost:
            break
        risk = path_risk(sx, sy, segs, durs, zp, vis)
        cost = base + 100 * risk
        if cost < bcost:
            best, bcost = (segs, durs, risk, late), cost
    return best


def chain(ks, t, x, y, segs, durs):
    """Append the keyframes of a path; return where it ends."""
    for (dx, dy), days in zip(segs, durs):
        t, x, y = t + days, x + dx, y + dy
        ks.append((t, x, y))
    return t, x, y


def anchors(z, zp, k):
    """Up to k points deep inside zone z and away from the predator zone."""
    cx, cy = z[1], z[2]
    out = []
    for gx in range(-9, 10):
        for gy in range(-9, 10):
            if gx * gx + gy * gy > 90:
                continue
            x, y = (cx + gx * 20) % SIZE, (cy + gy * 20) % SIZE
            m = sure_margin(z, x, y)
            if m >= IN_KM:
                out.append((min(m, pred_margin(zp, x, y) - PRED_KM, 120.0), x, y))
    return spread_pick(out, k)


def lines(z, zp, w, span, k):
    """Up to k start points for a slow drift through zone z lasting span days."""
    cx, cy = z[1], z[2]
    n = max(2, span // 3)
    out = []
    for gx in range(-5, 6):
        for gy in range(-5, 6):
            if gx * gx + gy * gy > 25:
                continue
            ax = cx + gx * 40 - w[0] * span / 2
            ay = cy + gy * 40 - w[1] * span / 2
            good = bad = 0.0
            for s in range(n + 1):
                px, py = ax + w[0] * span * s / n, ay + w[1] * span * s / n
                pf = pred_frac(zp, px, py, PRED_KM)
                if pf > 0:
                    bad += pf
                elif sure_margin(z, px, py) >= IN_KM:
                    good += 1
            out.append((good - 5 * bad, ax % SIZE, ay % SIZE))
    return spread_pick(out, k)


def spread_pick(scored, k):
    """Best k (score, x, y), at least 40 km apart."""
    scored.sort(reverse=True)
    picked = []
    for sc, x, y in scored:
        if all(tdist(x, y, px, py) >= 40 for _, px, py in picked):
            picked.append((sc, x, y))
            if len(picked) == k:
                break
    return picked


def fits(geo, sx, sy, qx, qy, span, exact):
    """Fewest days for a straight trip (exact: one that can last span days)."""
    dx0, dy0 = td(sx, qx), td(sy, qy)
    best = inf
    for i in (-2, -1, 0, 1, 2):
        for j in (-2, -1, 0, 1, 2):
            iv = geo.interval(dx0 + SIZE * i, dy0 + SIZE * j)
            if iv is not None and iv[0] * HEAD < best and (not exact or span <= iv[1]):
                best = iv[0] * HEAD
    return best


def loop_hover(geo, zp, vis, af, ab):
    """Sit at af all summer, go to ab, sit there in early winter, go back."""
    fx, fy = af
    fall = plan_leg(geo, zp, vis, fx, fy, 180, ab[0], ab[1], 270, False)
    if fall is None:
        return None
    ks = [(180.0, fx, fy)]
    a1, x, y = chain(ks, 180.0, fx, fy, fall[0], fall[1])
    spring = plan_leg(geo, zp, vis, x, y, 0, fx, fy, 160, False)
    if spring is None:
        return None
    ts = sum(spring[1])
    dep = max(a1 + 10, min(290.0, 450 - ts - 3))
    if dep + ts >= 539:
        return None
    ks.append((dep, x, y))
    _, x, y = chain(ks, dep, x, y, spring[0], spring[1])
    return ks, round((x - fx) / SIZE) * SIZE, round((y - fy) / SIZE) * SIZE


def loop_drift(geo, zp, vis, a, b, ws):
    """Drift through the feeding zone all summer and the breeding zone for
    20 days from day ws; the legs between take exactly the time left."""
    w = geo.w
    ax, ay = a
    sx, sy = ax + 90 * w[0], ay + 90 * w[1]
    fall = plan_leg(geo, zp, vis, sx, sy, 180, b[0], b[1], ws, True)
    if fall is None:
        return None
    ks = [(90.0, ax, ay), (180.0, sx, sy)]
    _, x, y = chain(ks, 180.0, sx, sy, fall[0], fall[1])
    x, y = x + 20 * w[0], y + 20 * w[1]
    ks.append((ws + 20.0, x, y))
    spring = plan_leg(geo, zp, vis, x, y, ws + 20, ax, ay, 450, True)
    if spring is None:
        return None
    _, x, y = chain(ks, ws + 20.0, x, y, spring[0], spring[1])
    ks.pop()  # arrival = next year's summer start
    return ks, round((x - ax) / SIZE) * SIZE, round((y - ay) / SIZE) * SIZE


def evaluate(cyc, zf, zb, zp, vis):
    """Score a loop: feeding days + breeding days - danger."""
    feed = breed = 0
    risk = 0.0
    for day in range(0, YEAR, 2):
        x, y = cycle_ref(cyc, day)
        pf = pred_frac(zp, x, y, PRED_KM)
        risk += 2 * (pf + (0.0 if known(vis, x, y) else UNKNOWN))
        if pf == 0:
            if 90 <= day < 180 and sure_margin(zf, x, y) >= IN_KM:
                feed += 2
            elif 270 <= day < 330 and sure_margin(zb, x, y) >= IN_KM:
                breed += 2
    return feed + 3 * min(breed, 12) - 100 * risk


def pred_days(cyc, zp):
    return sum(
        2 * pred_frac(zp, *cycle_ref(cyc, d), PRED_KM) for d in range(0, YEAR, 2)
    )


def design(geo, zf, zb, zp, vis):
    """Best yearly loop we can find, as (loop, score), or None."""
    tries = []
    if geo.hover:
        # spot pairs that are deep inside and quick to travel between
        pairs = []
        for ma, fx, fy in anchors(zf, zp, 8):
            for mb, bx, by in anchors(zb, zp, 8):
                t1 = fits(geo, fx, fy, bx, by, 0, False)
                t2 = fits(geo, bx, by, fx, fy, 0, False)
                late = max(0.0, t1 - 90) + max(0.0, t2 - 160)
                pairs.append((ma + mb - 2 * late, (fx, fy), (bx, by)))
        pairs.sort(key=lambda p: -p[0])
        for _, af, ab in pairs[:4]:
            tries.append(loop_hover(geo, zp, vis, af, ab))
    else:
        w = geo.w
        la, lb = lines(zf, zp, w, 90, 10), lines(zb, zp, w, 20, 10)
        pairs = []
        for sa, ax, ay in la:
            for sb, bx, by in lb:
                for ws in (270, 290, 310, 330):
                    sx, sy = ax + 90 * w[0], ay + 90 * w[1]
                    if fits(geo, sx, sy, bx, by, ws - 180, True) <= ws - 180:
                        ex, ey = bx + 20 * w[0], by + 20 * w[1]
                        if fits(geo, ex, ey, ax, ay, 430 - ws, True) <= 430 - ws:
                            pairs.append((sa + sb, (ax, ay), (bx, by), ws))
        pairs.sort(key=lambda p: -p[0])
        for _, a, b, ws in pairs[:8]:
            tries.append(loop_drift(geo, zp, vis, a, b, ws))
        if not any(tries):  # nothing lines up directly: allow detours
            for _, ax, ay in la[:3]:
                for _, bx, by in lb[:3]:
                    for ws in (270, 290, 310, 330):
                        tries.append(loop_drift(geo, zp, vis, (ax, ay), (bx, by), ws))
    best = None
    for cyc in tries:
        if cyc is not None:
            sc = evaluate(cyc, zf, zb, zp, vis)
            if best is None or sc > best[1]:
                best = (cyc, sc)
    return best


def plan_join(geo, cyc, zp, vis, x, y, t):
    """Keyframes taking us from here onto the loop, or None."""
    for k in range(1, 91):
        tau = t + 4 * k
        rx, ry = cycle_ref(cyc, tau)
        span = tau - t
        dx0, dy0 = td(x, rx), td(y, ry)
        ok = False
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                iv = geo.interval(dx0 + SIZE * i, dy0 + SIZE * j)
                if iv and iv[0] * HEAD <= span and (geo.hover or span <= iv[1]):
                    ok = True
        if not ok:
            continue
        leg = plan_leg(geo, zp, vis, x, y, t, rx, ry, tau, not geo.hover)
        if leg is None or sum(leg[1]) > span + 1e-6:
            continue
        ks = [(float(t), x, y)]
        tt, px, py = chain(ks, t, x, y, leg[0], leg[1])
        if tt < tau:
            ks.append((float(tau), px, py))
        return ks
    return None


def track(c, x, y, tgt, zp):
    """Ride the current that ends the day closest to tgt, avoiding predators."""
    tx, ty = tgt
    best, bc = 0, inf
    for d in range(4):
        nx, ny = x + c[VEL + 2 * d], y + c[VEL + 2 * d + 1]
        cost = tdist(nx, ny, tx, ty)
        if zp is not None and zp[3] < 80:
            cost += 600 * pred_frac(zp, nx, ny, 10)
        if cost < bc:
            best, bc = d, cost
    return best


# ---- the player -----------------------------------------------------------
class Player7(Player):
    def act(self, snapshot: JellyfishSnapshot) -> Action:
        s = snapshot
        if self.memory_size < NEED:
            return self._simple(s)
        mem = s.memory
        c = list(CORE.unpack_from(mem, 0))
        st = list(STATE.unpack_from(mem, O_STATE))
        if c[0] != 1:  # founder: nothing known yet
            c[0], st[NODE], st[LAST] = 1, 255, -(10**6)

        if (c[1], c[2]) != (s.birth_year, s.birth_day_of_year):
            # new life: we haven't moved yet; keep the inherited knowledge
            c[1], c[2] = s.birth_year, s.birth_day_of_year
            st[PKIND], st[NODE] = 0, 255
        else:  # we drifted yesterday with the current we feel now
            c[X] = (c[X] + s.velocity[0]) % SIZE
            c[Y] = (c[Y] + s.velocity[1]) % SIZE
        x, y = c[X], c[Y]

        d = int(s.depth)
        if not c[KNOWN] >> d & 1:  # learn this current
            c[VEL + 2 * d], c[VEL + 2 * d + 1] = s.velocity
            c[KNOWN] |= 1 << d
            if c[KNOWN] == 15:
                g = Geo(c)
                c[HOVER], (c[WX], c[WY]) = int(g.hover), g.w

        # update what we know about the zones
        b = vis_bit(x, y)
        seen = mem[O_VIS + (b >> 3)] >> (b & 7) & 1
        ch = zone_observe(mem, FEED_Z, s.in_feeding_zone, x, y, seen)
        ch |= zone_observe(mem, BREED_Z, s.in_breeding_zone, x, y, seen)
        if s.in_predator_zone and not mem[O_ZONE + PRED_Z * ZSIZE]:
            zone_observe(mem, PRED_Z, True, x, y, seen)
            pred_replay(mem)
            ch = True
        else:
            ch |= zone_observe(mem, PRED_Z, s.in_predator_zone, x, y, seen)
        if ch:
            c[FLAGS] |= 1
        if not s.in_predator_zone:
            mem[O_VIS + (b >> 3)] |= 1 << (b & 7)

        depth = self._decide(s, c, st, mem, x, y)
        CORE.pack_into(mem, 0, *c)
        STATE.pack_into(mem, O_STATE, *st)
        return Action(Depth(depth))

    def _decide(self, s, c, st, mem, x, y):
        for d in range(4):  # first days: try each current once
            if not c[KNOWN] >> d & 1:
                return d

        t = (s.year - 1) * YEAR + s.day_of_year - 1
        zp = zone_read(mem, PRED_Z)
        vague = zp is not None and zp[3] > 60 and t - st[LAST] >= 3
        if vague and (c[FLAGS] & 1 or not st[CYC_OK]) and pred_replay(mem):
            zp = zone_read(mem, PRED_Z)
        cyc = cycle_read(mem) if st[CYC_OK] else None
        if cyc is not None and not cyc[0]:  # empty loop: treat as none
            cyc, st[CYC_OK] = None, 0

        # new information: is the loop still good? could it be better?
        if c[FLAGS] & 1:
            c[FLAGS] &= ~1
            if cyc is not None:
                zf, zb = zone_read(mem, FEED_Z), zone_read(mem, BREED_Z)
                if zf is None or zb is None:
                    cyc, st[CYC_OK] = None, 0
                else:
                    vis = bytes(mem[O_VIS:NEED])
                    sc = evaluate(cyc, zf, zb, zp, vis)
                    drop = sc < st[SCORE] - max(15.0, 0.2 * abs(st[SCORE]))
                    wait = 10 if drop and pred_days(cyc, zp) >= 5 else 60
                    retry = (drop or st[SCORE] < 110 and self._shrunk(mem)) and (
                        st[PKIND] != JOIN and t - st[LAST] >= wait
                    )
                    if retry:
                        st[LAST] = t
                        res = design(Geo(c), zf, zb, zp, vis)
                        if res and res[1] > sc + 5:
                            cyc = self._adopt(mem, st, res)
                        else:
                            self._mark(mem)
                            st[SCORE] = sc
                    elif drop:
                        st[SCORE] = sc

        if cyc is None and t - st[LAST] >= 3:
            zf, zb = zone_read(mem, FEED_Z), zone_read(mem, BREED_Z)
            if zf is not None and zb is not None:
                st[LAST] = t
                res = design(Geo(c), zf, zb, zp, bytes(mem[O_VIS:NEED]))
                if res is not None:
                    cyc = self._adopt(mem, st, res)
                elif zf[4] < 60:  # zone pinned down, still no loop: retry less often
                    st[LAST] = t + 12

        if s.in_predator_zone and zp is not None:  # get out, fast
            st[PKIND] = 0
            cx, cy = zp[1], zp[2]
            if zp[3] > 150:  # just got in: head back where we came from
                bx, by = x - s.velocity[0], y - s.velocity[1]
                return track(c, x, y, (bx, by), None)
            return max(
                range(4),
                key=lambda d: tdist(x + c[VEL + 2 * d], y + c[VEL + 2 * d + 1], cx, cy),
            )

        if cyc is not None:
            return self._follow(c, st, mem, cyc, zp, x, y, t)
        return self._search(s, c, st, mem, zp, x, y, t)

    def _adopt(self, mem, st, res):
        cyc, sc = res
        cycle_write(mem, cyc)
        st[SCORE], st[CYC_OK], st[PKIND] = sc, 1, 0
        self._mark(mem)
        return cyc

    def _mark(self, mem):
        for k in range(3):  # remember how much we knew at this design
            off = O_ZONE + k * ZSIZE
            h = list(ZHEAD.unpack_from(mem, off))
            h[8] = h[3]
            ZHEAD.pack_into(mem, off, *h)

    def _shrunk(self, mem):
        for k in range(3):
            z = zone_read(mem, k)
            if z is not None and z[5] > 12 and z[4] < 0.6 * z[5]:
                return True
        return False

    def _follow(self, c, st, mem, cyc, zp, x, y, t):
        """Stay on the loop (or on a plan that leads back to it)."""
        if st[PKIND] in (JOIN, CHASE):
            ks = plan_read(mem)
            if t + 1 <= ks[-1][0]:
                if st[PKIND] == JOIN:
                    return track(c, x, y, plan_ref(ks, t + 1), zp)
                return track(c, x, y, cycle_ref(cyc, t + 1), zp)
            st[PKIND] = 0
        rx, ry = cycle_ref(cyc, t)
        if tdist(x, y, rx, ry) > JOIN_KM:
            vis = bytes(mem[O_VIS:NEED])
            ks = plan_join(Geo(c), cyc, zp, vis, x, y, t)
            if ks is not None:
                plan_write(mem, ks)
                st[PKIND] = JOIN
                return track(c, x, y, plan_ref(ks, t + 1), zp)
            plan_write(mem, [(t + 10.0, 0.0, 0.0)])  # just chase for a while
            st[PKIND] = CHASE
        return track(c, x, y, cycle_ref(cyc, t + 1), zp)

    def _search(self, s, c, st, mem, zp, x, y, t):
        """No loop yet: find the feeding zone, then pin it down."""
        if st[PKIND] in (EXPLORE, PROBE):
            ks = plan_read(mem)
            if t + 1 <= ks[-1][0]:
                return track(c, x, y, plan_ref(ks, t + 1), zp)
            if st[PKIND] == EXPLORE and st[NODE] < 16:
                st[DONE] |= 1 << st[NODE]
            st[PKIND] = 0
        geo = Geo(c)
        zf = zone_read(mem, FEED_Z)
        if zf is None:  # head for the next unvisited grid point

            def risky(k):  # grid point probably inside the predator zone
                nx, ny = (k % 4 + 0.5) * 250, (k // 4 + 0.5) * 250
                return pred_frac(zp, nx, ny, 30) > 0.3

            todo = [k for k in range(16) if not st[DONE] >> k & 1 and not risky(k)]
            if not todo:
                st[DONE] = 0
                todo = [k for k in range(16) if not risky(k)] or list(range(16))

            def eta(k):
                nx, ny = (k % 4 + 0.5) * 250, (k // 4 + 0.5) * 250
                dx, dy = td(x, nx), td(y, ny)
                ivs = [
                    geo.interval(dx + SIZE * i, dy + SIZE * j)
                    for i in (-1, 0, 1)
                    for j in (-1, 0, 1)
                ]
                return min((iv[0] for iv in ivs if iv), default=inf)  # fmt: skip

            todo.sort(key=eta)
            st[NODE] = self.rng.choice(todo[:3])
            qx, qy = (st[NODE] % 4 + 0.5) * 250, (st[NODE] // 4 + 0.5) * 250
            kind = EXPLORE
        elif zf[3] < 60:  # zone known but no loop fits: seasonal fallback
            zb = zone_read(mem, BREED_Z)
            breed = s.season in (Season.FALL, Season.WINTER) and s.reproduction_capacity
            z = zb if (breed and zb is not None) else zf
            return track(c, x, y, (z[1], z[2]), zp)
        else:  # cross the zone where its centre is least certain
            far = max(zf[0], key=lambda r: tdist(zf[1], zf[2], *r))
            ux, uy = td(zf[1], far[0]), td(zf[2], far[1])
            n = hypot(ux, uy) or 1.0
            sgn = 1 if st[FLIP] else -1
            st[FLIP] ^= 1
            qx, qy = zf[1] + sgn * 240 * ux / n, zf[2] + sgn * 240 * uy / n
            kind = PROBE
        leg = plan_leg(geo, zp, bytes(mem[O_VIS:NEED]), x, y, t, qx, qy, t + 400, False)
        if leg is None:
            return track(c, x, y, (qx, qy), zp)
        ks = [(float(t), x, y)]
        chain(ks, t, x, y, leg[0], leg[1])
        plan_write(mem, ks)
        st[PKIND] = kind
        return track(c, x, y, plan_ref(ks, t + 1), zp)

    # ---- small-memory version (under NEED bytes, needs 50) -----------------
    # magic, birth year/day, x, y, 4 headings, known mask,
    # feeding / breeding / predator spot (x, y, count), search point,
    # points done, route on, route currents, route mix, route left (dx, dy),
    # route target, day the target was chosen
    SMALL = struct.Struct("<BHHff4HBHHBHHBHHBBHBBBhhBH")

    def _simple(self, s):
        """Remember a feeding, breeding and predator spot; plan real routes."""
        breed = s.season in (Season.FALL, Season.WINTER) and s.reproduction_capacity > 0
        good = s.in_breeding_zone if breed else s.in_feeding_zone
        if self.memory_size < self.SMALL.size:  # too tiny to remember anything
            return Action(Depth.DEEP if good else Depth.SURFACE)
        m = list(self.SMALL.unpack_from(s.memory))
        new_life = (m[1], m[2]) != (s.birth_year, s.birth_day_of_year)
        if new_life:
            m[0], m[1], m[2] = 1, s.birth_year, s.birth_day_of_year
            m[S_NODE], m[S_ON] = 255, 0  # drop the parent's search point and route
        else:  # yesterday's drift: update position and the distance still to go
            m[3] = (m[3] + s.velocity[0]) % SIZE
            m[4] = (m[4] + s.velocity[1]) % SIZE
            m[S_DX] = max(-32767, min(32767, m[S_DX] - round(s.velocity[0] * 10)))
            m[S_DY] = max(-32767, min(32767, m[S_DY] - round(s.velocity[1] * 10)))
        x, y = m[3], m[4]
        d = int(s.depth)
        m[5 + d] = round(s.heading % 360 / 360 * 65535)  # learn this current
        m[9] |= 1 << d
        if s.in_predator_zone:
            spot_update(m, S_PRED, x, y)
        else:
            if s.in_feeding_zone:
                spot_update(m, S_FEED, x, y)
            if s.in_breeding_zone:
                spot_update(m, S_BREED, x, y)
        depth = next((k for k in range(4) if not m[9] >> k & 1), None)
        if depth is None:
            t = (s.year - 1) * YEAR + s.day_of_year - 1
            depth = self._small_move(s, m, x, y, t, breed, good, new_life)
        self.SMALL.pack_into(s.memory, 0, *m)
        return Action(Depth(depth))

    def _small_move(self, s, m, x, y, t, breed, good, new_life):
        v = [
            (SPEEDS[k] * sin(m[5 + k] / 65535 * 2 * pi), -SPEEDS[k] * cos(m[5 + k] / 65535 * 2 * pi))
            for k in range(4)
        ]  # fmt: skip
        pred = spot(m, S_PRED)

        def danger(px, py, r):
            return pred is not None and tdist(px, py, *pred) < r

        def greedy(tx, ty, slow):
            """Current ending closest to (tx, ty), avoiding the predator spot."""

            def cost(k):
                nx, ny = x + v[k][0], y + v[k][1]
                c = tdist(nx, ny, tx, ty) + (2 * SPEEDS[k] if slow else 0)
                return c + (1000 if danger(nx, ny, 150) else 0)

            return min(range(4), key=cost)

        if s.in_predator_zone:  # get out: back the way we came, then away
            m[S_ON] = 0
            if m[S_PRED + 2] <= 3 and not new_life:
                return greedy(x - s.velocity[0], y - s.velocity[1], False)
            px, py = pred if pred is not None else (x, y)
            return max(range(4), key=lambda k: tdist(x + v[k][0], y + v[k][1], px, py))

        home = spot(m, S_BREED if breed else S_FEED)
        if home is not None:  # we know where this zone is
            target, (tx, ty) = (1 if breed else 0), home
            if good or tdist(x, y, tx, ty) < 50:  # there: stay put
                m[S_ON] = 0
                return greedy(tx, ty, good)
        else:  # search: next grid point, random among the 3 nearest
            if m[S_NODE] >= 16:
                todo = [
                    k for k in range(16)
                    if not m[S_DONE] >> k & 1 and not danger(*node_xy(k), 230)
                ]  # fmt: skip
                if not todo:
                    m[S_DONE] = 0
                    todo = [k for k in range(16) if not danger(*node_xy(k), 230)] or [0]
                todo.sort(key=lambda k: tdist(x, y, *node_xy(k)))
                m[S_NODE] = self.rng.choice(todo[:3])
            target = m[S_NODE] + 2
            tx, ty = node_xy(m[S_NODE])

        # give up on a search point after 120 days; refresh old routes
        if m[S_TGT] != target:
            m[S_TGT], m[S_DAY], m[S_ON] = target, t % 65536, 0
        elif (t - m[S_DAY]) % 65536 > 120:
            m[S_DAY], m[S_ON] = t % 65536, 0
            if target >= 2:
                m[S_DONE] |= 1 << (target - 2)
                m[S_NODE] = 255
                return greedy(tx, ty, False)
        if m[S_ON]:
            a, b = m[S_AB] & 3, m[S_AB] >> 2
            na, nb = solve2(v[a], v[b], m[S_DX] / 10, m[S_DY] / 10)
            if na > -0.5 and nb > -0.5 and na + nb >= 0.5:
                return a if na / (na + nb) >= m[S_MIX] / 255 else b
            m[S_ON] = 0  # arrived (or knocked off course)
            if target >= 2 and na + nb < 0.5:
                m[S_DONE] |= 1 << (target - 2)
                m[S_NODE] = 255
                return greedy(tx, ty, False)
        route = small_route(v, x, y, tx, ty, danger)
        if route is None:
            return greedy(tx, ty, False)
        a, b, na, nb, dx, dy = route
        m[S_ON], m[S_AB] = 1, a | b << 2
        m[S_MIX] = round(255 * na / (na + nb))
        m[S_DX], m[S_DY] = round(dx * 10), round(dy * 10)
        return a


# small-memory field indices
S_FEED, S_BREED, S_PRED = 10, 13, 16
S_NODE, S_DONE, S_ON, S_AB, S_MIX, S_DX, S_DY, S_TGT, S_DAY = range(19, 28)
SPEEDS = (40.0, 20.0, 10.0, 5.0)


def node_xy(k):
    return (k % 4 + 0.5) * 250, (k // 4 + 0.5) * 250


def spot(m, i):
    return (m[i] / 65.535, m[i + 1] / 65.535) if m[i + 2] else None


def spot_update(m, i, x, y):
    """Nudge a remembered spot (stored as 0..65535) toward (x, y)."""
    n = min(m[i + 2] + 1, 50)
    sx, sy = m[i] / 65.535, m[i + 1] / 65.535
    sx = (sx + td(sx, x) / n) % SIZE
    sy = (sy + td(sy, y) / n) % SIZE
    m[i], m[i + 1], m[i + 2] = round(sx * 65.535) % 65536, round(sy * 65.535) % 65536, n


def solve2(va, vb, dx, dy):
    """Days na, nb on currents a, b so that na*va + nb*vb = (dx, dy)."""
    det = va[0] * vb[1] - va[1] * vb[0]
    if abs(det) < 1e-9:
        return -1.0, -1.0
    return (dx * vb[1] - dy * vb[0]) / det, (va[0] * dy - va[1] * dx) / det


def small_route(v, x, y, tx, ty, danger):
    """Fastest mix of two currents to the target (or a wrapped copy of it),
    avoiding the predator spot if possible. (a, b, na, nb, dx, dy) or None."""
    dx0, dy0 = td(x, tx), td(y, ty)
    cands = []
    for i in range(-3, 4):
        for j in range(-3, 4):
            dx, dy = dx0 + SIZE * i, dy0 + SIZE * j
            if abs(dx) > 3200 or abs(dy) > 3200:  # must fit in memory
                continue
            for a in range(4):
                for b in range(a + 1, 4):
                    na, nb = solve2(v[a], v[b], dx, dy)
                    if na >= 0 and nb >= 0:
                        cands.append((na + nb, a, b, na, nb, dx, dy))
    if not cands:
        return None
    cands.sort()
    best, bcost = None, inf
    for c in cands[:30]:
        if c[0] >= bcost:
            break
        hits = sum(
            1 for k in range(1, 9) if danger(x + c[5] * k / 8, y + c[6] * k / 8, 220)
        )
        if c[0] + 30 * hits < bcost:
            best, bcost = c, c[0] + 30 * hits
    return best[1:] if best is not None else None
