"""Adaptive resolution: put the control points where the curve needs them.

PURE PYTHON, no bpy.

--------------------------------------------------------------------------
The problem this solves
--------------------------------------------------------------------------
Blender's tessellation density, `resolution_u`, is a property of the SPLINE,
not of each segment. So the addon computes what every segment needs and has to
hand the whole spline the largest of those (see geometry.spline_resolution).

On an outline that mixes straight runs with one tight curve, that is ruinous.
An example L shape: 7 bezier segments, of which the concave fillet asks for
49 points and the six straight sides ask for 1. All seven get 49, so the shape
arrives with 343 points where 55 would do, and the 288 extra ones sit ON THE
STRAIGHT SIDES, spaced 1.6 mm apart.

That is not just waste. The Mesh Bevel node in 5.2 has no clamp overlap, so
when the bevel is wider than the spacing between rim points the roundings of
neighbouring edges run into each other. Measured on that L: clean at
resolution 6, 184 folded edges at 12, 366 at the 49 it actually got. The
shape was unusable with any bevel at all.

--------------------------------------------------------------------------
What this does instead
--------------------------------------------------------------------------
Subdivides the bezier itself, per segment, and lets `resolution_u` drop to a
low constant. A curved segment split into 8 pieces at resolution 2 gets its 16
points; the straight sides next to it stay one segment each and get 2.

The reason this is not a compromise: **subdividing a bezier is exact**. De
Casteljau splits a cubic into two cubics that together are the same curve, to
the last bit. The new anchors land on the curve and their handles come out
computed, so the shape does not move at all — only its parametrisation. That
is what separates it from simply lowering the resolution, which does change
the shape.

What it costs is ANCHORS: the L above goes from 7 to 14. That is the whole reason
the "Adaptive resolution" toggle exists — turned off, the control points
arrive exactly as Figma drew them, and so do the folds.

Text is deliberately out of this. A glyph is curved almost everywhere, so
there is no imbalance to fix and subdividing would multiply its anchors for
nothing; it keeps the per-spline adaptive resolution in geometry.py.
"""

from __future__ import annotations

import math
from typing import List, Sequence, Tuple

from ..svg_parser import Anchor, SubPath

Vec = Tuple[float, float]

# How far the polyline may stray from the true curve, in MILLIMETRES OF
# DESIGN, for SHAPES.
#
# Ten times looser than the 0.002 that text uses, calibrated by eye. On a
# 16 mm quarter-arc: 8 points leave a 0.077 mm sag and the faceting is
# visible; 16 points leave 0.019 mm and it is not. The tighter 0.002
# tolerance asks for 49 points on that same arc, and it was calibrated
# looking at TEXT in a close-up, which is a different job.
#
# It is a sag, so it behaves across scales without any help: the same 0.02
# gives 6 points to a 2 mm radius arc and 55 to a 200 mm one, and the sag
# comes out 0.017 and 0.020 respectively. Doubling the arc's ANGLE doubles the
# points and leaves the sag alone, which is the invariant we want.
_SHAPE_TOL_DESIGN_MM = 0.02

# What the spline's own resolution drops to once the segments carry the
# density themselves. It trades anchors against points, and both matter: a
# lower base needs more splits to reach the same smoothness (more anchors to
# edit) while a higher one puts more points on every straight run (which is
# what the bevel folds). Measured over tests/formas:
#
#   base   circle        the L
#     2    64 anchors    14 anchors,  28 points
#     4    32 anchors    10 anchors,  40 points
#     8    16 anchors     8 anchors,  64 points
#
# 4 sits where both stay small. The ceiling on points comes from the folds: the
# same L is clean at 28 and 40 points and folds at 56.
BASE_RESOLUTION = 4

# Runaway guard on the splits per segment: 2^6 = 64 pieces. Nothing in the
# fixtures reaches it — the worst is a 200 mm radius quarter arc at 5.
_MAX_SPLITS = 6


def _split_cubic(p0: Vec, p1: Vec, p2: Vec, p3: Vec):
    """De Casteljau at t = 0.5. Two cubics that ARE the original curve."""
    def mid(a, b):
        return ((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5)
    a = mid(p0, p1)
    b = mid(p1, p2)
    c = mid(p2, p3)
    d = mid(a, b)
    e = mid(b, c)
    f = mid(d, e)
    return (p0, a, d, f), (f, e, c, p3)


def _chord_deviation(p0: Vec, p1: Vec, p2: Vec, p3: Vec) -> float:
    """How far the handles sit off the line between the anchors. Straight in,
    zero out — which is what leaves straight runs alone with no special case."""
    vx, vy = p3[0] - p0[0], p3[1] - p0[1]
    length = math.hypot(vx, vy)
    if length < 1e-12:
        return max(math.hypot(p1[0] - p0[0], p1[1] - p0[1]),
                   math.hypot(p2[0] - p0[0], p2[1] - p0[1]))
    worst = 0.0
    for h in (p1, p2):
        worst = max(worst, abs((h[0] - p0[0]) * vy - (h[1] - p0[1]) * vx) / length)
    return worst


def splits_for(seg, tol: float, base: int = 0) -> int:
    """How many times to halve this segment so `base` points per piece land
    within `tol` of the true curve.

    A cubic cut into n even parts strays at most 3d/(4n^2) from the real thing,
    with d the chord deviation, so it wants n = sqrt(3d/4tol) points. Splitting
    k times gives 2^k pieces of `base` points each, hence the log.
    """
    base = base or BASE_RESOLUTION
    d = _chord_deviation(*seg)
    if d <= 0.0 or tol <= 0.0:
        return 0                      # straight: one piece, whatever its length
    want = math.sqrt((3.0 * d) / (4.0 * tol))
    if want <= base:
        return 0
    return min(_MAX_SPLITS, int(math.ceil(math.log2(want / base))))


def _segments(anchors: Sequence[Anchor], closed: bool):
    """(P0, P1, P2, P3) per bezier segment, closing the loop when closed."""
    n = len(anchors)
    if n < 2:
        return []
    last = n if closed else n - 1
    out = []
    for i in range(last):
        a, b = anchors[i], anchors[(i + 1) % n]
        out.append((tuple(a.co), tuple(a.handle_r),
                    tuple(b.handle_l), tuple(b.co)))
    return out


def subdivide_subpath(subpath: SubPath, tol: float,
                      base: int = 0) -> SubPath:
    """The same curve with its control points where the shape needs them.

    Exact: every anchor added lands on the original curve and carries the
    handles that reproduce it. A subpath with nothing to gain comes back
    unchanged, so the common case costs one pass over the segments.
    """
    segs = _segments(subpath.anchors, subpath.closed)
    if not segs:
        return subpath
    pieces: List[Tuple[Vec, Vec, Vec, Vec]] = []
    changed = False
    for seg in segs:
        k = splits_for(seg, tol, base)
        if k <= 0:
            pieces.append(seg)
            continue
        changed = True
        level = [seg]
        for _ in range(k):
            nxt = []
            for s in level:
                left, right = _split_cubic(*s)
                nxt.append(left)
                nxt.append(right)
            level = nxt
        pieces.extend(level)
    if not changed:
        return subpath

    # Rebuild the anchors: each one owns the outgoing handle of its piece and
    # the incoming handle of the piece before it.
    anchors: List[Anchor] = []
    for i, (p0, p1, _p2, _p3) in enumerate(pieces):
        prev = pieces[i - 1] if (i > 0 or subpath.closed) else None
        handle_l = prev[2] if prev is not None else p0
        anchors.append(Anchor(co=p0, handle_l=handle_l, handle_r=p1))
    if not subpath.closed:
        # An open path ends on the last piece's end point, which no piece owns.
        last = pieces[-1]
        anchors.append(Anchor(co=last[3], handle_l=last[2], handle_r=last[3]))
    return SubPath(anchors, subpath.closed)


def subdivide(subpaths: Sequence[SubPath]) -> List[SubPath]:
    """`subdivide_subpath` over a whole shape, at the shape tolerance.

    No scale conversion here: this runs on the PARSED subpaths, which are in
    document units, and the tolerance is written in the same units (a document
    unit is a design millimetre at the panel's default scale). The port scale
    only enters later, when build writes the points into Blender.
    """
    return [subdivide_subpath(sp, _SHAPE_TOL_DESIGN_MM) for sp in subpaths]
