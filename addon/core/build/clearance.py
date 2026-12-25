"""How much bevel an outline can actually absorb.

PURE PYTHON, no bpy: the caller hands over plain anchor tuples, so the whole
thing is testable offline against the SVG fixtures. That is not an accident of
style — every previous attempt at this problem measured the FILLED MESH and
failed (four of them, all written up in exploracion-bevel.md), and the reason
they failed is that by the time the shape is filled the outline is drowned in
the interior triangulation. The limit lives on the contour, before the fill.

--------------------------------------------------------------------------
What this replaces, and why
--------------------------------------------------------------------------
Until 0.61.0 the bevel was capped by three PROPORTIONS of the object: 5% of the
bbox's smaller side, 2% of the em for text, and 0.5 x area/perimeter as a stand
in for wall thickness. Being proportions, every object got a different bevel:
ask for 2 mm on a real screen and the frame took 2, a button 1.15, a chip 0.5,
a 1 px divider 0.05. Five bevels where one was asked for.

And the bbox does not measure what breaks. Measured on role-templates.svg: a
solid 19.2 x 19.2 square holds 2 mm without a scratch and was given 0.95, while
a 3.1-wide icon passed the same cap at 0.16 when its real limit is 1.55.

What breaks a bevel is the narrowest PASSAGE of the outline, so that is what
gets measured here. The panel's number becomes a ceiling: a shape gets exactly
what was asked for unless its own outline cannot hold it.

Mode-agnostic on purpose. The native curve bevel grows OUTWARD and closes empty
channels; the GN Mesh Bevel cuts INWARD and eats solid walls. Taking the
nearest approach on either side is safe for both with one measurement. Telling
the two apart would be more generous (measured: it lifts the median for text by
about half) but it needs to know which side of the contour is ink, and that is
NOT reliably readable from an outlined-text SVG — the winding is inconsistent
and a point-in-polygon test disagreed with it on 45% of pairs. See
bevel-holgura.md; being conservative costs generosity, never correctness.
"""

from __future__ import annotations

import bisect
import math
from typing import Dict, List, Optional, Sequence, Tuple

Vec = Tuple[float, float]
# One anchor as the caller hands it over: (point, left handle, right handle).
Anchor3 = Tuple[Sequence[float], Sequence[float], Sequence[float]]

# Two pieces of outline count as facing each other, rather than being the same
# piece of wall seen twice, when they run roughly PARALLEL: the cosine between
# their directions, unsigned, has to be at least this.
#
# This is what tells a channel from a corner, and it replaced an arc-length
# ratio that could not. Across a corner
# the two edges point in different directions by definition — 0 for a square
# corner — while the two walls of a channel run parallel or antiparallel: a
# stem, a divider, the two sides of a ring, and the two ends of a DIAMETER.
#
# The diameter is the case that broke the old rule. On a circle the contour
# travels pi*r between opposite points while the straight line is 2r, so the
# arc ratio is exactly pi/2 = 1.571 — and the threshold that kept square
# corners out had to sit at 2. A circle therefore never found its own width and
# kept the whole bevel: a 6.67 mm circle came out with a 20 mm bevel.
#
# Unsigned on purpose. Whether two facing walls run with or against each other
# depends on the winding, and Figma's outlined text does not respect it (66 of
# 234 counters turn the same way as their outer contour).
#
# 0.95 rather than something looser because of how a CURVE reads: at 0.7 the
# test accepts pairs up to 135 degrees apart, and on a circle the chord there
# is 1.85r instead of the 2r of the true diameter, so the width came out 17%
# short. Swept over the fixtures: a circle of r 3.333 goes from 2.21 to 2.61
# against a true limit of 2.67, the button, the divider, the ring and the
# square do not move at all, and the corpus median rises 18%.
_FACING_MIN_COS = 0.95

# ...and they must be at least this much further apart along the CONTOUR than
# in a straight line, which is all that is left for the arc test to do: stop a
# segment from matching the one next to it on the same straight run, where the
# two distances are equal by construction. Everything else is the facing test.
_NECK_ARC_RATIO = 1.05

# Fraction of the geometric limit that actually gets applied. Round and straight
# outlines turned out to be the same regime, so this covers the neck and the
# wedge; the curvature term has its own (_CURVE_SAFETY, right below) because it
# measures a radius collapsing rather than two walls meeting.
#
# Half the narrowest passage is where the two walls exactly touch, and a convex
# arc collapses when the bevel reaches its radius. Both are knife edges rather
# than crashes, so the applied value sits a step below. Measured against real
# self-intersection (BVH face pairs) with the straight runs no longer carrying
# redundant points, which is what made this uniform:
#
#   bar 12 / 20 / 36 / 50 wide   folds at 0.83 / 0.90 / 0.89 / 0.88 of half-width
#   rect rx=8                    folds at 0.875 of its corner radius
#   rect rx=28                   0.929
#   pill rx=40                   0.95
#   circle r=40                  0.95
#
# Until 0.66.0 this file carried a second margin and a separate
# _STRAIGHT_NECK_FRACTION of 0.28, because a straight wall appeared to hold a
# third of what a curve holds. It did not: those bars were measured while every
# straight run carried three redundant collinear points from our own handle
# types, and the bevel was running into those instead of into the shape. With
# the handles fixed the same bars hold 0.88 and the whole round-vs-straight
# distinction disappears, along with the constant that had no explanation.
# The node group measures the same limit live, with these same margins written
# again in tools/build_clean_outline.py: change one here and change it there.
_SAFETY = 0.8
SAFETY = _SAFETY   # callers cap by other things too (the extrude, in geometry.py)

# The CURVATURE term carries a margin of its own, and it is the only one that
# does.
#
# This is not the "straight versus round" distinction 0.67.0 threw out, which was
# false and came from measuring against our own redundant points. It is that this
# term measures a different thing: a convex arc collapses when the bevel reaches
# its radius, and the fold starts closer to that radius than two facing walls
# tolerate. The measurements already in this file say so: rounded rects fold at
# 0.875, 0.929 and 0.95 of their radius, while bars fold at 0.83 to 0.90 of their
# half-width.
#
# Calibrated as well against three rounded badges, round shapes end to end:
# 0.925, 0.955 and 0.889 of the radius (the last one limited to 11 mm by its
# height rather than the bevel). With the general 0.8 all three got 13% less
# than the calibrated value.
#
# 0.85 and no more: the rx=8 rect starts folding at 0.875 and that measurement
# still stands. If this has to come down, this is the place and the step is 0.8.
_CURVE_SAFETY = 0.85



# What a sharp CONCAVE corner does, and why there is no term for it.
#
# It leaves a bounded local defect in the miter and nothing else. Measured on
# an 8-point star (valley 70.5 degrees, 20 mm thick): the self-intersecting
# face pairs sit flat at about 55 from 2 mm of bevel all the way to 10, always
# the same eight places, one per valley, while the volume falls smoothly and
# the height never moves. The real cliff is at 11, which is its thickness limit.
# The 16-point one holds 6 and jumps at 7.
#
# An earlier version of this file clamped those shapes to zero, on a measurement
# that counted any face-pair overlap as failure. Looking at the actual mesh
# shows the faces are not folding: a star with a slightly ugly valley is not a
# broken star, and a flat star is worse than either.
#
# What would fix the miter itself is the classic Bevel modifier with
# MITER_ARC and clamp overlap, measured clean on that same star from 0.5 to
# 8 mm with the rim properly rounded. That lives outside the node group, so it
# is a pipeline decision rather than a number. See BACKLOG.md.

# --------------------------------------------------------------------------
# MITER mode
# --------------------------------------------------------------------------
# The node group exposes `Miter` on the Mesh Bevel (Socket_62, default off). On,
# the valley comes out genuinely CLEAN, zero crossings where there used to be a
# permanent local defect. In exchange the ceiling drops a good deal, so it has to
# be decided per object and the cap computed FOR THE MODE ABOUT TO BE WRITTEN.
#
# When to turn it on: when the shape has sharp valleys AND is made of them.
# Turning it on for a shape that has none wrecks it (measured: a rounded badge of
# 32 lobes goes from holding 4 mm to bursting at 1).
_MITER_VALLEY_DEG = 73.0
_MITER_MIN_FRACTION = 0.35

# And how much a valley holds with the miter on. The law is `reach x
# tan(opening/2)`, that is, how much of the bevel is eaten ALONG the edge: a
# bevel of b runs b/tan(half the valley) in from the vertex, and the limit is
# what fraction of the edge it may eat before hitting the next corner.
#
# The previous version used `sin` with 0.28, calibrated against the CLIFF (the
# self-intersection jump, machine-measurable). And it fits it well: across the
# family of synthetic stars the sine coefficient stays between 0.332 and 0.358.
# The problem is that the cliff is not the specification. Visual calibration
# across six stars settles, for the sharp-tipped ones, between 63% and 74% of
# the cliff: 5.2 mm where the mesh does not self-intersect until 7.
#
# Against the calibrated values, the sine DRIFTS and the tangent does not,
# which is the test of whether the measured quantity is the right one (see
# bevel-holgura.md, "Metodologia"):
#
#   shape    valley  side    eye calib.  k with sine  k with tangent
#   Star 1   70.5    35.8    5.2         0.252        0.206
#   Star 4   36.1    34.0    2.2         0.209        0.199
#   Star 7   18.2    33.5    1.0         0.189        0.187
#
# 33% of drift against 10%, and the 10% fits inside the precision of eye
# calibration ("sketch mode"). 0.187 is the lowest of the three, so none of
# them gets more than the calibrated value and the one that gets least still
# lands at 91%.
#
# VALIDATED OUT OF SAMPLE, which is what makes this a law and not a fit: the
# three calibration shapes only vary the angle (all of them have the side at 34),
# so Star 9 (same valley as Star 1, 68 degrees, with the side at 9.5) tests the
# other factor on its own. Prediction before looking at it: 1.19 mm, against an
# eye-measured 1.2.
#
# Scales linearly with size, checked with the same star at 0.5x, 1x and 2x.
_MITER_VALLEY_FRACTION = 0.187

# A convex corner sharper than this is a WEDGE: a corner with nothing behind
# it. Above it, it is an ordinary corner and the neck and curvature terms
# already say what it holds.
#
# The facing test throws every corner out on purpose (see _FACING_MIN_COS), and
# for a button's corner that is right. For a star's point it is not: measured on
# several stars, a 40.6 degree point holds 17 mm, a 21.1 degree one 8 and a 13.3
# degree one 6, and nothing in this file was looking.
#
# The limit itself is the largest circle that fits inside the wedge along its
# own length: at distance d from the tip the wedge is d*sin(half-angle) wide,
# so the reach to the far end sets the radius. Against the nine stars measured
# it sits between 0.94 and 1.47 times the observed limit before _SAFETY, which
# is the right side to be on.
_WEDGE_MAX_INTERIOR_DEG = 90.0

# Wedges are read further up the distribution than necks, and for a mechanical
# reason rather than a matter of judgement: the neck test produces a value for
# EVERY segment, so its distribution spans the whole outline, while the wedge
# rows only cover the corners. Reading them at the same 2% lets a single needle
# decide, which is exactly the failure the percentile exists to avoid.
#
# Measured: `Shape 206` of role-templates has a 0.4 degree spike, 4.5% of its
# outline, that dragged the whole object from 0.153 mm to 0.004. At 10% that
# spike is skipped and nothing in either test screen moves, while a star, which
# is wedges end to end, still reads its own points.
_WEDGE_PERCENTILE = 0.10

# The answer is a low PERCENTILE of the per-segment clearance, not its minimum.
#
# The minimum cannot work, because a sharp tip has zero clearance by
# construction: the two sides of a wedge meet. Taking the minimum clamped
# anything with a sharp corner to nothing.
#
# Excluding tips by their shape cannot work either, which is the part that is
# not obvious. A tip and a thin bar are the SAME geometry locally: a wedge of
# half-angle a is a channel whose walls converge at 2*sin(a), and at 5 degrees
# it stays parallel for a long way. Every rule that let a cross keep its points
# also let the 1.3 x 9.3 sliver in role-templates claim it could hold 2 mm.
#
# What separates them is not the shape of the narrow place, it is HOW MUCH of
# the outline is narrow. A tip is a couple of segments out of hundreds; a bar is
# narrow along its whole length. So: sort the per-segment clearances, weight by
# length, and read the value this far up.
_CLEARANCE_PERCENTILE = 0.02

# ...except for the CURVATURE of a shape, which is read at its minimum: every
# convex arc counts, however little of the outline it is (20-12-2026).
#
# The percentile exists because a sharp tip has zero clearance by construction
# and must not decide the whole shape. That argument does not reach the
# curvature term: a sharp corner is not an arc and produces no row at all, so
# what this term sees are fillets, and a fillet tighter than the bevel folds no
# matter how small it is next to the rest of the outline.
#
# The case that found it: the rows of the OOMBRAL programme, about 360 x 40
# with a 6 px tab on one side whose corners are 1 to 2 px. Those four arcs are
# 1.2% of the outline, under the 2%, so the term never looked and the row got
# 2.67 mm: 36 folded faces per row and a visible streak across the top face
# (with Triangles fill the fold spreads along the long slivers of the CDT). The
# same corners on a short rectangle WERE counted, because there they are more
# than 2% of a smaller outline: the answer depended on how long the rest of the
# shape was, which is not a property of the corner.
#
# Synthetic row asked for 4 mm, corners r = 1 / 1.5 / 2: 2.53 / 2.68 / 2.88
# before, 0.86 / 1.27 / 1.69 now (the `_CURVE_SAFETY` of the radius). Over the
# corpus (487 non-text shapes) it moves 2 at 0.5 mm, 5 at 2 mm and 6 at 5 mm,
# none by more than 25%, and costs nothing. Text keeps its own percentile for
# everything, curvature included: a glyph is curves end to end and its own
# regime is calibrated by eye (`_CLEARANCE_PERCENTILE_TEXT`).
_CURVE_PERCENTILE = 0.0

# TEXT reads the same distribution much further up, and it is a different
# judgement rather than a different geometry. A glyph outline is tight almost
# everywhere by design — stems, joints, terminals, ink traps — so "the
# narrowest 2% of the outline" is a far harsher statistic on type than on a
# rectangle, where the narrow places are the ones that matter. And when it does
# go wrong on type it goes wrong cosmetically and in one corner, while on a
# button it goes wrong structurally.
#
# The number is calibrated against manual validation by hand on real text. At
# 2% the text came out at 0.056 mm, which was not visible. Raised by hand
# across three blocks, it settled at 0.224, 0.288 and 0.276, where "some very
# very small artefacts" appeared and were judged worth it.
#
# 15% used to be where the measurement landed on those same numbers, until a
# headline set in another typeface came in broken at 1.183 mm and was settled
# by hand at about half.
#
# What that file added is a shape the first corpus did not have. Read as a
# curve of "granted bevel against the percentile", that headline is FLAT — its
# narrowest passage is already 1.83 mm, so where the list is read hardly
# matters. The subtitle is a staircase: 6% of its outline sits at or below 0.47
# mm and then it jumps to 1.01. At 15% the measurement was past that whole
# population, promising a bevel that closes 6% of the layer's own contour. It is
# not about size: what the accepted headline got is 3.6% of its glyph height and
# what broke the subtitle is 3.75%. One typeface has tight places and the other
# does not, and the percentile is the only term that can tell them apart.
#
# 6% is the first value below the staircase of both of that file's paragraphs.
# What it costs where there are no tight places is nearly nothing (2.615 to
# 2.458 mm on one of the headlines), and on the interface corpus that calibrated
# the 15% the median goes from 0.361 to 0.218 mm, just under the 0.224, 0.288
# and 0.276 approved by eye. Lowering this can never break a shape: it
# only grants less where more would have fitted.
#
# The principled fix is still open and would let this go back down to the 2% of
# any other shape: much of what the percentile skips is the AIR between letters,
# and in GN mode Mesh Bevel cuts inward, so a gap between two letters cannot
# fail. Telling wall from gap is what nobody has managed —
# the two classifiers tried disagree on 45% of the pairs.
_CLEARANCE_PERCENTILE_TEXT = 0.06
PERCENTILE_TEXT = _CLEARANCE_PERCENTILE_TEXT   # geometry.py picks it per object

# Below this two pieces of outline are already the same edge, so the space
# between them is a CONTACT and not a channel a bevel could close.
#
# Absolute, in DOCUMENT units, and that is deliberate after two relative
# versions failed in opposite directions. The parser's own weld threshold
# (min(1.0, 2.5% of the subpath diagonal)) reads 1.0 on a 1 x 1082 hairline
# divider, which is the entire width of the thing, so it went through as
# "already touching" and kept the full bevel. A fraction of the shape's smaller
# side fixes that one and breaks the border ring instead, where the subpath is
# 400 wide and the wall it has to protect is 2.
#
# The corpus leaves an easy gap to sit in: Figma's outlining brings a glyph
# contour back on itself to within 0.002-0.015, and the narrowest real feature
# in any fixture is the 1.0 divider. Two orders of magnitude apart.
_CONTACT_EPS = 0.05

# How closely the polyline has to follow a curved outline. Only curves pay it: a
# straight run is a single segment at any tolerance, which is the whole reason
# for working in segments.
#
# Tied to the bevel being asked about AND to the shape, whichever is tighter.
# The bevel alone is not enough: asking for 20 mm on a 6.7 mm circle gives a
# tolerance of 2 mm, which turns that circle into a four-sided diamond, and
# then the measurement is of the diamond. A circle came out at 1.89 where
# its real limit is 2.67 for exactly this reason (0.62.1).
_CURVE_TOL_FRACTION = 0.1
_CURVE_TOL_OF_SHAPE = 0.01   # ...of the outline's own bbox diagonal

# Roughly how many segments to aim for per grid cell. The cell only has to be
# AT LEAST the search radius for the 3x3 scan to be exhaustive, and sizing it
# exactly there was measured to be the whole cost: 134k segments produced 275k
# cells holding one or two segments each, and the loop around them was 96% of
# the time while the actual geometry was 4%.
_CELL_TARGET_SEGMENTS = 8.0


# --------------------------------------------------------------------------
# Turning anchors into a polyline
# --------------------------------------------------------------------------

def _bezier_point(p0: Vec, p1: Vec, p2: Vec, p3: Vec, t: float) -> Vec:
    mt = 1.0 - t
    a, b, c, d = mt * mt * mt, 3 * mt * mt * t, 3 * mt * t * t, t * t * t
    return (a * p0[0] + b * p1[0] + c * p2[0] + d * p3[0],
            a * p0[1] + b * p1[1] + c * p2[1] + d * p3[1])


def _dist(a: Vec, b: Vec) -> float:
    return math.hypot(b[0] - a[0], b[1] - a[1])


def _bezier_segments(anchors: Sequence[Anchor3], closed: bool):
    """(P0, P1, P2, P3) per bezier segment, closing the loop when closed."""
    n = len(anchors)
    if n < 2:
        return
    last = n if closed else n - 1
    for i in range(last):
        a, b = anchors[i], anchors[(i + 1) % n]
        yield ((a[0][0], a[0][1]), (a[2][0], a[2][1]),
               (b[1][0], b[1][1]), (b[0][0], b[0][1]))


# Above this opening the wall CONTINUES: either it is straight, or it is a smooth
# curve.
#
# It is the number that makes the measurement immune to adaptive subdivision, and
# that immunity is not cosmetic. An anchor created by De Casteljau has collinear
# handles by construction, so its joint measures exactly 180 degrees: the shape
# has not changed, only its parameterisation. Without this, a 32-tip star (2
# degrees per tip, curved sides) got 0.057 mm because each side splits in four
# and the tip's reach fell from 16.19 to 4.10: four times less bevel for having
# moved control points.
_SMOOTH_MIN_DEG = 179.9


def _junctions(anchors: Sequence[Anchor3], closed: bool):
    """(bezier segments, [(opening, signed turn)] per joint).

    The joint with index i is the anchor that OPENS segment i, that is, the corner
    between segment i-1 and segment i. Opening in degrees, measured between the
    two directions that meet there: 40.6 for the tip of a 4-point star, 70.5 for
    the valley of an 8-point one, 180 for a wall that continues. The sign of the
    turn is relative to the subpath's own winding, which is reliable within one
    outline (see _convex_radius): positive = convex.
    """
    segs = list(_bezier_segments(anchors, closed))
    n = len(segs)
    out: List[Tuple[float, float]] = [(180.0, 0.0)] * n
    if n < 2:
        return segs, out
    area2 = 0.0
    for p0, _p1, _p2, p3 in segs:
        area2 += p0[0] * p3[1] - p3[0] * p0[1]
    turn_dir = 1.0 if area2 >= 0 else -1.0
    for i in range(n):
        prev = segs[i - 1] if (closed or i > 0) else None
        if prev is None:
            continue
        nxt = segs[i]
        # The direction the anchor is reached by and the one it is left by, taken
        # from the handles and falling back to the chord when a handle sits on
        # its anchor (which is how a straight segment arrives).
        ax, ay = prev[3][0] - prev[2][0], prev[3][1] - prev[2][1]
        if math.hypot(ax, ay) <= 1e-12:
            ax, ay = prev[3][0] - prev[0][0], prev[3][1] - prev[0][1]
        bx, by = nxt[1][0] - nxt[0][0], nxt[1][1] - nxt[0][1]
        if math.hypot(bx, by) <= 1e-12:
            bx, by = nxt[3][0] - nxt[0][0], nxt[3][1] - nxt[0][1]
        la, lb = math.hypot(ax, ay), math.hypot(bx, by)
        if la <= 1e-12 or lb <= 1e-12:
            continue
        ax, ay, bx, by = ax / la, ay / la, bx / lb, by / lb
        cos_turn = max(-1.0, min(1.0, ax * bx + ay * by))
        opening = 180.0 - math.degrees(math.acos(cos_turn))
        out[i] = (opening, (ax * by - ay * bx) * turn_dir)
    return segs, out


def _walls(lengths: Sequence[float], junc: Sequence[Tuple[float, float]],
           closed: bool):
    """[(start joint, end joint, length)] per WALL.

    A wall is the run of outline between two real corners, so it crosses however
    many smooth joints it needs to. It is what replaces the old "length of the
    neighbouring segment", which changed value every time subdivision split a
    segment without touching the shape. `None` at one end = there is no corner
    there (the start or the end of an open subpath).

    O(n): one cumulative sum and one pass over the corners.
    """
    n = len(lengths)
    if n == 0:
        return []
    pref = [0.0]
    for L in lengths:
        pref.append(pref[-1] + L)
    total = pref[-1]
    corners = [i for i in range(n) if junc[i][0] < _SMOOTH_MIN_DEG]
    if not corners:
        return []                         # no corners, nothing to measure

    def span(a: int, b: int) -> float:
        """Sum of lengths[a:b], wrapping around if needed."""
        if b > a:
            return pref[b] - pref[a]
        return total - (pref[a] - pref[b])

    walls: List[Tuple[Optional[int], Optional[int], float]] = []
    m = len(corners)
    if closed:
        if m == 1:
            walls.append((corners[0], corners[0], total))
        else:
            for k, c in enumerate(corners):
                nxt = corners[(k + 1) % m]
                walls.append((c, nxt, span(c, nxt)))
    else:
        if corners[0] > 0:
            walls.append((None, corners[0], pref[corners[0]]))
        for k, c in enumerate(corners):
            end = corners[k + 1] if k + 1 < m else None
            stop = corners[k + 1] if k + 1 < m else n
            if stop > c:
                walls.append((c, end, pref[stop] - pref[c]))
    return walls


def _wall_reach(segs, a: Optional[int], b: Optional[int], arc: float) -> float:
    """How far a wall reaches for the rounding of its corners: the CHORD between
    the two vertices, not the arc.

    With a straight wall the two measures are the same, which is the case for any
    straight-sided star and the reason this moves nothing that was calibrated.
    They part company when the wall curves, and there the chord tells the truth:
    A star with ROUNDED valleys has, between two tips, a single smooth wall of
    71 of arc that dips into the valley and climbs back out, when from tip to
    tip there are 41. With the arc it gave 2.38 against an accepted 1.5; with
    the chord, 1.38.

    The chord is zero when the wall goes all the way round (a teardrop, a single
    vertex), and there it falls back to the arc, which is what used to be
    measured.
    """
    if a is None or b is None or a == b:
        return arc
    va = segs[a][0]
    vb = segs[b][0]
    chord = _dist(va, vb)
    return chord if chord > 0.0 else arc


def _chord_deviation(p0: Vec, p1: Vec, p2: Vec, p3: Vec) -> float:
    """How far the handles sit off the line between the anchors. Straight in,
    zero out. Same estimator set_adaptive_resolution uses, same reason: a
    segment whose handles lie on the chord IS a line, however long it is."""
    vx, vy = p3[0] - p0[0], p3[1] - p0[1]
    length = math.hypot(vx, vy)
    if length < 1e-12:
        return max(_dist(p1, p0), _dist(p2, p0))
    worst = 0.0
    for h in (p1, p2):
        worst = max(worst, abs((h[0] - p0[0]) * vy - (h[1] - p0[1]) * vx) / length)
    return worst


def polyline_of(anchors: Sequence[Anchor3], closed: bool, tol: float) -> List[Vec]:
    """The outline as a polyline that stays within `tol` of the true curve.

    Adaptive, so a straight run is ONE segment however long it is. That is what
    makes the clearance below exact instead of sampled: the two long sides of a
    370 x 4 divider are a segment each, and the distance between two segments is
    a formula, not a search over points that happen to have been placed on them.
    """
    pts: List[Vec] = []
    segs = list(_bezier_segments(anchors, closed))
    for p0, p1, p2, p3 in segs:
        d = _chord_deviation(p0, p1, p2, p3)
        n = 1 if d <= 0 else max(1, int(math.ceil(math.sqrt((3.0 * d) / (4.0 * tol)))))
        n = min(n, 64)
        for i in range(n):
            pts.append(_bezier_point(p0, p1, p2, p3, i / n))
    if segs and not closed:
        pts.append(segs[-1][3])
    return pts


# --------------------------------------------------------------------------
# Segment geometry
# --------------------------------------------------------------------------

def _seg_seg_distance(a0: Vec, a1: Vec, b0: Vec, b1: Vec):
    """Closest approach of two line segments, and where along each of them it
    happens (0..1). Exact, which is the point of working in segments: there is
    no sampling error left to undo afterwards.

    The two parameters are not decoration. The arc separation between the two
    pieces has to be measured AT the closest approach, and using the segments'
    midpoints instead is wrong by half a segment each way, which on a long wall
    is most of the answer: the cap of a 5.8 x 1.7 pill read as a neck 0.64 wide
    because the straight edge beside it is one 4.2-long segment whose midpoint
    is far from where the two actually meet.
    """
    ux, uy = a1[0] - a0[0], a1[1] - a0[1]
    vx, vy = b1[0] - b0[0], b1[1] - b0[1]
    wx, wy = a0[0] - b0[0], a0[1] - b0[1]
    a = ux * ux + uy * uy
    b = ux * vx + uy * vy
    c = vx * vx + vy * vy
    d = ux * wx + uy * wy
    e = vx * wx + vy * wy
    # Relative, not absolute. `den` scales as length to the fourth, so a fixed
    # epsilon means a different thing per working scale: at millimetres two
    # parallel segments left a residue above 1e-18 and took the skew branch,
    # at metres they fell below it and took the parallel one. Same shape, two
    # answers, which is how a circle came out unclamped in Blender while
    # the same circle measured fine offline.
    den = a * c - b * b
    if den > 1e-12 * a * c:
        s = max(0.0, min(1.0, (b * e - c * d) / den))
    elif a > 0.0:
        # Parallel, so every point along the overlap is equally close and the
        # choice is ours. Take the MIDDLE of the overlap, not an end: the two
        # long sides of a thin bar are exactly this case, and picking an end
        # puts the answer right beside the cap that joins them, where the arc
        # separation is tiny and the neck gets thrown out as a corner.
        s0 = -d / a
        s1 = (b - d) / a
        lo, hi = max(0.0, min(s0, s1)), min(1.0, max(s0, s1))
        s = (lo + hi) / 2.0 if lo <= hi else (0.0 if hi < 0.0 else 1.0)
    else:
        s = 0.0
    t = (b * s + e) / c if c > 1e-18 * a else 0.0
    t = max(0.0, min(1.0, t))
    if den > 1e-12 * a * c:
        s = max(0.0, min(1.0, (b * t - d) / a if a > 1e-18 else 0.0))
    return math.hypot(wx + s * ux - t * vx, wy + s * uy - t * vy), s, t


class _Seg:
    __slots__ = ("a", "b", "sub", "arc", "length", "lo", "hi")

    def __init__(self, a: Vec, b: Vec, sub: int, arc: float):
        self.a = a
        self.b = b
        self.sub = sub          # which subpath it belongs to
        self.arc = arc          # arc length at its START, along that subpath
        self.length = _dist(a, b)
        self.lo = (min(a[0], b[0]), min(a[1], b[1]))
        self.hi = (max(a[0], b[0]), max(a[1], b[1]))


def _bbox_diagonal(subpaths) -> float:
    """Diagonal of the whole outline's bounding box, from the anchors alone."""
    lo_x = lo_y = float('inf')
    hi_x = hi_y = float('-inf')
    for anchors, _closed in subpaths:
        for a in anchors:
            lo_x = min(lo_x, a[0][0])
            hi_x = max(hi_x, a[0][0])
            lo_y = min(lo_y, a[0][1])
            hi_y = max(hi_y, a[0][1])
    if lo_x > hi_x:
        return 0.0
    return math.hypot(hi_x - lo_x, hi_y - lo_y)


def _segments_of(subpaths: Sequence[Tuple[Sequence[Anchor3], bool]], tol: float):
    """(segments of the whole outline, total length per subpath, arc positions of
    the CORNERS per subpath).

    The corners come out of here because the neck needs them in order to know
    whether two pieces that see each other are a channel or the two walls of one
    tip, and that question is answered by counting how many corners lie between
    them along the way. It walks bezier segment by bezier segment instead of
    calling `polyline_of` in one go, which is all that is needed to know what arc
    position each anchor falls at.
    """
    segs: List[_Seg] = []
    totals: List[float] = []
    corners: List[List[float]] = []
    for si, (anchors, closed) in enumerate(subpaths):
        bsegs, junc = _junctions(anchors, closed)
        if not bsegs:
            totals.append(0.0)
            corners.append([])
            continue
        marks: List[float] = []
        arc = 0.0
        prev_pt: Optional[Vec] = None
        first_pt: Optional[Vec] = None
        for i, (p0, p1, p2, p3) in enumerate(bsegs):
            d = _chord_deviation(p0, p1, p2, p3)
            steps = 1 if d <= 0 else max(
                1, int(math.ceil(math.sqrt((3.0 * d) / (4.0 * tol)))))
            steps = min(steps, 64)
            for k in range(steps):
                pt = _bezier_point(p0, p1, p2, p3, k / steps)
                if prev_pt is None:
                    first_pt = pt
                else:
                    seg = _Seg(prev_pt, pt, si, arc)
                    arc += seg.length
                    if seg.length > 0.0:
                        segs.append(seg)
                if k == 0 and junc[i][0] < _SMOOTH_MIN_DEG:
                    marks.append(arc)
                prev_pt = pt
        if prev_pt is not None:
            end = first_pt if closed else bsegs[-1][3]
            if end is not None:
                seg = _Seg(prev_pt, end, si, arc)
                arc += seg.length
                if seg.length > 0.0:
                    segs.append(seg)
        totals.append(arc)
        corners.append(marks)
    return segs, totals, corners


# --------------------------------------------------------------------------
# The measurement
# --------------------------------------------------------------------------

def _convex_radius(subpaths, probe: float):
    """(radius, arc length) at every place the outline curves OUTWARD.

    The second thing that folds a bevel. A bevel rounds the top rim by moving
    it inward, and the inward offset of a convex arc of radius r has radius
    r - b: at b = r it collapses to a point and past it the arc turns inside
    out. Measured over five shapes with the depth taken out of the way, each
    one jumps in folded edges exactly as the bevel crosses its own radius:
    rect rx=8 goes 0 -> 156 AT 8, rx=28 137 -> 373 AT 28, a pill 95 -> 332 AT
    40, a circle 8 -> 259 AT 40.

    Computed from the BEZIER, not from the polyline. Curvature is a property
    of the curve and reading it off a tessellation makes it depend on how
    finely we happened to tessellate: with the tolerance the caller uses, an
    8 mm fillet on a 208 mm button came out as one straight segment and the
    limit vanished entirely.

    CONCAVE turns are excluded, and that is measured too. An L with a 16 mm
    concave fillet shows no jump at 16 at all (460 folds at bevel 4 rising
    smoothly to 970 at 20), because an inward offset makes a concave arc
    WIDER, never narrower. Counting it clamped that shape for nothing.
    """
    out = []
    for anchors, closed in subpaths:
        n = len(anchors)
        if n < 2:
            continue
        segs = list(_bezier_segments(anchors, closed))
        if not segs:
            continue
        # Which way this loop turns, so "outward" has a meaning. Taken from the
        # loop's own signed area, which is reliable WITHIN a subpath even when
        # the winding is inconsistent between them (Figma's outlined text).
        area2 = 0.0
        for p0, _p1, _p2, p3 in segs:
            area2 += p0[0] * p3[1] - p3[0] * p0[1]
        turn = 1.0 if area2 >= 0 else -1.0
        for p0, p1, p2, p3 in segs:
            # Curvature of a cubic at its midpoint: |B' x B''| / |B'|^3.
            dx = 0.75 * ((p3[0] - p0[0]) + (p2[0] - p1[0]))
            dy = 0.75 * ((p3[1] - p0[1]) + (p2[1] - p1[1]))
            ddx = 3.0 * (p0[0] - p1[0] - p2[0] + p3[0])
            ddy = 3.0 * (p0[1] - p1[1] - p2[1] + p3[1])
            speed = math.hypot(dx, dy)
            if speed <= 1e-12:
                continue
            cross = dx * ddy - dy * ddx
            if cross * turn <= 0.0:
                continue   # straight or concave: an inward offset only helps
            radius = (speed ** 3) / abs(cross)
            if radius >= probe:
                continue
            # Arc length, near enough from the control polygon.
            length = (_dist(p0, p1) + _dist(p1, p2) + _dist(p2, p3)
                      + _dist(p0, p3)) / 2.0
            out.append((radius, length))
    return out


def _corner_terms(subpaths):
    """((wedge limit, weight) per convex corner, the same per concave valley).

    A corner is where the outline changes direction at an anchor, which is
    invisible to everything else in this file: the neck test throws corners out
    by design (_FACING_MIN_COS) and the curvature test reads arcs, not vertices.
    That gap is what let star shapes through with the full bevel.

    Angles are in degrees and both are measured the same way, as the opening
    between the two edges meeting at the anchor: 40.6 for the point of a
    4-pointed star, 70.5 for the valley between the points of an 8-pointed one.
    Both are used up ALONG the edge, not across it: the rounding of a corner of
    opening `t` reaches `b*cot(t/2)` from the vertex.

    The difference is who gets asked. The VALLEY is measured per corner, because
    a valley's miter is used up against its own edge and its coefficient is
    calibrated that way (`_MITER_VALLEY_FRACTION`). The WEDGE is measured per
    EDGE, and its two ends split it: when both ends of an edge are sharp, the
    two roundings advance along the same piece of outline and meet halfway. That
    is what shows up as "the middle faces ride over each other" on shapes
    with no concave vertex at all (Star 10, 32 points of 2 degrees: 16.19 /
    (57.9 + 57.9) = 0.140 mm, against a measured 0.15). With one smooth end the
    split changes nothing and the number matches the old per-corner version.

    Convex or concave comes from the sign of the turn against the subpath's own
    winding, which is reliable within a subpath (see _convex_radius).

    The weight is the edge length, so the weighted percentile reads it the way
    it reads everything else here: what matters is how much of the outline is
    made of that. A star is corners from end to end; a rectangle has four and
    they are 90 degrees, so they never make the cut.
    """
    rows: List[Tuple[float, float]] = []
    valleys: List[Tuple[float, float]] = []
    for anchors, closed in subpaths:
        segs, junc = _junctions(anchors, closed)
        n = len(segs)
        if n < 2:
            continue
        lengths = [(_dist(a, b) + _dist(b, c) + _dist(c, d) + _dist(a, d)) / 2.0
                   for a, b, c, d in segs]
        walls = _walls(lengths, junc, closed)
        if not walls:
            continue
        # How much each corner eats along its wall: the round is tangent to both
        # faces, so the tangency point sits b*cot(half) from the vertex. Sharp
        # convex ones only, which are the ones with a whole wall behind them.
        eats: Dict[int, float] = {}
        for i in range(n):
            opening, cross = junc[i]
            if (opening >= _SMOOTH_MIN_DEG or cross <= 0.0
                    or opening >= _WEDGE_MAX_INTERIOR_DEG):
                continue
            eats[i] = 1.0 / math.tan(math.radians(opening / 2.0))
        # The valley is measured per corner, against the shorter of its two walls.
        reach_in: Dict[int, float] = {}
        reach_out: Dict[int, float] = {}
        for a, b, L in walls:
            reach = _wall_reach(segs, a, b, L)
            if a is not None:
                reach_out[a] = reach
            if b is not None:
                reach_in[b] = reach
        for i in range(n):
            opening, cross = junc[i]
            if opening >= _SMOOTH_MIN_DEG or cross > 0.0:
                continue
            if opening >= _MITER_VALLEY_DEG:
                continue
            reach = min(reach_in.get(i, 0.0), reach_out.get(i, 0.0))
            if reach > 0.0:
                valleys.append((reach * math.tan(math.radians(opening / 2.0)),
                                reach))
        # And the wedge is measured per WALL, with its two ends sharing it.
        for a, b, L in walls:
            share = eats.get(a, 0.0) + eats.get(b, 0.0)
            if a is not None and a == b:
                share = 2.0 * eats.get(a, 0.0)   # a single corner, the loop
            reach = _wall_reach(segs, a, b, L)
            if share <= 0.0 or reach <= 0.0:
                continue
            rows.append((reach / share, L))
    return rows, valleys


def _corners_between(marks: Sequence[float], pa: float, pb: float) -> int:
    """How many corners lie between two points of the outline, by the shorter way.

    It is what separates a channel from a wedge, and it is needed because the
    parallelism test cannot: the two walls of a tip narrower than 18 degrees run
    almost antiparallel, so they read as a channel. EXACTLY one corner between
    them = they are that corner's two flanks, and the wedge term handles those
    with its own law. With two or more there is already a way back: the two long
    sides of a divider have both of its caps in between.

    Zero corners is NOT discarded, and that detail matters: a fully smooth outline
    (a circle, an oval, a shape with a rounded waist) has none, and there the real
    width is measured by this term and nothing else. Separating neighbouring
    pieces of the same smooth run is `_NECK_ARC_RATIO`'s job, which is what it is
    for.

    Before adaptive subdivision the arc test did this by accident, because the two
    sides of a tip come close right at the vertex they share. Once they are split
    into four pieces they stop touching and the neck started measuring the needle's
    gap: Star 11 fell from 7.52 to 1.16 without the shape changing.
    """
    if not marks:
        return 0
    lo, hi = (pa, pb) if pa <= pb else (pb, pa)
    inside = bisect.bisect_right(marks, hi) - bisect.bisect_left(marks, lo)
    return min(inside, len(marks) - inside)


def _neck(segs: List[_Seg], totals: Sequence[float],
          corners: Sequence[Sequence[float]], probe: float,
          contact: float, percentile: float) -> Optional[float]:
    """How close the outline comes to itself, over most of its length.

    For every segment, the exact distance to the nearest piece of outline that
    is not its own neighbour, looking no further than `probe`. Then the value
    at the percentile, weighted by LENGTH — the question is what fraction of
    the outline is narrow, and a long straight wall is one segment while a
    curve is many, so counting segments would weight curves.

    None when the outline never comes within `probe` of itself, which is the
    common answer and the reason this is affordable per object: nothing else
    gets computed.
    """
    if probe <= 0.0 or not segs:
        return None
    total_len = 0.0
    lo_x = lo_y = float('inf')
    hi_x = hi_y = float('-inf')
    for s in segs:
        total_len += s.length
        lo_x = min(lo_x, s.lo[0])
        lo_y = min(lo_y, s.lo[1])
        hi_x = max(hi_x, s.hi[0])
        hi_y = max(hi_y, s.hi[1])
    if total_len <= 0.0:
        return None
    span = max(hi_x - lo_x, 1e-9) * max(hi_y - lo_y, 1e-9)
    cell = max(probe, math.sqrt(span / max(len(segs) / _CELL_TARGET_SEGMENTS, 1.0)))

    cells: Dict[Tuple[int, int], List[int]] = {}
    for i, s in enumerate(segs):
        for cx in range(int(math.floor(s.lo[0] / cell)),
                        int(math.floor(s.hi[0] / cell)) + 1):
            for cy in range(int(math.floor(s.lo[1] / cell)),
                            int(math.floor(s.hi[1] / cell)) + 1):
                cells.setdefault((cx, cy), []).append(i)

    best: Dict[int, float] = {}
    for (cx, cy), members in cells.items():
        neigh: List[int] = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                got = cells.get((cx + dx, cy + dy))
                if got:
                    neigh.extend(got)
        for ia in members:
            sa = segs[ia]
            found = best.get(ia, probe)
            for ib in neigh:
                if ib == ia:
                    continue
                sb = segs[ib]
                if (sa.lo[0] - sb.hi[0] > found or sb.lo[0] - sa.hi[0] > found
                        or sa.lo[1] - sb.hi[1] > found
                        or sb.lo[1] - sa.hi[1] > found):
                    continue
                d, ta, tb = _seg_seg_distance(sa.a, sa.b, sb.a, sb.b)
                if d >= found or d <= contact:
                    continue
                # Do the two run parallel? A channel does, a corner does not.
                if sa.length > 0.0 and sb.length > 0.0:
                    cos = abs(((sa.b[0] - sa.a[0]) * (sb.b[0] - sb.a[0])
                               + (sa.b[1] - sa.a[1]) * (sb.b[1] - sb.a[1]))
                              / (sa.length * sb.length))
                    if cos < _FACING_MIN_COS:
                        continue  # a corner, not two walls
                if sb.sub == sa.sub:
                    pa = sa.arc + ta * sa.length
                    pb = sb.arc + tb * sb.length
                    arc = abs(pb - pa)
                    total = totals[sa.sub]
                    if total > 0.0:
                        arc = min(arc, total - arc)  # the short way round
                    if arc < _NECK_ARC_RATIO * d:
                        continue  # the next piece along the same run
                    if _corners_between(corners[sa.sub], pa, pb) == 1:
                        continue  # the two walls of a wedge, not a channel
                found = d
            best[ia] = found

    near = [(d, segs[i].length) for i, d in best.items() if d < probe]
    if not near:
        return None
    return _percentile(near, total_len, percentile)


def _percentile(rows: List[Tuple[float, float]], total_len: float,
                percentile: float) -> Optional[float]:
    """Value at `percentile` of the way up a length-weighted distribution."""
    if not rows or total_len <= 0.0:
        return None
    rows.sort()
    want = percentile * total_len
    run = 0.0
    for value, length in rows:
        run += length
        if run >= want:
            return value
    return None


def _curvature_limit(subpaths, total_len: float, probe: float,
                     percentile: float):
    """(largest bevel the outline's own curvature allows, how ROUND the shape
    is). Roundness is the fraction of the outline sitting at that radius, and
    Weighted by arc length and read at the same percentile as everything
    else, so a rectangle's four sharp corners (radius zero, length almost
    zero) need no special case while the four fillets of a button, which are
    11% of its perimeter, do decide."""
    rows = _convex_radius(subpaths, probe)
    if not rows or total_len <= 0.0:
        return None
    return _percentile(list(rows), total_len, percentile)


def needs_miter(subpaths: Sequence[Tuple[Sequence[Anchor3], bool]]) -> bool:
    """Does the Mesh Bevel's `Miter` need turning on for this shape?

    Yes when the outline has sharp concave valleys AND is made of them. Both
    conditions are needed: turning it on for a shape with no valleys wrecks it (a
    rounded badge of 32 lobes goes from holding 4 mm to bursting at 1), and an
    outlined glyph has sharp valleys at every junction without being a star.

    The fraction separates with room to spare: two sharp-tipped stars give
    0.500, and across 277 objects from two real screens the maximum is 0.225.

    It is called BEFORE `allowed_bevel`, because the cap depends on the mode.
    """
    if not subpaths:
        return False
    _wedges, valleys = _corner_terms(subpaths)
    if not valleys:
        return False
    total = 0.0
    for anchors, closed in subpaths:
        for p0, p1, p2, p3 in _bezier_segments(anchors, closed):
            total += (_dist(p0, p1) + _dist(p1, p2) + _dist(p2, p3)
                      + _dist(p0, p3)) / 2.0
    if total <= 0.0:
        return False
    return sum(w for _v, w in valleys) / total >= _MITER_MIN_FRACTION


def allowed_bevel(subpaths: Sequence[Tuple[Sequence[Anchor3], bool]],
                  requested: float, unit_scale: float = 1.0,
                  percentile: Optional[float] = None,
                  miter: bool = False) -> float:
    """The largest bevel this outline can hold, never above `requested`.

    ONE pass, and nothing to refine afterwards: the distance between two
    segments is a formula. What keeps it affordable per object is that the
    search radius is tied to the bevel being asked about, so if no part of the
    outline comes within reach of it the answer is "all of it" and the grid
    never finds a pair to measure. Over the fixtures that is most objects in a
    screen, and the whole measurement costs 0.2 to 1.5 ms per shape.

    `subpaths` is a sequence of (anchors, closed), where each anchor is
    (point, left handle, right handle) — Blender's bezier points and the
    parser's Anchor both fit without conversion.

    The answer is a margin times the geometric limit, not the limit itself: at
    exactly half the narrowest passage the two walls touch and the top face
    closes to a knife edge. `_SAFETY` for the neck and the wedge,
    `_CURVE_SAFETY` for the curvature term, `_MITER_VALLEY_FRACTION` for the
    valley, and each one says next to itself what it was measured against.

    `unit_scale` is how many of the caller's units make one DOCUMENT unit, so
    the contact threshold means the same thing whichever side of the scale the
    caller works on: 1.0 when measuring parsed geometry, and the port's scale
    (0.001 by default) when measuring a Blender curve.
    """
    if requested <= 0.0:
        return max(requested, 0.0)
    tol = requested * _CURVE_TOL_FRACTION
    diag = _bbox_diagonal(subpaths)
    if diag > 0.0:
        tol = min(tol, diag * _CURVE_TOL_OF_SHAPE)
    segs, totals, corners = _segments_of(subpaths, max(tol, 1e-9))
    if not segs:
        return requested
    contact = _CONTACT_EPS * max(unit_scale, 1e-12)
    if percentile is None:
        percentile = _CLEARANCE_PERCENTILE
        curve_percentile = _CURVE_PERCENTILE
    else:
        curve_percentile = percentile   # text: its own regime for everything
    # A neck of width w is closed by a bevel of w/2, and what gets GRANTED is
    # _SAFETY of that, so every neck narrower than 2 x requested / _SAFETY can
    # bite and the search has to reach that far. Until 20-12-2026 it stopped at
    # 2 x requested, the touching point, so a neck between the two went unseen
    # and got the whole bevel: a 1 px border asked for 0.5 got exactly its
    # half-width, where the bars measured above fold at 0.83 to 0.90 of it. Now
    # 0.4. Over the corpus: 33 shapes move at 0.5 mm, 8 at 2 mm and 3 at 5 mm,
    # all down to the margin, and the measurement costs about 10% more.
    probe = 2.0 * requested / _SAFETY

    curve = _curvature_limit(
        subpaths, sum(x.length for x in segs), probe, curve_percentile)

    # Corners, which nothing else here looks at.
    wedges, valleys = _corner_terms(subpaths)
    total_len = sum(x.length for x in segs)
    allowed = requested
    if wedges:
        wedge = _percentile(list(wedges), total_len,
                            max(percentile, _WEDGE_PERCENTILE))
        if wedge is not None:
            allowed = min(allowed, _SAFETY * wedge)
    if miter and valleys:
        # With the miter on the valley rules, and with its own coefficient. It is
        # read at the same percentile as the wedges for the same reason: these
        # rows only cover the corners, not the whole outline.
        valley = _percentile(list(valleys), total_len,
                             max(percentile, _WEDGE_PERCENTILE))
        if valley is not None:
            allowed = min(allowed, _MITER_VALLEY_FRACTION * valley)
    neck = _neck(segs, totals, corners, probe, contact, percentile)
    if neck is not None:
        allowed = min(allowed, _SAFETY * neck / 2.0)
    if curve is not None:
        allowed = min(allowed, _CURVE_SAFETY * curve)
    return allowed
