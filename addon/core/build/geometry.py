"""Geometry application: turning a parsed curve into the actual extrude/
bevel/offset settings on the Blender curve data.

apply_geometry() is deliberately the ONLY place that decides how a shape
gets its volume — Geometry Nodes mode (gn.py) branches inside it, so
nothing else in the builder needs to know which method is active. See the
banner comment on apply_geometry() for the full reasoning.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

from ..svg_parser import Style
from . import clearance
from . import subdivision

# A fixed bevel that looks right on a 700 px frame shreds an 11 px glyph or a
# 14 px checkbox, so the bevel is capped per object by what the shape can
# absorb. WHAT it can absorb is measured on the outline (see build/clearance.py
# and bevel-holgura.md); until 0.62.0 it was three proportions of the object,
# which handed a different bevel to every object in a screen.
#
# THE EXTRUDE IS NEVER TOUCHED BY THE CAP: extrude_eff =
# extrude − bevel_eff keeps the total height at exactly 2 × extrude for every
# shape, so nothing ever sinks below its container.
#
# Images keep a proportional cap of their own, in build/images.py: their bevel
# is a mesh Bevel modifier with clamp overlap, which is a different mechanism
# with its own safety net.
_BEVEL_CAP_SHAPE = 0.05    # images only, see build/images.py

# LIVE text only: a FONT datablock has no splines, so the outline cannot be
# measured and a proportion of the em is all there is. Measured value, not the
# 2% that shipped until 0.62.0 — across 381 outlined text objects the real
# clearance is 1.15% of the em at the median, and 0.5% is the largest fraction
# that nothing in the corpus exceeds.
_BEVEL_CAP_TEXT_EM = 0.005

# And what fraction of the THICKNESS the bevel may occupy. Its geometric limit is
# the whole half-height, because both edges round by the same amount and past
# that they meet inside the solid, and that is MEASURED twice against the mesh:
# the 208x38 button of 0.62.2 jumps in fold count right as it crosses 10 on a
# thickness of 20, and a Star 6 shape, also 20 thick, does not show the
# artefact until exactly 10.
#
# So this number is NOT the `clearance.SAFETY` it used to be. That 0.8 was
# borrowed from the outline, where the limit is two walls touching and the top
# face closes to a knife edge before it gets there; here there is no knife edge,
# there is a hard stop. The accepted threshold is 9.5 of those 10, and 0.9 is
# the step below that threshold, the same way `_CURVE_SAFETY` stays below the
# measured fold.
#
# And there is a visual reason for this particular number: what is left of
# vertical wall measures 0.1 of the half-height, so
# the order of one facet of the bevel itself, which makes the edge read as one
# more face in the series instead of as a leftover. Below 0.9 it looks like a
# clipped wall again; above it, it disappears and the edge closes on itself.
#
# On a normal port this never shows: with the default extrude the half-height is
# 12.5 mm and the cap does not bite until 11.25 is asked for. It shows exactly when
# a bevel of the order of the thickness is requested.
_DEPTH_SAFETY = 0.9


def border_lift(settings, is_border: bool) -> float:
    """HALF the extra height a border gets over the shape it wraps.

    A stroke is a separate piece by definition, so it doesn't step up over
    its content like a stacked shape does: it grows out of it. The growth is
    one-sided, though — the back face stays flush with the solid and the
    whole offset comes out the front, because a border poking out the back
    reads as a mistake from behind.

    In numbers, with extrude 10 and offset 2: the fill spans -10..+10 and
    its border spans -10..+12. That's a piece of half-height 11 sitting 1
    above the fill's centre, so both callers need `offset / 2` — the
    half-height and the shift — which is what this returns.

    The bevel is NOT part of this the way it is part of the stacking step.
    It's in the step because a shape lifted less than its own bevel reads
    smaller rather than higher, and a stroke isn't sitting on top of
    anything: it comes through the fill, so clearing it by the offset is
    enough."""
    if not is_border:
        return 0.0
    return max(getattr(settings, "shape_offset", 0.0), 0.0) / 2.0


# --- minimum separation between things that share a place ------------------
# Two extruded, bevelled solids occupying the same space cross and it shows (in
# EEVEE, in Cycles and while orbiting), so whatever shares a place without
# resting on anything is separated by this. Why this number, in structure.
COPLANAR_OFFSET = 1e-5          # 0,01 mm

# Text needs more than that. With the port on screen at a metre or three, 0,01 mm
# between a caption and its background is still the same depth: the text comes
# out washed or broken, in EEVEE and in Cycles alike (seen on `event details`,
# 23-12-2026; at 0,05 mm it is clean in all of them). And 0,0596 mm is the least an
# orthographic viewport tells apart with Blender's own clipping (by-design.md), so
# 0,06. This is the least a text rises over what it sits on, and Raise Text only
# counts above it: that field is for giving type a height of its own, never for
# fixing this. It can be bigger than the shapes' because text doesn't stack on text.
# In document units: a design ported at twice the scale is seen from twice as far.
TEXT_MIN_RISE = 0.06

# And a clip's mask is pulled HALF of that inwards. It is needed because when a
# shape overflows the clip its wall is not its outline, it is the boolean's cut
# face, which lands on the clip's plane: over the border of a full-bleed frame
# that coincides with the background's wall, and the background is exempt from
# its own clip (seen with a panel that overflows by 1216 mm).
#
# Half and not the same amount, for two measurable reasons: with the same number
# the mask would land EXACTLY where the outline of a flush shape ends (and that
# one has already shrunk), and a boolean with coplanar inputs is the classic way
# to make the solver return garbage. With half, the mask stays outside that
# outline, so a flush shape is not cut and nothing bites into it.
CLIP_COPLANAR_INSET = COPLANAR_OFFSET / 2.0


def scale_inward(slots, axes, delta: float):
    """Pull the points of `slots` [(owner, attribute)] `delta` inwards (or
    outwards, if negative), on the marked axes.

    Scaled about the shape's centre, NOT with an outline offset: an offset moves
    every point along its normal without mitring the corners and wrecks any
    dense outline, which is why the bevel compensation was dropped in 0.33.0. A
    scale cannot self-intersect anything and the deformation it introduces is
    1e-5 relative.

    The whole vector is written rather than one component at a time, which is
    what works both in bpy and in the tests' mock.
    """
    if not slots or not any(axes):
        return
    vals = [tuple(getattr(o, a)) for o, a in slots]
    for axis in (0, 1):
        if not axes[axis]:
            continue
        lo = min(v[axis] for v in vals)
        hi = max(v[axis] for v in vals)
        span = hi - lo
        # An outline degenerate on this axis (the centre line of a one-sided
        # band) has no "inwards": it is left alone.
        if span <= 4.0 * abs(delta):
            continue
        mid = (lo + hi) / 2.0
        factor = (span - 2.0 * delta) / span
        vals = [tuple(mid + (v[k] - mid) * factor if k == axis else v[k]
                      for k in range(len(v)))
                for v in vals]
    for (owner, attr), v in zip(slots, vals):
        setattr(owner, attr, v)


def curve_point_slots(data):
    """A curve's points as [(owner, attribute)], handles included."""
    slots = []
    for sp in getattr(data, "splines", []) or []:
        for bp in getattr(sp, "bezier_points", []) or []:
            slots.extend(((bp, "co"), (bp, "handle_left"), (bp, "handle_right")))
    return slots


# --- what each object was actually granted --------------------------------
# The panel's Bevel is a CEILING (0.62.0): every object gets what its own
# outline can hold, measured, and that number is usually smaller. Until
# 0.71.0 three other places read the REQUEST as if it were the value — the z
# stacking, the clip solid's height and the redundant-clip margin — so typing
# 1000 to mean "as much bevel as each shape can take" separated the layers by
# a metre and built a 120 m mask. The granted number lives on the object so
# whoever needs it later can read it, and so it can be read off a finished
# port in Blender when a bevel looks wrong.
BEVEL_PROP = "ai2b_bevel"


def note_granted_bevel(obj, value: float) -> float:
    """Record the bevel this object was granted, and hand it back."""
    try:
        v = max(float(value or 0.0), 0.0)
    except (TypeError, ValueError):
        v = 0.0
    try:
        obj[BEVEL_PROP] = v
    except TypeError:
        pass
    return v


def granted_bevel(obj) -> float:
    """The bevel this object was granted; 0.0 when nobody recorded one."""
    try:
        return max(float(obj.get(BEVEL_PROP, 0.0) or 0.0), 0.0)
    except (AttributeError, TypeError, ValueError):
        return 0.0


def _all_splines_cyclic(curve_data) -> bool:
    """True when every spline closes on itself, so the stroke has no ends."""
    any_spline = False
    for sp in curve_data.splines:
        any_spline = True
        if not getattr(sp, "use_cyclic_u", False):
            return False
    return any_spline


def _anchors_of(curve_data):
    """The curve as (anchors, closed) per spline, in the shape clearance wants:
    one tuple of (point, left handle, right handle) per anchor."""
    out = []
    for sp in curve_data.splines:
        anchors = [(bp.co, bp.handle_left, bp.handle_right)
                   for bp in getattr(sp, "bezier_points", []) or []]
        if anchors:
            out.append((anchors, bool(getattr(sp, "use_cyclic_u", False))))
    return out


def wants_miter(curve_data, settings) -> bool:
    """Does this shape need the Mesh Bevel's `Miter` turned on?

    GN mode only: on the native curve route the bevel is a different mechanism
    and this input does not exist. The decision comes purely from the outline,
    and it is taken BEFORE the cap because the cap depends on it.
    """
    if not getattr(settings, "use_geometry_nodes", False):
        return False
    anchors = _anchors_of(curve_data)
    return bool(anchors) and clearance.needs_miter(anchors)


def _capped_bevel(curve_data, settings, text_em: Optional[float],
                  unit_scale: float = 0.001) -> Tuple[float, bool]:
    """The per-object bevel, shared by native and GN modes.

    The panel's number is a CEILING and nothing else: an object gets exactly
    what was asked for unless its own outline cannot hold it, and what it can
    hold is MEASURED (clearance.allowed_bevel) instead of guessed from a
    proportion. Three proportions used to do this job — 5% of the bbox, 2% of
    the em, 0.5 x area/perimeter — and being proportions they handed a
    different bevel to every object in a screen. Full reasoning and the
    numbers in bevel-holgura.md.

    Text keeps its own setting (glyph geometry is dirty and
    type lives at its own scale, so it is often best left at 0), and with that
    setting at its default of 0 the measurement never runs: allowed_bevel
    returns immediately, so a normal port pays nothing for text at all.

    Returns (granted bevel, miter mode). The miter comes out of here because the
    cap DEPENDS on it and has therefore already been computed: whoever writes
    the group's socket has to use this answer instead of asking again, which is
    what happened until 0.77.7 and cost a second walk over the outline on every
    shape with a bevel (~37 ms per screen, measured in phase 2).
    """
    if text_em is not None:
        requested = max(getattr(settings, "bevel_text", 0.0), 0.0)
    else:
        requested = max(settings.bevel_depth, 0.0)
    if requested <= 0.0:
        # With no bevel there is no miter to decide, and `False` is the asset's
        # default.
        return 0.0, False
    # The bevel also has to fit through the THICKNESS, which the outline knows
    # nothing about: the top and bottom rims are each rounded by the same
    # amount, so past half the total height they meet inside the solid.
    # Measured on 0.62.2: a 208 x 38 button 20 mm thick got 14.4 mm of
    # bevel and came out with 1368 folded edges, and the fold count jumps
    # exactly as the bevel crosses 10 = half of that thickness. The margin is
    # its own number and says why next to itself (_DEPTH_SAFETY).
    depth = max(getattr(settings, "extrude_depth", 0.0), 0.0)
    depth_cap = _DEPTH_SAFETY * depth if depth > 0.0 else None
    anchors = _anchors_of(curve_data)
    if not anchors:
        # LIVE text (a FONT datablock) has no splines to measure, so there is
        # nothing to put a number on: the glyph outlines only exist once
        # Blender evaluates the font. Fall back to a fraction of the em, and
        # to the fraction the measurement supports rather than the 2% that
        # shipped until 0.62.0 — across 381 outlined text objects the real
        # clearance is 1.15% of the em at the median and 0.5% is the largest
        # value nothing in the corpus exceeds (bevel-holgura.md).
        if text_em is not None:
            requested = min(requested, _BEVEL_CAP_TEXT_EM * text_em)
        granted = requested if depth_cap is None else min(requested, depth_cap)
        return granted, False
    # The outline limit is measured against what was ASKED FOR, not against the
    # depth cap: the two are independent, and applying the depth first shrinks
    # the search radius so much that the outline's own limits fall outside it
    # (a button lost its corner-radius limit that way and came out at 8
    # instead of 6.4).
    miter = wants_miter(curve_data, settings)
    allowed = clearance.allowed_bevel(
        anchors, requested, unit_scale=unit_scale,
        percentile=(clearance.PERCENTILE_TEXT if text_em is not None else None),
        miter=miter)
    granted = allowed if depth_cap is None else min(allowed, depth_cap)
    return granted, miter


def _fill_like_text(curve_data):
    """Fill glyph outlines the way Blender fills live text.
    A FONT object defaults to the non-zero rule; a plain curve defaults to
    even-odd, which reads a glyph's counters and overlapping contours
    differently — outlined text came in with holes where it shouldn't have
    any. The solver is CDT for everything now, see _set_fill."""
    _set_fill(curve_data, 'NONZERO')


# Delaunay for every filled curve, not just for text.
#
# Blender's default solver is Sweep Line, and until now that is what every
# shape got, because the solver was only ever written for text: it was never a
# decision, it was what happened to be there. And Sweep Line is documented as
# "a fast triangulation method intended for well-behaved outlines" that does
# NOT support self-intersecting curves, while CDT is the robust one at the
# cost of speed.
#
# What that costs in practice: a container border comes in as
# EIGHT separate closed contours (four sides of 6 anchors, four corners of 12)
# that TOUCH along their joins, which is exactly the case Sweep Line can't
# resolve — `.dropdown / box_2 - Stroke` came out broken and switching that one
# object to Delaunay by hand fixed it. A simple ring like `.tag-base - Stroke`,
# two contours and no joins, survives either way.
#
# Why CDT everywhere rather than only where it breaks: there is no way to know
# in advance which outline the fast solver will choke on, the native curve route
# is not the performance path (GN has been the default since 0.33.0, and it
# fills through its own node), and text has been using CDT since 0.30.0 —
# those are half the objects on a screen and hold 97% of its anchors, so if
# Delaunay were expensive enough to matter it would have shown up there first.
def _set_fill(curve_data, rule: str, solver: str = 'CDT'):
    """Fill rule and solver on a curve datablock, if this Blender exposes them
    (5.x does; older builds ignore it)."""
    for attr, value in (("fill_solver", solver), ("fill_rule", rule)):
        try:
            setattr(curve_data, attr, value)
        except (AttributeError, TypeError):
            pass


def _fill_rule_of(style: Optional[Style]) -> str:
    """SVG fill-rule -> Blender's name. The SVG default is non-zero and Figma
    writes 'evenodd' only where it means it, so honouring the attribute
    reproduces the design instead of guessing."""
    rule = getattr(style, "fill_rule", "nonzero") if style is not None else "nonzero"
    # Blender's enum identifiers are EVEN_ODD / NONZERO (measured in 5.2; a
    # curve defaults to SWEEP_LINE + EVEN_ODD, a FONT to CDT + NONZERO).
    return 'EVEN_ODD' if str(rule).replace("-", "") == "evenodd" else 'NONZERO'


# How far the tessellated polyline may stray from the true bezier, in
# MILLIMETRES OF DESIGN. Multiplied by the port scale below, so it means the
# same thing however big the import is: a shape looks equally smooth whether
# 1 document unit lands as 1 mm or as 1 m.
#
# 0.002 mm holds up in a CLOSE-UP, which is what 0.05 didn't: at real size it
# was perfect, up close the outlines showed their angles. The reference
# threshold is a uniform resolution of 8 — imperceptible at 8, faintly visible
# at 7 — and the tolerance that gets the neediest spline of a representative
# text block to exactly 8 is 0.005 mm. 0.002 is a step past that, because
# Geometry Nodes can always resample DOWN and never up.
#
# It costs nothing, which holds true only since the
# redundant clip Booleans stopped being built: measured on the role-templates
# port, moving the null takes 26 ms at 0.05 and 28 ms at 0.002 (against 1640 ms
# and 2756 ms with every clip in place). The point count is the only real price:
# 58k tessellated points at 0.05, 229k at 0.002, against 1.26M for the flat
# resolution of 48 this replaced.
_RES_TOL_DESIGN_MM = 0.002

# Hard ceiling per bezier segment. NOT the panel's Resolution any more (that
# capped at 12 and silently starved the very splines that show their angles: at
# 0.002 mm, 126 splines of a representative screen asked for more than 12). It
# exists only as a runaway guard, and the number comes from measuring rather
# than taste: the most demanding spline across the heaviest measured screen
# asks for 60, and not one
# spline in any fixture asks past 64 — so the port comes out identical whether
# this is 64 or infinite.
_RES_MAX_PER_SEGMENT = 64

# The datablock's own resolution, which is what LIVE text uses: a FONT object
# has no splines to measure, so the per-spline pass can't reach it. Inert for
# curves (every spline carries its own value), which is why the panels stopped
# exposing it in 0.60.0 — it looked like a quality control and decided nothing.
_LIVE_TEXT_RESOLUTION = 12

# "Optimize resolution in small texts": the loose tolerance the
# whole port used before 0.57.0, applied to small type only, and only when asked.
#
# Why it is a toggle and not automatic: 7.75 mm of design is small on a screen
# and enormous in front of a camera, and only the user knows which one it is.
# Why it exists at all: a paragraph of outlined text is one object with hundreds
# of glyph outlines, and it is the one thing in a port that the fine tolerance
# makes expensive — an alert-details screen dragged at 1150 ms because a
# single 315-spline text block re-evaluates on every move (it sits under a
# "Text overflow" clip, and a clip is what ties geometry to a transform).
_RES_TOL_SMALL_TEXT_MM = 0.05

# What counts as small, in DOCUMENT units, measured per glyph (the median spline
# height of the object, so a comma is treated like the O beside it). 24 comes
# from measuring five real screens: the biggest glyph median is 8.86
# and the tallest single glyph 14.36, so this covers UI text and section
# headings while leaving display type on the fine tolerance.
_SMALL_TEXT_MAX_DOC = 24.0


def _segments_of(spline):
    """(P0, P1, P2, P3) per bezier segment, closing the loop when cyclic."""
    pts = list(getattr(spline, "bezier_points", []) or [])
    n = len(pts)
    if n < 2:
        return
    last = n if getattr(spline, "use_cyclic_u", False) else n - 1
    for i in range(last):
        a, b = pts[i], pts[(i + 1) % n]
        yield a.co, a.handle_right, b.handle_left, b.co


def _chord_deviation(p0, p1, p2, p3) -> float:
    """How far the two handles sit off the straight line between the anchors.

    This is the whole idea: a segment whose
    handles lie ON that line IS a straight line and needs exactly one point,
    however long it is. The textbook estimator — the second difference of the
    control polygon — gets that case wrong: measured on a real table row, a
    perfectly straight 1249 mm segment whose handles were unevenly spaced
    asked for 64 subdivisions, where this one asks for 1."""
    vx, vy, vz = p3[0] - p0[0], p3[1] - p0[1], p3[2] - p0[2]
    length = (vx * vx + vy * vy + vz * vz) ** 0.5
    if length < 1e-12:  # degenerate chord: fall back to raw handle distance
        return max(_dist(p1, p0), _dist(p2, p0))
    worst = 0.0
    for h in (p1, p2):
        wx, wy, wz = h[0] - p0[0], h[1] - p0[1], h[2] - p0[2]
        cx = wy * vz - wz * vy
        cy = wz * vx - wx * vz
        cz = wx * vy - wy * vx
        worst = max(worst, (cx * cx + cy * cy + cz * cz) ** 0.5 / length)
    return worst


def _dist(a, b) -> float:
    return sum((a[i] - b[i]) ** 2 for i in range(3)) ** 0.5


def spline_resolution(spline, tol: float, cap: int) -> int:
    """Points per segment so this spline stays within `tol` of its true
    curve. A cubic subdivided into n even parts strays at most 3d/(4n^2)
    from the real thing, with d the chord deviation, so n = sqrt(3d/4tol).
    Taken per SPLINE, which is what rescues type: a text object is one
    spline per glyph and each gets the density its own outline needs."""
    worst = 1
    for seg in _segments_of(spline):
        d = _chord_deviation(*seg)
        if d <= 0.0:
            continue  # straight: one point, whatever its length
        worst = max(worst, math.ceil(math.sqrt((3.0 * d) / (4.0 * tol))))
    return max(1, min(cap, worst))


def _median_spline_height(curve_data, unit_scale: float) -> Optional[float]:
    """Median height of the object's splines, in DOCUMENT units — a stand-in for
    the glyph size of outlined text. The median and not the object's bbox: the
    bbox of a multi-line paragraph is the whole block (93 mm in one measured screen)
    while its glyphs are 7.75 mm, so the bbox would call a paragraph big."""
    heights = []
    for spline in getattr(curve_data, "splines", None) or []:
        ys = [bp.co[1] for bp in getattr(spline, "bezier_points", []) or []]
        if len(ys) > 2:
            heights.append(max(ys) - min(ys))
    if not heights:
        return None
    heights.sort()
    return heights[len(heights) // 2] / (unit_scale or 1.0)


def is_small_text(curve_data, settings, text_em=None,
                  unit_scale: float = 0.001) -> bool:
    """Does this object get the "small text" treatment?

    It lives here rather than inside `set_adaptive_resolution` because two places
    ask for it: the per-spline tolerance and the bevel's segments
    (`gn._GN_IN_BEVEL_SEGMENTS`). Both are resolution of the same shape, so they
    have to give the same answer or the toggle would do half a job.
    """
    if text_em is None or not getattr(settings, "optimize_small_text", False):
        return False
    glyph = _median_spline_height(curve_data, unit_scale)
    return glyph is not None and glyph <= _SMALL_TEXT_MAX_DOC


def set_adaptive_resolution(curve_data, settings, text_em=None,
                            unit_scale: float = 0.001) -> None:
    """Give every spline the resolution its own shape asks for, instead of
    one number for the whole port.

    The panel's Resolution is NOT the ceiling any more: a number
    chosen for a whole port was cutting off exactly the wide smooth arcs that
    need the most points, which is where the angles were showing. What decides
    is the tolerance, and the only ceiling is the internal runaway guard. The
    panel value still sets the datablock's own resolution, which is what live
    text uses — a FONT object has no splines to measure — and what a user gets
    if they reach in and set it by hand.

    Live text has no splines to walk; it keeps the flat value."""
    splines = getattr(curve_data, "splines", None)
    if not splines:
        return
    # Adaptive resolution: the segments carry the density
    # themselves now, subdivided per segment in build.curves, so the spline's
    # own number drops to a low constant. Text keeps the per-spline estimate
    # below — a glyph is curved everywhere, so there is no imbalance to fix.
    if text_em is None and getattr(settings, "adaptive_resolution", True):
        for spline in splines:
            try:
                spline.resolution_u = subdivision.BASE_RESOLUTION
            except (AttributeError, TypeError):
                pass
        return
    cap = _RES_MAX_PER_SEGMENT
    tol_mm = _RES_TOL_DESIGN_MM
    if is_small_text(curve_data, settings, text_em, unit_scale):
        tol_mm = _RES_TOL_SMALL_TEXT_MM
    tol = tol_mm * float(getattr(settings, "scale", 0.001) or 0.001)
    if tol <= 0.0:
        return
    for spline in splines:
        try:
            spline.resolution_u = spline_resolution(spline, tol, cap)
        except (AttributeError, TypeError):
            return


def apply_geometry(curve_data, settings, style: Optional[Style], unit_scale: float,
                   text_em: Optional[float] = None, is_border: bool = False):
    """Single entry point for turning a flat curve into a volume — ON
    PURPOSE. Everything that decides HOW a shape gets its extrude/bevel
    lives here, so the "Use Geometry Nodes" toggle only had to change this
    one function; nothing else in the builder needed to know which method
    is active.

    text_em: em size in Blender units when the data is text (live FONT or
    freshly converted outlines). Its bevel cap is tighter than a shape's,
    because stems are ~10% of the em.

    Returns the bevel this object was actually GRANTED, in Blender units.
    The panel's number is a ceiling and only this function (or its GN twin,
    build.gn._apply_gn_modifier) knows what came out of it, so everything
    downstream that needs "the bevel" has to read it from here instead of
    from the settings: the z stacking, the clip solid's height and the
    redundant-clip margin all used to read the request and blew up when it
    was far above what any shape could hold (0.71.0). GN mode returns 0.0 —
    there the number is written into the modifier, not the curve."""
    curve_data.resolution_u = _LIVE_TEXT_RESOLUTION
    # ...and then each spline gets the density its own outline needs, with
    # that number as the ceiling.
    set_adaptive_resolution(curve_data, settings, text_em=text_em,
                            unit_scale=unit_scale)
    has_fill = style is None or style.fill is not None or style.fill_gradient

    if getattr(settings, "use_geometry_nodes", False):
        # GN mode (0.20.0): the curve is delivered CLEAN — dimensions
        # 3D (perimeter only: a 2D curve enters the node group pre-filled,
        # as a mesh) and every native geometry setting at zero. The actual
        # volume comes from the "GN 2D-to-3D" modifier the builder attaches
        # per object (see build.gn). No bevel compensation here: the
        # group's Mesh Bevel cuts inward, silhouette and height hold by
        # construction.
        #
        # Strokes go through the group too now (its stroke branch sweeps them,
        # driven by the Stroke width input). They must arrive as a RAW curve,
        # never pre-swept: a native bevel_object would hand the group a
        # finished mesh (the "stroke detected as mesh" bug), so the
        # builder skips the native sweep in GN mode.
        try:
            curve_data.dimensions = '3D'
        except AttributeError:
            pass
        curve_data.extrude = 0.0
        curve_data.bevel_depth = 0.0
        curve_data.offset = 0.0
        return 0.0

    curve_data.dimensions = '2D'
    if has_fill:
        curve_data.fill_mode = 'BOTH'
        if text_em is not None:
            _fill_like_text(curve_data)
        else:
            _set_fill(curve_data, _fill_rule_of(style))
        bevel, _miter = _capped_bevel(curve_data, settings, text_em, unit_scale)
        # No bevel compensation here. Until
        # 0.32.0 the outline was shrunk by the bevel radius (curve offset) so
        # the silhouette matched the flat design. Blender's curve offset moves
        # every point along its normal WITHOUT mitering the corners, so on any
        # sharp corner the two displaced edges cross and leave spikes: a clean
        # 20x10 mm rectangle at resolution 48 with a 0.02 mm bevel came out
        # with 120 folded edges. No safe cap exists, because the threshold
        # depends on the resolution the user sets. Full measurements in
        # exploracion-bevel.md, section 1.
        #
        # The trade: shapes now grow by the bevel radius per side, tenths of a
        # millimetre with the current caps. The exact silhouette comes from
        # Geometry Nodes mode (default since 0.33.0), where Mesh Bevel cuts
        # inward and there is nothing to compensate.
        curve_data.extrude = max(
            settings.extrude_depth + border_lift(settings, is_border) - bevel, 0.0)
        curve_data.bevel_depth = bevel
        curve_data.offset = 0.0
        return bevel
    else:
        # Stroke-only path: fill_mode NONE; the actual geometry (a flat
        # ribbon: stroke width wide, 2 x extrude tall, corners rounded by
        # the bevel setting) comes from a rectangular profile attached as
        # bevel_object by the builder — the old round-tube approach let the
        # stroke width dictate the whole volume and poked out of the front
        # and back faces (also reproduced in Figma).
        curve_data.fill_mode = 'NONE'
        # A straight line keeping Figma's native density (when
        # this was a special case for stroke-only paths) is now just what
        # the adaptive resolution above says: no chord deviation, one point.
        try:
            curve_data.use_fill_caps = True
        except AttributeError:
            pass
        # Nothing granted: a swept stroke's rounding is the corner radius of
        # its own profile, inscribed in the section (_profile_fillet_radius),
        # so it grows neither the silhouette nor the height. Nobody has to
        # clear it.
        return 0.0
