"""Curve objects: plain filled/stroked paths, the rectangular sweep profile
used for strokes (replacing the old round-tube approach), and the per-
object Geometry Nodes wiring for filled shapes.

_CurvesMixin is composed into _Builder (see build.structure). Its methods
rely on the builder's shared state: self.settings, self.scale, self.tp(),
self.stats, self.root_col, self._link(), self._material_for_style() (from
_MaterialsMixin) and self._apply_object_geometry() below.
"""

from __future__ import annotations

import math
from dataclasses import replace as dc_replace
from typing import Optional

import bpy

from ..svg_parser import (
    GroupNode, ImageNode, PathNode, Style, SubPath, TextNode,
    extend_stroke_caps, glyph_groups, inset_subpaths_edges, offset_subpaths,
    clip_rounded_rects, clip_subpaths_exact, rect_inside_subpaths, ring_subpaths,
    stroke_ribbon_bbox, subpath_outside_clip, subpaths_inside_clip,
)
from .clip import (
    _GN_CLIP_MOD_NAME, _clip_input_identifier, _ensure_gn_clip_group,
    clip_solid_half_height, clip_solid_mesh,
)
from . import subdivision
from .geometry import (
    CLIP_COPLANAR_INSET, _all_splines_cyclic, _capped_bevel, _fill_rule_of,
    apply_geometry, border_lift, granted_bevel, is_small_text,
    note_granted_bevel, scale_inward,
)
from .gn import (
    _GN_BEVEL_INPUT_SCALE, _GN_BEVEL_SEGMENTS, _GN_BEVEL_SEGMENTS_LOW,
    _GN_CAPS_NONE, _GN_CAPS_TYPE_ID, _GN_CENTERED,
    _GN_FILL_RULE_ID, _GN_IN_BEVEL, _GN_IN_BEVEL_SEGMENTS,
    _GN_IN_CAPS_TYPE, _GN_IN_EXTRUDE, _GN_IN_FILL_RULE,
    _GN_IN_MATERIAL, _GN_IN_STROKE_BEVEL, _GN_IN_STROKE_DEPTH,
    _GN_IN_LIMIT_BEVEL, _GN_IN_MITER, _GN_IN_SMOOTH_ANGLE,
    _GN_IN_STROKE_PROFILE, _GN_IN_STROKE_WIDTH, _GN_IN_SUBDIVISION,
    _GN_IN_TYPE, _GN_INPUT_SCALE, _GN_MOD_NAME, _GN_PROFILE_SQUARE,
    _GN_SMOOTH_ANGLE, _GN_SMOOTH_ANGLE_LOW,
    _GN_SUBDIVISION_OFF, _GN_TYPE_SOLID, _GN_TYPE_STROKE, _ensure_gn_group,
    _mod_input_set,
)
from .naming import _is_invisible, _subpaths_bbox

_KAPPA = 0.5522847498307936  # circle-from-beziers constant

# Safety margin, in DOCUMENT units, before declaring that a clip cuts nothing.
# Half a design pixel: under any feature a designer draws, and well over the
# six decimals Figma writes. The sampled outline errs INTO the shape, so that
# error needs no covering either.
_CLIP_SKIP_MARGIN = 0.5

# How far outside the clip a point of the OUTLINE may sit and still count as
# inside (document units), for the shape test that the box test can't answer.
# It only has to cover the error of comparing two sampled curves, which is
# thousandths at UI radii; a designer's own feature is never this small, and
# what it costs when it's wrong is that much overhang left uncut. Measured
# reference: the nav panel that started this sat 0.001 out, a square corner
# against a radius of 16 sits 6.63 out.
_CLIP_FIT_TOL = 0.05

# What a border is called in the outliner. Both say "Stroke", because that's
# the noun that anchors what the object IS: "Outline" on its own is ambiguous
# (a rectangle can be an outline too). The qualifier goes after it: a
# plain Stroke is still a curve you can edit as a line and enters the node
# group by its Stroke branch with stroke settings, while "-outlined" is
# already a filled ring and enters as Solid.
_BORDER_SWEPT = "Stroke"
_BORDER_OUTLINED = "Stroke -outlined"
# What separates the thing from its role: "Card - Fill", not "Card Fill". Same separator the per-screen null already uses ("driver - Card").
_ROLE_SEP = " - "


def _profile_fillet_radius(bevel: float, width: float, height: float) -> float:
    """How much the stroke's section can be rounded: the panel's bevel, never
    past half the section's shorter side. Both modes round the stroke alike
    from here — native builds the profile curve with this radius, GN feeds it
    to the group's Fillet Curve ("Stroke Bevel"), which past that point stops
    saturating and starts GROWING the section instead (measured)."""
    limit = width / 2.0
    if height > 0:
        limit = min(limit, height / 2.0)
    return min(max(bevel, 0.0), limit)


def _subpaths_span(subpaths) -> float:
    """The longer side of these subpaths' anchor bbox, in document units."""
    xs = [a.co[0] for sp in subpaths or [] for a in sp.anchors]
    ys = [a.co[1] for sp in subpaths or [] for a in sp.anchors]
    if not xs:
        return 0.0
    return max(max(xs) - min(xs), max(ys) - min(ys))


def _obj_xy_bbox(obj):
    """XY bounds of the object's own geometry data (Blender coords, taken
    before the origin is moved, so object location is still 0 in XY). None for
    anything that can't be the frame's own paint (text/empties)."""
    xs, ys = [], []
    if obj.type == 'CURVE':
        for sp in obj.data.splines:
            for bp in sp.bezier_points:
                xs.append(bp.co[0])
                ys.append(bp.co[1])
    elif obj.type == 'MESH':
        for v in obj.data.vertices:
            co = getattr(v, "co", v)
            xs.append(co[0])
            ys.append(co[1])
    else:
        return None
    if not xs:
        return None
    return (min(xs), min(ys), max(xs), max(ys))


def _bbox_close(a, b, tol):
    return all(abs(a[i] - b[i]) <= tol for i in range(4))


def _merged_bbox(group):
    """Document-space box of every path a merged group collapses into, which
    is the box the single resulting object will occupy."""
    boxes = []

    def walk(g):
        for child in getattr(g, "children", []) or []:
            subs = getattr(child, "subpaths", None)
            if subs:
                bb = _subpaths_bbox(subs)
                if bb:
                    boxes.append(bb)
            if isinstance(child, GroupNode):
                walk(child)

    walk(group)
    if not boxes:
        return None
    return (min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes))


def _profile_rounded_rect(curve_data, w: float, h: float, r: float):
    """One cyclic bezier spline: rectangle w x h centered at the origin with
    corner radius r. Used as the sweep profile (bevel_object) for strokes:
    X = stroke width in the design plane, Y = extrusion height. h == 0
    degenerates to a straight segment (flat ribbon for flat imports)."""
    hw, hh = w / 2.0, h / 2.0
    spline = curve_data.splines.new('BEZIER')
    if hh <= 0.0:
        spline.bezier_points.add(1)
        for bp, x in zip(spline.bezier_points, (-hw, hw)):
            bp.co = (x, 0.0, 0.0)
            bp.handle_left_type = 'FREE'
            bp.handle_right_type = 'FREE'
            bp.handle_left = (x, 0.0, 0.0)
            bp.handle_right = (x, 0.0, 0.0)
        return spline
    r = min(max(r, 0.0), hw, hh)
    k = _KAPPA * r
    if r <= 1e-12:
        pts = [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)]
        handles = [(p, p) for p in pts]  # handles at the anchor = straight
    else:
        # 8 anchors counter-clockwise, two per corner, kappa arc handles
        pts = [
            (hw - r, -hh), (hw, -hh + r), (hw, hh - r), (hw - r, hh),
            (-hw + r, hh), (-hw, hh - r), (-hw, -hh + r), (-hw + r, -hh),
        ]
        handles = [
            (pts[0], (hw - r + k, -hh)),
            ((hw, -hh + r - k), pts[1]),
            (pts[2], (hw, hh - r + k)),
            ((hw - r + k, hh), pts[3]),
            (pts[4], (-hw + r - k, hh)),
            ((-hw, hh - r + k), pts[5]),
            (pts[6], (-hw, -hh + r - k)),
            ((-hw + r - k, -hh), pts[7]),
        ]
    spline.bezier_points.add(len(pts) - 1)
    for bp, p, (hl, hr) in zip(spline.bezier_points, pts, handles):
        bp.co = (p[0], p[1], 0.0)
        bp.handle_left_type = 'FREE'
        bp.handle_right_type = 'FREE'
        bp.handle_left = (hl[0], hl[1], 0.0)
        bp.handle_right = (hr[0], hr[1], 0.0)
    spline.use_cyclic_u = True
    return spline


def _handle_on_chord(p0, p1, h, tol: float) -> bool:
    """Does handle `h` lie on the straight line from p0 to p1, between them?"""
    vx, vy = p1[0] - p0[0], p1[1] - p0[1]
    length = math.hypot(vx, vy)
    if length <= tol:
        return True
    if abs((h[0] - p0[0]) * vy - (h[1] - p0[1]) * vx) / length > tol:
        return False
    t = ((h[0] - p0[0]) * vx + (h[1] - p0[1]) * vy) / (length * length)
    return -1e-6 <= t <= 1.0 + 1e-6


def _mark_straight_segments(spline, closed: bool, placed):
    """Tell Blender which segments are straight lines, by handle TYPE.

    Blender only skips tessellation on a segment when BOTH of its handles are
    of type VECTOR. Writing them as FREE with the handle sitting on its own
    anchor looks straight and IS straight, but the evaluator still splits the
    segment into `resolution_u` points, and with zero-length handles it splits
    it UNEVENLY: 15.6% / 34.4% / 34.4% / 15.6% of the chord.

    Those extra collinear points are invisible until something bevels a sharp
    corner, and then they decide the answer. Measured on a real 4-point star: the first redundant point sits 6.5 mm from the tip while the
    real corner is 42 mm away, and the mesh self-intersects from 3 mm of bevel.
    Marking the straight runs takes the same star from 2 mm to 17 mm and drops
    its polyline from 32 points to 8.

    Same reason an L-shaped glyph folded at the ENDS of its arms rather than
    at its concave corner, and very likely the reason a straight wall appeared
    to hold a third of what a curve holds (_STRAIGHT_NECK_FRACTION).

    `placed` is the (anchor, left handle, right handle) triples as they were
    written, in the caller's double precision. Until 0.77.11 this read them back
    off the bezier points instead, which meant deciding on values already
    rounded to Blender's float32 while the test's tolerance is 1e-7 relative,
    the same order as that rounding. Two measurements closed that worry (phase 3
    of the audit, both written up there). Offline, across 173,104 handles from
    three real screens, the margin to the threshold is either exactly 0 or above
    1.8e-4, with NOTHING in between: Figma writes a straight run with the handle
    EQUAL to its anchor, so the cross product is identically zero and collinearity
    by identity survives any rounding. And on a real port, of the 27,331
    segments of a real port, the 7,742 that were straight at the source were
    already all 7,742 marked. Only approximate collinearity would be at risk, and
    the corpus has not one case of it.
    """
    pts = spline.bezier_points
    n = len(pts)
    if n < 2:
        return
    last = n if closed else n - 1
    straight = []
    for i in range(last):
        p0, _, h0 = placed[i]
        p1, h1, _ = placed[(i + 1) % n]
        tol = max(1e-9, 1e-7 * math.hypot(p1[0] - p0[0], p1[1] - p0[1]))
        if (_handle_on_chord(p0, p1, h0, tol)
                and _handle_on_chord(p0, p1, h1, tol)):
            straight.append(i)
    # Written only after every position is in place: setting a handle to VECTOR
    # makes Blender recompute it from its neighbour, so it has to see the final
    # anchors.
    for i in straight:
        pts[i].handle_right_type = 'VECTOR'
        pts[(i + 1) % n].handle_left_type = 'VECTOR'


def _add_spline(curve_data, subpath: SubPath, tp):
    spline = curve_data.splines.new('BEZIER')
    spline.bezier_points.add(len(subpath.anchors) - 1)
    placed = []
    for bp, a in zip(spline.bezier_points, subpath.anchors):
        x, y = tp(a.co)
        bp.co = (x, y, 0.0)
        lx, ly = tp(a.handle_l)
        rx, ry = tp(a.handle_r)
        bp.handle_left_type = 'FREE'
        bp.handle_right_type = 'FREE'
        bp.handle_left = (lx, ly, 0.0)
        bp.handle_right = (rx, ry, 0.0)
        placed.append(((x, y), (lx, ly), (rx, ry)))
    spline.use_cyclic_u = subpath.closed
    _mark_straight_segments(spline, subpath.closed, placed)
    return spline


class _CurvesMixin:
    """Composed into _Builder. See module docstring for the shared state
    this assumes from the base class."""

    def _note_gn_input_failures(self, failed) -> None:
        """One warning per socket that could not be written, not one per object.

        A screen is hundreds of objects and every one of them would fail for the
        same reason, so the warning is emitted the first time each socket shows
        up and then goes quiet. The name and the identifier are inside it because
        that is what you need in order to open `gn_interface.json` and see what
        moved."""
        if not failed:
            return
        seen = getattr(self, "_gn_input_failures", None)
        if seen is None:
            seen = self._gn_input_failures = set()
        for label in failed:
            if label in seen:
                continue
            seen.add(label)
            self.stats.warnings.append(
                f"Geometry Nodes: couldn't write the input {label} — that "
                "part of the design came in with the node group's default. "
                "The add-on's asset may be out of sync."
            )

    def _adaptive(self, subpaths, text_em=None):
        """Put the control points where the shape needs them.

        Blender's tessellation density is per SPLINE, so one tight curve
        subdivides every straight side beside it — and those extra points,
        spaced closer than the bevel, are what the Mesh Bevel folds. Splitting
        the bezier per segment gives the density back to whoever asked for it
        and leaves the straight runs alone. It is exact: the curve does not
        move, only its control points.

        TEXT is out of it (a glyph is curved everywhere, so there is nothing to
        rebalance and it would only multiply anchors), and so is the shape when
        the user asks for the points as the design drew them.
        """
        if text_em is not None:
            return subpaths
        if not getattr(self.settings, "adaptive_resolution", True):
            return subpaths
        return subdivision.subdivide(subpaths)

    # -- Geometry Nodes mode (0.20.0) ---------------------------------------

    def _gn_attach(self, obj, ng):
        """The 'GN 2D-to-3D' modifier on this object, created if it isn't there.

        Looked up by name first because this runs a second time after a text
        convert, and that pass has to UPDATE the modifier instead of stacking
        another one on top.
        """
        mod = None
        get_mod = getattr(obj.modifiers, "get", None)
        if get_mod:
            mod = get_mod(_GN_MOD_NAME)
        if mod is None:
            mod = obj.modifiers.new(_GN_MOD_NAME, 'NODES')
        if mod is None:
            return None
        mod.node_group = ng
        return mod

    def _gn_stroke_width(self, style):
        """The Stroke width input, which is also the branch switch: >0 sweeps.

        Only a stroke with NOTHING behind it sweeps. A shape with both fill and
        stroke arrives already split in two objects (build_path), so by the time
        it gets here each half is one thing or the other. The value is the
        design's, uncapped, unlike the bevel: a stroke's thickness IS the design.
        """
        if (style is not None and getattr(style, "stroke", None) is not None
                and getattr(style, "stroke_width", 0.0) > 0.0
                and style.fill is None and not style.fill_gradient):
            return style.stroke_width * self.scale
        return 0.0

    def _gn_write_stroke(self, write, obj, style, stroke_w, extrude_total):
        """The sweep branch's inputs. Only reached when the object is a stroke."""
        # Cap from the design's stroke-linecap (butt/round/square), written by
        # enum identifier.
        cap = getattr(style, "stroke_linecap", "butt")
        cap_id = _GN_CAPS_TYPE_ID.get(cap, _GN_CAPS_TYPE_ID["butt"])
        if _all_splines_cyclic(obj.data):
            # Closed: no ends to cap, and the Square branch would deform the
            # loop at its seam (see _GN_CAPS_NONE).
            cap_id = _GN_CAPS_NONE
        write(_GN_IN_CAPS_TYPE, cap_id, "Caps Type")
        # Square section as tall as the extrusion, so a stroke stands at the
        # same height as the fills next to it. Extrude never enters the Stroke
        # branch inside the group (that would keep the whole Solid panel on
        # screen under Type = Stroke): the addon writes the same total height
        # into both inputs.
        write(_GN_IN_STROKE_PROFILE, _GN_PROFILE_SQUARE, "Stroke")
        write(_GN_IN_STROKE_DEPTH, extrude_total, "Stroke depth")
        write(
            _GN_IN_STROKE_BEVEL,
            _profile_fillet_radius(self.settings.bevel_depth, stroke_w,
                                   extrude_total) * _GN_BEVEL_INPUT_SCALE,
            "Stroke Bevel",
        )

    def _gn_write_shape(self, write, obj, style, text_em, miter):
        """The inputs that depend on what the shape IS, not on how it's built."""
        # Never subdivide imported artwork: the asset ships Subdivision On.
        write(_GN_IN_SUBDIVISION, _GN_SUBDIVISION_OFF, "Subdivision")
        # The miter comes from `_capped_bevel`, which has already worked it out
        # because the cap depends on it. Asking again here meant walking the
        # outline a second time on every shape with a bevel. And with a bevel of
        # 0 it is not computed anywhere: Miter is an input of the Mesh Bevel, so
        # the answer changes nothing and `False` is the asset's default. That is
        # half the objects on a screen, all the text with Text Bevel at 0, and
        # precisely the ones with the most outline.
        write(_GN_IN_MITER, miter, "Miter")
        # The round's segments are resolution just as much as the per-spline
        # tolerance, so the same toggle moves them and by the same criterion:
        # small text only. It is ALWAYS written, the normal
        # value included, so that the bevel's resolution stops living in an
        # invisible default inside the asset.
        small = is_small_text(obj.data, self.settings, text_em, self.scale)
        write(_GN_IN_BEVEL_SEGMENTS,
              _GN_BEVEL_SEGMENTS_LOW if small else _GN_BEVEL_SEGMENTS,
              "Bevel Segments")
        # Goes with the line above: at 3 segments each one turns exactly the
        # group's own smoothing angle, and the rim came out toothed.
        write(_GN_IN_SMOOTH_ANGLE,
              _GN_SMOOTH_ANGLE_LOW if small else _GN_SMOOTH_ANGLE,
              "Smooth Angle")
        # The live limit, always on: whatever the user does to Bevel or to the
        # curve afterwards, the group stops where the shape does.
        write(_GN_IN_LIMIT_BEVEL, True, "Limit Bevel")
        # Fill rule from the design (SVG says it per path; Figma writes
        # "evenodd" only where it means it). Text keeps non-zero, the rule
        # fonts are drawn for — same as the native route's _fill_like_text.
        rule = 'NONZERO' if text_em is not None else _fill_rule_of(style)
        write(_GN_IN_FILL_RULE, _GN_FILL_RULE_ID[rule], "Fill Rule")

    def _apply_gn_modifier(self, obj, style=None, text_em=None, is_border=False):
        """Attach the 'GN 2D-to-3D' modifier to a curve object. Inputs by
        socket identifier, values already capped in Python (the group's Mesh
        Bevel has no clamp-overlap: an uncapped bevel explodes dense
        contours). Material is fed into the group's input; the group sets it internally via Set Material. Stroke-only objects
        drive the Stroke width input (>0), which flips the group into its
        sweep branch; fills leave it at 0 and stay solid.

        Returns the bevel the object was GRANTED (Blender units), or None if
        the group couldn't be attached — same contract as apply_geometry, and
        for the same reason: the panel's number is a ceiling and only this
        function knows what came out of it."""
        ng = _ensure_gn_group(self.stats)
        if ng is None:
            return None
        mod = self._gn_attach(obj, ng)
        if mod is None:
            return None
        bevel, miter = _capped_bevel(obj.data, self.settings, text_em,
                                     self.scale)
        # The cap never touches the extrude. Mesh Bevel cuts
        # inward, so total height and silhouette hold by construction —
        # this is why GN is the default mode. Extrude input = TOTAL height
        # (measured live), hence the 2x.
        # A border grows out of what it wraps instead of sitting above it
        # (see geometry.border_lift): the object was raised by the same half
        # in _make_curve_obj, so its back face stays flush with the solid.
        extrude_total = 2.0 * max(
            self.settings.extrude_depth + border_lift(self.settings, is_border),
            0.0) * _GN_INPUT_SCALE

        # Every write goes through here and is recorded if it fails. Only the
        # results of Extrude and Bevel used to be looked at, so an identifier
        # that stopped existing was eaten by `_mod_input_set`'s except and the
        # object came out with the asset's DEFAULT without a word: a stroke built
        # as a solid if Type fails, every corner in the design rounded if
        # Subdivision fails. It is the failure that has already bitten twice
        # (0.42.1 and 0.43.0) and both times it was found by looking at the
        # viewport.
        failed = []

        def write(socket, value, label):
            if not _mod_input_set(mod, socket, value):
                failed.append(f"{label} ({socket})")
                return False
            return True

        ok = write(_GN_IN_EXTRUDE, extrude_total, "Extrude")
        ok = write(_GN_IN_BEVEL, bevel * _GN_BEVEL_INPUT_SCALE, "Bevel") and ok
        stroke_w = self._gn_stroke_width(style)
        write(_GN_IN_TYPE,
              _GN_TYPE_STROKE if stroke_w > 0.0 else _GN_TYPE_SOLID, "Type")
        write(_GN_IN_STROKE_WIDTH, stroke_w, "Stroke width")
        if stroke_w > 0.0:
            self._gn_write_stroke(write, obj, style, stroke_w, extrude_total)
        self._gn_write_shape(write, obj, style, text_em, miter)
        if not ok:
            obj.modifiers.remove(mod)
            self.stats.warnings.append(
                "Couldn't drive the Geometry Nodes modifier inputs on this "
                "Blender version — imported with native curve geometry."
            )
            return None
        mats = getattr(obj.data, "materials", None)
        if mats and len(mats) and mats[0] is not None:
            write(_GN_IN_MATERIAL, mats[0], "Material")
        # Extrude and Bevel are the two without which the object comes out
        # plainly wrong, so they still decide whether the modifier is removed.
        # The rest do not bring the import down, but they are reported: without
        # this, the difference between "the asset changed a socket" and "it has
        # always been like that" cannot be seen from Blender.
        self._note_gn_input_failures(failed)
        if not _GN_CENTERED:
            # The group grows upwards from the curve plane; everything else
            # (native curves, stroke bands, image planes) is centred on it.
            # Drop the object half the height so all methods line up — that
            # half-height step was exactly what made borders float against
            # the rest.
            obj.location.z -= max(self.settings.extrude_depth, 0.0)
        return bevel

    def _apply_object_geometry(self, obj, style, text_em=None, is_border=False):
        """GN-mode per-object step, called after the object exists and has its
        material. Fills and strokes both go through the group now — strokes via
        its stroke branch, driven by the Stroke width input. If the asset can't
        be loaded, fall back to native curve geometry so the import never comes
        out flat (and the stroke still gets its swept profile).

        Returns the bevel granted here, or None when GN mode is off and the
        native pass (apply_geometry) already reported it."""
        if not getattr(self.settings, "use_geometry_nodes", False):
            return None
        granted = self._apply_gn_modifier(obj, style, text_em=text_em,
                                          is_border=is_border)
        if granted is None:
            from ..payload import SettingsOverlay
            granted = apply_geometry(
                obj.data, SettingsOverlay(self.settings, {"use_geometry_nodes": False}),
                style, self.scale, text_em=text_em, is_border=is_border,
            )
            self._native_stroke_sweep(obj.data, style, is_border=is_border)
        return granted

    # -- clip contours --------------------------------------------------------

    def _make_clip_solid(self, group: GroupNode):
        """Build the clip as a closed SOLID mesh (rounded rect filled +
        extruded tall). It is the operand of the GN Clip Boolean, not baked
        into anything. Lives hidden in a 'Masks' subcollection; kept
        evaluable (eye-hidden, not disabled) so the Boolean still sees it."""
        # Height: the clip's own longer side is the floor (so the user can pull
        # content forward in Z without it vanishing), and run() refits every
        # solid at the end once the port's real z reach exists
        # (_fit_mask_heights). Sizing it from the extrude and leaving it there
        # is the bug that mangled the content on the highest stacking levels;
        # see clip.clip_solid_half_height.
        span = _subpaths_span(group.clip_subpaths) * self.scale
        half = clip_solid_half_height(abs(self.settings.extrude_depth), span)
        me = clip_solid_mesh(f"Clip - {group.name}", group.clip_subpaths,
                             self.tp, half_height=half)
        if me is None:
            return None
        # Half a coplanar offset inwards in XY (the height is left alone). When a
        # shape OVERFLOWS the clip, its wall is not its outline but the boolean's
        # cut face, which lands on the mask's plane; over the border of a
        # full-bleed frame that coincides with the background's wall, and the
        # background is exempt from its own clip. See geometry.CLIP_COPLANAR_INSET.
        scale_inward([(v, "co") for v in me.vertices], (True, True),
                     CLIP_COPLANAR_INSET)
        obj = bpy.data.objects.new(me.name, me)
        obj["ai2b"] = True
        # The clip solid is only turned off for RENDER at the object level; it
        # stays selectable and visible in the viewport, so when
        # the Masks collection is switched back on the clips are there to grab
        # and move. The whole group is hidden by EXCLUDING the Masks collection
        # from the view layer (done once at the end of run) — and that does NOT
        # break the Boolean: GN reads the clip's data even excluded (verified
        # live). One click on the collection brings them all back.
        obj.hide_render = True
        if self._masks_col is None:
            self._masks_col = bpy.data.collections.new("Masks")
            self.root_col.children.link(self._masks_col)
            try:
                self._masks_col.hide_render = True
            except AttributeError:
                pass
        self._masks_col.objects.link(obj)
        # Kept on the object so the end-of-build refit can reuse it without
        # walking the document again. The shape goes with it because the refit
        # may have to REBUILD the solid: in native mode the mask grows by the
        # container's bevel, and that number does not exist yet.
        obj["ai2b_clip_span"] = span
        self._mask_shapes[obj] = group.clip_subpaths
        self.mask_objects.append(obj)
        return obj

    def _clip_cuts_nothing(self, footprint, clip_subpaths, shape=None) -> bool:
        """True when this object is so far inside the clip that the Boolean
        would return it untouched — so it doesn't get one.

        On a real screen this is the common case, not the exception: 191 of the
        205 clip modifiers on a real role-templates screen cut nothing, and
        dropping them took moving the port from 1553 ms to 535 ms with an
        identical result (measured). The Boolean also multiplies the
        cost of resolution, so this is what pays for close-up quality.

        `footprint` is the box the FINISHED object will occupy in document
        units (_generated_box: a stroke's ribbon, not its centre line).

        The question is the DESIGN's outline against the clip, and the bevel's
        growth is deliberately not part of it (0.77.16). In native mode a curve
        bevels outward, so a shape sitting on the container's edge does end up
        that radius past it — but so does the container's own paint, which is
        exempt from its own clip (R4), so the two grow together and the port's
        silhouette is the one accepted for the whole mode. Demanding
        the radius as clearance instead made a Boolean out of everything that
        reaches an edge: on the four screens of a real port, 20 modifiers with
        GN off and none with it on, and every one of the 20 landed on a shape
        `bake_clips` had ALREADY cut to that same edge — so the mask cut it
        again, and that second cut is the unbevelled faceted bite the 2D cut
        exists to remove (measured)."""
        if not clip_subpaths:
            return False
        if footprint is not None:
            pad = _CLIP_SKIP_MARGIN  # a hair, for sampling/float noise
            x0, y0, x1, y1 = footprint
            if rect_inside_subpaths((x0 - pad, y0 - pad, x1 + pad, y1 + pad),
                                    clip_subpaths):
                return True
        # The box said no, which on a rounded container it always does for
        # anything that bleeds to an edge: a rounded shape's box has square
        # corners. Ask the OUTLINE (a nav panel measured 0.001 units outside, and
        # that micron was buying it a Boolean whose cut has no bevel).
        if shape is None:
            return False
        return subpaths_inside_clip(shape, clip_subpaths, tol=_CLIP_FIT_TOL)

    def cull_overflow(self, subpaths, is_text: bool):
        """Drop the subpaths a clip hides entirely, and say whether a live
        Boolean is still needed. Returns (kept, needs_clip); kept is None when
        nothing at all survives, so the object shouldn't be built.

        This is "Keep overflow" off, and the rule is simple: never cut a glyph in
        half, just don't create the ones that are wholly hidden. It works
        because a clip edge lands in the leading between two lines of type — on
        a real alert-details screen, 157 of a paragraph's 315 glyphs are wholly
        outside and NOT ONE straddles.

        Where something does straddle, text keeps the whole glyph and loses its
        Boolean (the overhang is one glyph, 8-11 mm on a 1082 mm screen: nobody
        sees it, and it takes that screen from 243 ms to 15 ms). A shape that
        isn't text keeps its Boolean, because the one that straddles there is a
        panel background hanging 1126 mm past the frame — that you would see."""
        stack = getattr(self, "_clip_stack", None)
        if not stack or getattr(self.settings, "keep_overflow", True):
            return subpaths, True
        clips = [subs for _, _, _, subs in stack if subs]
        if not clips:
            return subpaths, True
        # One box per OBJECT before looking spline by spline. If the whole shape
        # fits inside all of its clips there is nothing to drop and nothing
        # crossing the edge, and that is the answer for almost everything on a
        # screen.
        #
        # It is exact, not an approximation: the union's box contains each
        # spline's box, so if the union is inside then every spline is, and the
        # long loop would decide exactly this with far more work. And that work
        # was genuinely expensive — `subpath_outside_clip` samples the subpath
        # into a polygon BEFORE deciding anything and re-samples the clip's shape
        # on every call, so in a paragraph of 315 glyphs the clip was sampled 315
        # times (audit phase 2: 2,884 questions to drop 12 splines, 28% of the
        # port).
        obj_box = _subpaths_bbox(subpaths or [])
        if obj_box is not None and all(
                rect_inside_subpaths(obj_box, c) for c in clips):
            return subpaths, False
        kept, straddles = [], False
        for sp in subpaths or []:
            if any(subpath_outside_clip(sp, c) for c in clips):
                continue
            kept.append(sp)
            if not straddles:
                straddles = not all(rect_inside_subpaths(_subpaths_bbox([sp]), c)
                                    for c in clips)
        dropped = len(subpaths or []) - len(kept)
        if dropped:
            self.stats.overflow_dropped += dropped
        if not kept:
            return None, False
        return kept, straddles and not is_text

    def _is_frame_own_paint(self, subpaths, clip_subpaths) -> bool:
        """The frame's own background or border, which its own clip must never
        eat (R4). Same geometric test as the one in _apply_clip_modifiers, in
        document units, because this one runs before the object exists."""
        box = _subpaths_bbox(subpaths)
        frame = _subpaths_bbox(clip_subpaths)
        if box is None or frame is None:
            return False
        return _bbox_close(box, frame, 6.0 + getattr(self, "_border_ring_pen", 0.0))

    def bake_clips(self, subpaths, is_text: bool = False):
        """Cut the shape against the clips it sits under, in 2D, before it ever
        becomes a curve. Returns the cut subpaths ([] when nothing survives).

        This is the fix for the two things the mask
        can't do: the Boolean's cut face arrives with no bevel while the rest of
        the object has one, and its wall comes out faceted. Cutting the vectors
        instead means the clip's own arcs become part of the outline, so the
        node group bevels them like any other edge and there's no modifier left
        to evaluate.

        Only where the answer is exact: `clip_rounded_rects` for a rectangle
        against a rounded rect, and `clip_subpaths_exact` for any other shape
        (a star, a circle, an icon) since 0.77.19. Anything neither can answer
        keeps its Boolean, and so does everything when "Keep overflow" is on:
        that toggle is the promise that the hidden geometry stays alive under a
        live mask, which is what a scroll rig needs.

        TEXT is never cut, and that is a deliberate rule, not an
        oversight: a glyph stays whole and loses its Boolean instead, because
        half a letter reads worse than a letter hanging 8-11 mm past a 1082 mm
        screen. Until 0.77.19 the rule held by itself, since a glyph is not a
        rectangle and the only cut there was refused it; with the general cut in
        place it has to be said out loud. Measured on the four screens of a real
        port: six text blocks would be trimmed at the container's edge, which is
        what Figma shows, so if the rule is ever revisited this is the flag.

        Nothing else has to change for the mask to disappear: once the shape
        fits inside the clip, _clip_cuts_nothing says so and no modifier is
        added."""
        if getattr(self.settings, "keep_overflow", True):
            return subpaths
        stack = getattr(self, "_clip_stack", None)
        if not stack or not subpaths:
            return subpaths
        cut = subpaths
        for _obj, _box, _name, clip_subpaths in stack:
            if not clip_subpaths or self._is_frame_own_paint(cut, clip_subpaths):
                continue
            # Rectangles first: that answer STAYS a rounded rect, radii and
            # all, so it can be read back, offset and cut against a second
            # clip. The general cut can't promise that, so it goes second and
            # only picks up what the first one declines — a glyph, an icon, a
            # star, a circle (0.77.19).
            baked = clip_rounded_rects(cut, clip_subpaths, tol=_CLIP_FIT_TOL)
            if baked is None and not is_text:
                baked = clip_subpaths_exact(cut, clip_subpaths,
                                            tol=_CLIP_FIT_TOL)
            if baked is None:
                continue  # not a pair we can answer: the Boolean stays
            if baked is not cut:
                self.stats.clips_baked += 1
            cut = baked
            if not cut:
                break
        return cut

    def _apply_clip_modifiers(self, obj, footprint=None, needs_clip=True,
                              shape=None):
        """Add a 'GN Clip' Boolean modifier for every clip this object sits
        under (innermost last), pointing at that clip's solid. Runs after the
        object's geometry modifier so it clips the extruded result.

        Two exemptions. The frame's OWN paint (R4): if the object's bbox lands
        on the clip's frame box, it is the wrapper's fill/stroke and must never
        be clipped by its own clip — wherever it sits in the tree, including
        nested inside the SVG's own <g clip-path>. This is a geometry test on
        purpose, so it can't be fooled by how deep Figma buried the border.
        And the redundant clip: content that sits entirely inside the frame
        (see _clip_cuts_nothing)."""
        stack = getattr(self, "_clip_stack", None)
        if not stack or not needs_clip:
            # needs_clip False = the overflow was dropped at build time
            # (cull_overflow), so there is nothing left for a Boolean to remove.
            return
        ng = _ensure_gn_clip_group(self.stats)
        if ng is None:
            return
        ident = _clip_input_identifier(ng)
        obj_bb = _obj_xy_bbox(obj)
        tol = 6.0 * self.scale  # a few mm: the frame's own paint sits on its box
        # A border drawn as a ring reaches past the frame box by up to a whole
        # pen (a centred or outside border), so the tolerance above no longer
        # recognises it and its own clip would eat it — a rounded frame
        # came in with the fill and no border at all. We know we just built
        # one, so say so instead of guessing from the bbox.
        border_pen = getattr(self, "_border_ring_pen", 0.0)
        for clip_obj, frame_box, frame_name, clip_subpaths in stack:
            if clip_obj is None:
                continue
            if (obj_bb is not None and frame_box is not None
                    and _bbox_close(obj_bb, frame_box,
                                    tol + border_pen * self.scale)):
                # the wrapper's own paint — never clip its own border (R4).
                # The naming of that paint is _frame_paint_name's job now.
                #
                # And its bevel is what the clip has to grow by in native mode:
                # there a curve bevels OUTWARD, so this paint, exempt from its
                # own clip, ends up that radius past the design edge while the
                # mask stays on it. Remembered here because this is where the
                # frame's own paint is recognised.
                self._frame_paint_bevel[id(clip_subpaths)] = granted_bevel(obj)
                continue
            if footprint is None:
                # No box to measure: LIVE text, whose glyphs do not exist until
                # Blender lays them out. Deciding it here means deciding it on
                # an estimate, and the estimate is not good enough: it comes
                # from an average advance of 0.62 em per character, and on a
                # headline that is 1.1 to 1.75 times too wide, so every line
                # that fills its frame "overflowed" and kept a mask it did not
                # need. The decision waits for the end of the
                # build, where the real box exists (_settle_late_clips).
                self._late_clips.append((obj, clip_obj, clip_subpaths))
                continue
            if self._clip_cuts_nothing(footprint, clip_subpaths, shape=shape):
                self.stats.clips_skipped += 1
                continue
            mod = obj.modifiers.new(_GN_CLIP_MOD_NAME, 'NODES')
            if mod is None:
                continue
            mod.node_group = ng
            if not _mod_input_set(mod, ident, clip_obj):
                # With no clip object the Boolean has nothing to cut with, so
                # the modifier is useless and, worse, misleading.
                obj.modifiers.remove(mod)
                self._note_gn_input_failures([f"Clip ({ident})"])

    # -- strokes ---------------------------------------------------------------

    def _stroke_profile(self, width: float, lift: float = 0.0):
        """Cached rectangular sweep profile for a stroke of this width:
        width x 2*(extrude + lift), corners rounded by the (capped) bevel
        setting. Lives hidden in a 'Profiles' subcollection; still editable
        if the user wants a custom stroke section."""
        height = 2.0 * max(self.settings.extrude_depth + lift, 0.0)
        radius = _profile_fillet_radius(self.settings.bevel_depth, width, height)
        key = (round(width, 9), round(height, 9), round(radius, 9))
        if key in self._profile_cache:
            return self._profile_cache[key]

        cu = bpy.data.curves.new(f"Stroke Profile {len(self._profile_cache) + 1}", 'CURVE')
        cu["ai2b"] = True
        # Resolution 1 ON THE PROFILE: the swept band's vert
        # count is path samples x profile samples — a profile at the panel's
        # 48 multiplies every stroke into six figures and Blender chokes.
        # At 1 the rounded corners become short chamfers, invisible at
        # stroke-profile sizes; the path itself keeps the panel resolution.
        cu.resolution_u = 1
        try:
            cu.dimensions = '2D'
        except AttributeError:
            pass
        _profile_rounded_rect(cu, width, height, radius)
        obj = bpy.data.objects.new(cu.name, cu)
        obj["ai2b"] = True
        obj.hide_render = True

        if self._profiles_col is None:
            self._profiles_col = bpy.data.collections.new("Profiles")
            self.root_col.children.link(self._profiles_col)
            # Hidden the same way as Masks: excluded from the
            # view layer, not collection.hide_viewport. One checkbox in the
            # outliner brings the whole group back at once, instead of having
            # to un-hide it as a "disabled in viewports" collection.
            try:
                self._profiles_col.hide_render = True
            except AttributeError:
                pass
        self._profiles_col.objects.link(obj)
        self.profile_objects.append(obj)
        self._profile_cache[key] = obj
        return obj

    def _native_stroke_sweep(self, cu, style, is_border: bool = True) -> bool:
        """Native (GN-off, and GN-asset-missing fallback) stroke: sweep a
        rounded rectangular profile along a stroke-only path. Thickness =
        stroke width, height = 2 x extrude, corners rounded by the bevel. The
        path itself stays a plain editable curve. Returns True if applied."""
        if (cu.fill_mode == 'NONE' and style is not None
                and style.stroke is not None and style.stroke_width > 0):
            profile = self._stroke_profile(
                style.stroke_width * self.scale,
                border_lift(self.settings, is_border))
            cu.extrude = 0.0
            cu.bevel_depth = 0.0
            try:
                cu.bevel_mode = 'OBJECT'
            except AttributeError:
                pass
            cu.bevel_object = profile
            return True
        return False

    # -- curve objects -----------------------------------------------------

    def _make_curve_obj(self, name: str, subpaths, style: Style, collection, z: float,
                        text_em: Optional[float] = None, is_border: bool = False,
                        needs_clip: bool = True):
        cu = bpy.data.curves.new(name, 'CURVE')
        # Native mode's stroke sweep only knows a flat cap (use_fill_caps);
        # round/square both extend the design's visible length by half the
        # stroke width past the nominal endpoint (trazos-representacion.md),
        # so without this the swept ribbon came up short vs the design for
        # any cap other than butt. GN mode gets the real tip shape from the
        # node group, so this only runs for the native path — pre-extending
        # here would double up if GN then swept it again.
        is_stroke_only = (
            style is not None and style.fill is None and not style.fill_gradient
            and style.stroke is not None and style.stroke_width > 0
        )
        if (is_stroke_only and not getattr(self.settings, "use_geometry_nodes", False)
                and style.stroke_linecap in ("round", "square")):
            # subpaths are still in DOCUMENT units here (_add_spline below is
            # what applies self.tp, which folds in self.scale) — extend by
            # half the design's own stroke width, not the scaled one.
            half = style.stroke_width / 2.0
            subpaths = extend_stroke_caps(subpaths, half)
        for sp in self._adaptive(subpaths, text_em):
            _add_spline(cu, sp, self.tp)
        bevel = apply_geometry(cu, self.settings, style, self.scale,
                               text_em=text_em, is_border=is_border)

        # Stroke-only: in native mode sweep a flat rectangular profile along
        # the path. In GN mode the stroke goes through the node group instead
        # (see _apply_gn_modifier) — pre-sweeping here would hand the group a
        # finished mesh, so the native sweep is skipped.
        if not getattr(self.settings, "use_geometry_nodes", False):
            self._native_stroke_sweep(cu, style, is_border=is_border)

        obj = bpy.data.objects.new(name, cu)
        # A border is half a lift taller AND half a lift higher, which puts
        # its back face exactly where the solid's is (geometry.border_lift).
        obj.location.z = z + border_lift(self.settings, is_border)
        # The box the finished object will occupy, in document units. Two
        # readers: a gradient is expressed against it (so the same design
        # gradient on two differently sized layers shares ONE material), and
        # the clip test uses it to tell whether a Boolean would cut anything.
        box = self._generated_box(subpaths, style, is_stroke_only)
        if self.settings.create_materials:
            if is_stroke_only and box:
                # A swept stroke's box is NOT its control points', so the
                # texspace can't be derived from them later (structure.py).
                obj["ai2b_gen_box"] = list(box)
            mat = self._material_for_style(style, box=box)
            if mat:
                cu.materials.append(mat)
        gn_bevel = self._apply_object_geometry(obj, style, text_em=text_em,
                                               is_border=is_border)
        # Before _link, because the redundant-clip test reads it.
        note_granted_bevel(obj, bevel if gn_bevel is None else gn_bevel)
        # A fill's outline IS the subpaths, so the clip test can measure it. A
        # stroke's isn't (the ribbon grows perpendicular to the centre line),
        # so that one keeps the box test only.
        self._link(obj, collection, footprint=box, needs_clip=needs_clip,
                   is_border=is_border,
                   shape=None if is_stroke_only else subpaths)
        self.stats.curves += 1
        return obj

    def _generated_box(self, subpaths, style, is_stroke_only: bool):
        """The box the finished object will occupy, in document units. This
        is what a gradient gets normalized against, and what Generated will
        span once the geometry exists.

        A filled shape occupies its own outline. A stroke occupies the
        ribbon its sweep produces, which grows perpendicular to the path
        (and along it only for a cap that extends)."""
        if not is_stroke_only:
            return _subpaths_bbox(subpaths)
        half = style.stroke_width / 2.0
        cap_subs = subpaths
        # Native mode already extended round/square caps before this point;
        # GN mode hasn't, because the node group does its own tips.
        if (getattr(self.settings, "use_geometry_nodes", False)
                and style.stroke_linecap in ("round", "square")):
            cap_subs = extend_stroke_caps(subpaths, half)
        return stroke_ribbon_bbox(cap_subs, half) or _subpaths_bbox(subpaths, pad=half)

    def _as_ring(self, node):
        """A closed border, redrawn as the filled band a renderer paints.
        Returns the replacement node, or None to leave it as a swept stroke.

        This is the Blender-side half of "Outline strokes".
        The sender outlines what it can reach — leaves — but a container's
        border lives on a frame, and outlining a frame in Figma reflows its
        auto-layout siblings. Nothing stops us from doing it here instead:
        the SVG already carries the centre line and the pen, which is all a
        ring needs, and this way the design file is never touched.

        Only closed outlines. A line has no inside, so it stays a swept
        curve, which is also the editable thing the toggle promises when
        it's off."""
        if not getattr(self.settings, "outline_strokes", False):
            return None
        style = node.style
        if style.fill is not None or style.fill_gradient:
            return None
        if style.stroke is None or style.stroke_width <= 0:
            return None
        if not node.subpaths or not all(sp.closed for sp in node.subpaths):
            return None
        band = ring_subpaths(node.subpaths, style.stroke_width / 2.0)
        return dc_replace(
            node,
            subpaths=band,
            # The ring IS the stroke, drawn as a fill: whatever painted the
            # stroke (flat colour or gradient) now paints the fill.
            style=dc_replace(style, fill=style.stroke,
                             fill_gradient=style.stroke_gradient,
                             stroke=None, stroke_gradient=None,
                             stroke_width=0.0),
        )

    def build_path(self, node, collection, z: float, inset=(0.0, 0.0, 0.0, 0.0)):
        # Where this shape sat BEFORE we shrank it to meet its own border:
        # that's what has to be compared against the frame's box to know
        # whether it is the frame's own paint.
        paint_bb = self._doc_bbox_blender(_subpaths_bbox(node.subpaths))
        # "Keep overflow" off: don't build what a clip hides entirely. Runs
        # first, so everything downstream (bbox, naming, stacking, the gradient
        # box) sees the shape that will actually exist.
        is_text = bool(getattr(node, "is_text", False))
        kept, needs_clip = self.cull_overflow(node.subpaths, is_text=is_text)
        if kept is None:
            return None
        if len(kept) != len(node.subpaths or []):
            node = dc_replace(node, subpaths=kept)
            band = getattr(node, "stroke_subpaths", None)
            if band:
                kept_band, _ = self.cull_overflow(band, is_text=False)
                node = dc_replace(node, stroke_subpaths=kept_band or None)
        ring = self._as_ring(node)
        self._border_ring_pen = 0.0
        if ring is not None:
            # remembered while this object is built, for the clip exemption
            self._border_ring_pen = node.style.stroke_width
            node = ring
        style = node.style
        has_fill = style.fill is not None or style.fill_gradient
        has_stroke = style.stroke is not None and style.stroke_width > 0

        # A container's border occupies the outermost ring of the frame, and
        # its background fill covers that same ring: two solids sharing exact
        # side walls, which renders as flicker. Shrink the
        # background by the border width so each owns its own space — the
        # border stops overlapping anything, like an inside border in Figma.
        if isinstance(inset, (int, float)):
            inset = (float(inset),) * 4
        if any(e > 0.0 for e in inset):
            node = dc_replace(
                node, subpaths=inset_subpaths_edges(node.subpaths, inset))

        # The clip, cut into the vectors instead of intersected as a solid.
        # Runs here so everything downstream sees the shape
        # that will exist: the bevel's own clearance, the stacking test, the
        # gradient box. Only for fills — a stroke's centre line isn't its
        # outline, and cutting a closed one would draw a line along the cut.
        if has_fill and not getattr(self.settings, "keep_overflow", True):
            cut = self.bake_clips(node.subpaths, is_text=is_text)
            if not cut:
                return None
            if cut is not node.subpaths:
                node = dc_replace(node, subpaths=cut)
                # The stacking registered the UNCUT shape while walking the
                # tree. Everything it decides reads that footprint, including
                # which walls two shapes share, and a shape that has just been
                # cut to the frame's edge now shares one.
                self.restack_surface(node)
            band = getattr(node, "stroke_subpaths", None)
            if band:
                node = dc_replace(node, stroke_subpaths=self.bake_clips(
                    band, is_text=is_text) or None)

        # Outlined text (Figma "Outline text" / Penpot "Flatten Text")
        # arrives as ordinary path geometry — payload.py already matched it
        # against the sender's text-layer names and set node.is_text.
        # There's no live font size to read, but the path's own bbox height
        # tracks it closely enough for the adaptive bevel cap (same
        # tolerance _node_footprint already uses to estimate live-text
        # bboxes for stacking). This gets it the SAME treatment as live
        # text: Bevel Text instead of the general Bevel.
        text_em = None
        if getattr(node, "is_text", False):
            bbox = _subpaths_bbox(node.subpaths)
            if bbox:
                text_em = (bbox[3] - bbox[1]) * self.scale

        # A stroke is swept CENTRED on the path, so on a shape that also has
        # a fill the band overlaps the fill's outer ring and the two share a
        # wall. The fill body stops at the band's inner face instead: half a
        # pen in (seen on a progress bar where the fill was
        # poking out from under its own stroke). This is what the design
        # means too: a rectangle with an inside border is a fill plus a ring
        # around it, not one on top of the other.
        # When a container clip was in play, payload.py already made this
        # split (each piece meets the clip differently) and left the band's
        # own path in node.stroke_subpaths. Then there's nothing to do here.
        band_subpaths = getattr(node, "stroke_subpaths", None)
        fill_subpaths = node.subpaths
        if band_subpaths is None and has_fill and has_stroke and style.stroke_width > 0:
            fill_subpaths = offset_subpaths(node.subpaths, -style.stroke_width / 2.0)

        # One object per glyph, for porting type rather than screens.
        # Only for outlined text with nothing else going on: a
        # stroke would have to be split the same way, and that's a different
        # job. The glyphs keep the BLOCK's em, so the bevel cap doesn't change
        # from letter to letter, and they share the block's z, because glyphs
        # don't stack on each other.
        if (getattr(node, "is_text", False) and not has_stroke
                and not getattr(self.settings, "keep_text_block", True)
                and len(fill_subpaths or []) > 1):
            groups = glyph_groups(fill_subpaths)
            if len(groups) > 1:
                first = None
                for i, group in enumerate(groups, 1):
                    glyph = self._make_curve_obj(
                        f"{node.name} {i:03d}", group, style, collection, z,
                        text_em=text_em, needs_clip=needs_clip)
                    first = first or glyph
                return first

        # A stroke with nothing behind it IS the border, and so is a band
        # Figma already outlined (is_border_band, which arrives as a plain
        # fill). However it's drawn, it gets the border's height instead of
        # a step up (geometry.border_lift).
        obj = self._make_curve_obj(node.name, fill_subpaths, style, collection, z,
                                   text_em=text_em,
                                   is_border=ring is not None
                                   or (has_stroke and not has_fill)
                                   or getattr(node, "is_border_band", False),
                                   needs_clip=needs_clip)
        if ring is not None:
            # this object IS the border, drawn as its ring. The ring reaches
            # up to a whole pen past the frame's box (a centred or outside
            # border), which is exactly the allowance the match needs.
            self._frame_paint_name(obj, _BORDER_OUTLINED,
                                   pen=self._border_ring_pen)
        elif has_stroke and not has_fill:
            self._frame_paint_name(obj, _BORDER_SWEPT, pen=style.stroke_width)
        elif getattr(node, "is_border_band", False):
            # a border Figma outlined itself, often along a single side
            self._frame_paint_name(obj, _BORDER_OUTLINED, side_band=True)
        else:
            # Figma hands the background over on the border's centre line as
            # often as on the frame's own box, so allow the same shift we
            # just shrank it by — that shift IS half the pen.
            self._frame_paint_name(obj, "fill", bbox=paint_bb, pen=max(inset))

        # fill + stroke on the same path -> companion stroke object, at the
        # SAME height as its fill and taller than it, so both survive the trip
        # (like expanding the stroke in AI). Until 0.50.0 the band was pushed
        # half an offset in front instead; a stroke is a separate piece by
        # definition and reads better wrapping its fill than
        # floating over it.
        if has_fill and has_stroke:
            band = band_subpaths or node.subpaths
            stroke_style = dc_replace(style, fill=None, fill_gradient=None)
            # Same treatment the container border gets: a closed band is the
            # ring it paints, so it extrudes with the rest instead of being
            # swept. Reached by a plain SVG import — through Figma the sender
            # has already outlined this one (see stroke_tokens).
            outlined = False
            if (getattr(self.settings, "outline_strokes", False)
                    and band and all(sp.closed for sp in band)):
                band = ring_subpaths(band, style.stroke_width / 2.0)
                stroke_style = dc_replace(stroke_style, fill=style.stroke,
                                          fill_gradient=style.stroke_gradient,
                                          stroke=None, stroke_gradient=None,
                                          stroke_width=0.0)
                outlined = True
            role = _BORDER_OUTLINED if outlined else _BORDER_SWEPT
            band_obj = self._make_curve_obj(
                f"{node.name}{_ROLE_SEP}{role}", band, stroke_style, collection,
                z, text_em=text_em, is_border=True,
                needs_clip=needs_clip,
            )
            self._frame_paint_name(
                band_obj, role, pen=0.0 if outlined else style.stroke_width)
        return obj

    def build_merged(self, group: GroupNode, collection, z: float):
        """groups_as_one: every path in the group becomes a spline of a single
        curve object; materials are kept per-spline via material_index."""
        cu = bpy.data.curves.new(group.name, 'CURVE')
        obj = bpy.data.objects.new(group.name, cu)
        obj.location.z = z

        first_style: Optional[Style] = None
        # Every path here becomes a spline of ONE object, so Generated spans
        # the merged box, not each shape's. A gradient has to be normalized
        # against that same merged box or it would render stretched.
        merged_box = _merged_bbox(group)
        merged_subs: list = []  # every outline that went in, for the clip test

        def collect(g: GroupNode):
            nonlocal first_style
            for child in g.children:
                if isinstance(child, PathNode):
                    if _is_invisible(child.style):
                        continue
                    if first_style is None:
                        first_style = child.style
                    merged_subs.extend(child.subpaths or [])
                    mat_index = 0
                    if self.settings.create_materials:
                        mat = self._material_for_style(child.style,
                                                       box=merged_box)
                        if mat:
                            if mat.name not in [m.name for m in cu.materials if m]:
                                cu.materials.append(mat)
                            mat_index = [m.name for m in cu.materials if m].index(mat.name)
                    for sp in self._adaptive(child.subpaths):
                        spline = _add_spline(cu, sp, self.tp)
                        spline.material_index = mat_index
                elif isinstance(child, GroupNode):
                    collect(child)
                elif isinstance(child, TextNode):
                    # Text can't merge into a curve object; keep it editable
                    self.build_text(child, collection, z)
                elif isinstance(child, ImageNode):
                    # Images can't merge into a curve either
                    self.build_image(child, collection, z)

        collect(group)
        bevel = apply_geometry(cu, self.settings, first_style, self.scale)
        # GN mode: the whole merged object goes through the group with ONE
        # material (the group's Set Material overrides per-spline indices).
        gn_bevel = self._apply_object_geometry(obj, first_style)
        note_granted_bevel(obj, bevel if gn_bevel is None else gn_bevel)
        self._link(obj, collection, footprint=merged_box, shape=merged_subs)
        self.stats.curves += 1
        return obj
