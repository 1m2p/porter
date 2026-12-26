"""The orchestrator: _Builder ties together materials, curves, images and
text (composed as mixins — see the class declaration below) with the
document-level concerns that don't belong to any single node type:
coordinate mapping, z-stacking, collection/null bookkeeping, and the
replace-on-reimport lifecycle (rescuing the user's null, wiping the
previous port, purging orphaned datablocks).

build_document() is the public entry point every sender (Figma/Penpot
listener, the Blender file-import operator) calls.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import bpy

try:
    from mathutils import Matrix
except ImportError:  # the tests run on a mock without it
    Matrix = tuple

from ..svg_parser import (
    Document, GroupNode, ImageNode, PathNode, TextNode, offset_subpaths,
    rect_inside_subpaths, subpaths_signature,
)
from ..units import units_per_metre
from .clip import (
    _GN_CLIP_MOD_NAME, _clip_input_identifier, _ensure_gn_clip_group,
    clip_solid_half_height, clip_solid_mesh, set_solid_half_height,
)
from .curves import _ROLE_SEP, _CurvesMixin, _bbox_close, _obj_xy_bbox
from .geometry import (
    CLIP_COPLANAR_INSET, COPLANAR_OFFSET as _COPLANAR_OFFSET,
    TEXT_MIN_RISE,
    curve_point_slots, granted_bevel, scale_inward,
)
from .gn import _mod_input_set
from .images import _ImagesMixin
from .keep_materials import put_back, remember_given, worn_materials
from .keep_objects import disown, duplicates, helpers_in_use, note_identity
from .materials import _MaterialsMixin
from .naming import (
    _is_collection_container, _is_generic_name, _is_invisible,
    _node_role, _semantic_of, _subpaths_bbox,
    _subtree_footprint, short_name,
)
from .rescale import rescale_port
from .stacking import resolve, surface_of
from .text import _TextMixin


# How far a shape rises over the surface it rests on: its own offset plus its own
# GRANTED bevel. The bevel enters
# the step because a shape lifted by less than its own round reads as sunken, and
# that is each shape's problem with itself, so the amount to clear is its own and
# not that of the roundest neighbour on its level. Measured on a role-templates
# port (offset 0.25, bevel 2): level 2 holds 132 shapes, half of
# them need not one micron, and all of them rose the 2.25 mm the logo asks for;
# an icon that stuck out drops from 6.75 to 3.39 mm and the port's median
# from 4.50 to 2.50.
#
# The price, accepted as an experiment: siblings on one level are no longer all
# at the same height (on that panel the notification dot stays at 4.50 because it
# is a filled circle entitled to its 2 mm, while the stroke icons drop to 3.17).
# To go back to the 0.71.0 model, where the largest granted bevel on a level set
# the step for the whole level, set this to False: the other path is still
# written in _refit_stack_heights.
_STEP_PER_OBJECT = True

# And whatever shares space without reaching a level is separated by a micron
# (geometry.COPLANAR_OFFSET, "coplanar offset"). It is not a step:
# it is just enough that two solids do not occupy the same space.
#
# It was needed because two coplanar pieces do NOT resolve themselves. I
# measured it wrong the first time, with two flat planes, and there the render
# comes out clean and whatever draws later wins; but what is in the scene are two
# EXTRUDED, BEVELLED bands occupying the same place, and those are two solids
# crossing: it shows in EEVEE, in Cycles and while orbiting. One case: two
# cards in an array with a centred border, whose bands fall exactly on each
# other.
#
# Why 0.01 mm. From above: it is 4% of a typical offset (0.25 mm) and stays below
# a pixel at any reasonable zoom, and the longest chain measured on his screens
# (16 grazes in a row) adds up to 0.16 mm, so it never eats a step. From below:
# it is a thousand times a float32's epsilon at the scale of a screen (~1e-8 m),
# so the separation really exists for the rasteriser.


# Null size: empty_display_size is the ARM, so the visible cross is twice
# this. Measured against the frame's LONGER side, so the cross overhangs on
# all four edges — even on a tall screen, where sizing by the short side left
# the vertical arms well inside the artwork.
#
# The overlap between neighbouring screens is accepted because a
# cross that pokes out on four sides always leaves a free spot to click, while
# one that only pokes out sideways forces you to change view to select it.
#
# The factor itself ramps down as the frame grows: a small
# icon frame keeps the full 0.75 (it needs the reach to leave a clickable
# gap), a big screen eases to 0.55 so the cross doesn't dominate the artwork
# or crowd into a neighbouring frame as much. Linear between 100 and 1000 mm
# of REAL-WORLD span (span_doc_units * scale, so it means the same 100-1000mm
# regardless of what one document unit represents), flat outside that range.
_NULL_ARM_FACTOR_SMALL = 0.75   # frames <= _NULL_ARM_SPAN_SMALL_MM
_NULL_ARM_FACTOR_LARGE = 0.55   # frames >= _NULL_ARM_SPAN_LARGE_MM
_NULL_ARM_SPAN_SMALL_MM = 100.0
_NULL_ARM_SPAN_LARGE_MM = 1000.0


def _null_arm_factor(span_mm: float) -> float:
    """Linear ramp from _NULL_ARM_FACTOR_SMALL to _NULL_ARM_FACTOR_LARGE
    between _NULL_ARM_SPAN_SMALL_MM and _NULL_ARM_SPAN_LARGE_MM, clamped flat
    outside that range."""
    if span_mm <= _NULL_ARM_SPAN_SMALL_MM:
        return _NULL_ARM_FACTOR_SMALL
    if span_mm >= _NULL_ARM_SPAN_LARGE_MM:
        return _NULL_ARM_FACTOR_LARGE
    t = ((span_mm - _NULL_ARM_SPAN_SMALL_MM)
         / (_NULL_ARM_SPAN_LARGE_MM - _NULL_ARM_SPAN_SMALL_MM))
    return _NULL_ARM_FACTOR_SMALL + t * (_NULL_ARM_FACTOR_LARGE - _NULL_ARM_FACTOR_SMALL)


def _border_bands(nodes, bands=None):
    """Every border in the tree, as (bbox, pen). Two shapes arrive:

    - a live stroke, where the bbox is the centre line and the pen is its
      width. A container's border comes in like this, a stroked rect the
      size of the frame.
    - a band Figma already outlined, where the bbox IS the painted band and
      the pen is 0. That's how a per-side stroke comes over, and it's only
      counted when the file marked it with the '-inside-' mask, never
      guessed from the shape.

    Walks the whole tree, because a border is usually a sibling of the
    frame's group rather than of the background it covers."""
    if bands is None:
        bands = []
    for n in nodes:
        if isinstance(n, GroupNode):
            _border_bands(n.children, bands)
            continue
        if not isinstance(n, PathNode):
            continue
        st = n.style
        if getattr(n, "is_border_band", False) and (st.fill or st.fill_gradient):
            bbox = _subpaths_bbox(n.subpaths)
            if bbox:
                bands.append((bbox, 0.0))
            continue
        if st.fill is not None or st.fill_gradient or st.stroke is None:
            continue
        if st.stroke_width <= 0:
            continue
        bbox = _subpaths_bbox(n.subpaths)
        if bbox:
            bands.append((bbox, st.stroke_width))
    return bands


def _border_inset(node, bands) -> Tuple[float, float, float, float]:
    """How much to shrink this fill so it ends at the inner face of the
    border that rings it, instead of sharing walls with it — sharing a wall
    causes flicker, and a centred border can sit half on top of its own
    background.

    One subtraction covers every case because it is geometric: the fill has
    to stop where the band's hole starts. Measured on real fixtures, the
    same formula gives a whole pen on a background that arrives at the
    frame's nominal size, and half a pen when Figma hands us the background
    already sitting on the border's centre line — which it does or doesn't
    depending on how the layer was built, so no flag could be trusted here.

    A fill counts as ringed by a band when their outlines are within half a
    pen of each other, which is as far apart as the two can be for any
    alignment. The four edges have to agree, otherwise this is some other
    shape that happens to be nearby.

    Returns (left, top, right, bottom) in document units, because a border
    doesn't have to run all the way round."""
    none = (0.0, 0.0, 0.0, 0.0)
    if not bands:
        return none
    style = getattr(node, "style", None)
    if style is not None:
        if style.fill is None and not style.fill_gradient:
            return none
    bbox = _subpaths_bbox(node.subpaths) or _image_bbox(node)
    if not bbox:
        return none
    for band, width in bands:
        if width > 0.0:
            edges = _ring_inset(bbox, band, width)
        else:
            edges = _side_inset(bbox, band)
        if any(e > 0.0 for e in edges):
            return edges
    return none


def _ring_inset(bbox, band, width):
    """A live stroke rings the fill: the same amount on all four sides."""
    half = width / 2.0
    if not all(abs(a - b) <= half + 0.5 for a, b in zip(bbox, band)):
        return (0.0, 0.0, 0.0, 0.0)
    deltas = (
        (band[0] + half) - bbox[0], (band[1] + half) - bbox[1],
        bbox[2] - (band[2] - half), bbox[3] - (band[3] - half),
    )
    if max(deltas) - min(deltas) > 0.5 or max(deltas) <= 0.0:
        return (0.0, 0.0, 0.0, 0.0)
    d = max(deltas)
    return (d, d, d, d)


def _side_inset(bbox, band, tol: float = 0.5):
    """An already-outlined band lying along one side of the fill: that side
    gives way by however deep the band bites into it.

    The band doesn't have to sit inside the fill. A centred stroke straddles
    the edge, half in and half out (a 32 px bottom border: the fill ends
    at 300 and the band runs 284 to 316, so the fill owes 16). What it does
    have to do is run the full length of that side; anything narrower is
    content, not a border."""
    none = (0.0, 0.0, 0.0, 0.0)
    fx0, fy0, fx1, fy1 = bbox
    bx0, by0, bx1, by1 = band
    if (bx1 <= fx0 + tol or bx0 >= fx1 - tol
            or by1 <= fy0 + tol or by0 >= fy1 - tol):
        return none  # no real overlap: an outside border, or somewhere else
    spans_x = bx0 <= fx0 + tol and bx1 >= fx1 - tol
    spans_y = by0 <= fy0 + tol and by1 >= fy1 - tol
    if spans_x == spans_y:
        return none  # covers everything, or neither: not a side band
    if spans_x:
        top = by1 - fy0 if by0 <= fy0 + tol else 0.0
        bottom = fy1 - by0 if by1 >= fy1 - tol else 0.0
        return (0.0, max(0.0, top), 0.0, max(0.0, bottom))
    left = bx1 - fx0 if bx0 <= fx0 + tol else 0.0
    right = fx1 - bx0 if bx1 >= fx1 - tol else 0.0
    return (max(0.0, left), 0.0, max(0.0, right), 0.0)


def _image_bbox(node):
    """An image plane has no subpaths when it came in as a plain rectangle;
    its four corners are the shape."""
    corners = getattr(node, "corners", None)
    if not corners:
        return None
    xs = [p[0] for p in corners]
    ys = [p[1] for p in corners]
    return (min(xs), min(ys), max(xs), max(ys))


@dataclass
class BuildStats:
    curves: int = 0
    texts: int = 0
    images: int = 0
    materials: int = 0
    warnings: List[str] = field(default_factory=list)
    missing_fonts: List[str] = field(default_factory=list)
    # Names of the top-level things that came in (frames/layers). The import
    # report leads with these — nobody checks whether Blender counted 27
    # shapes inside a frame, but everybody recognizes the frame's name.
    parents: List[str] = field(default_factory=list)
    # Clip Booleans that were skipped because they cut nothing. Not shown in
    # the import report (nobody asked for a clip count); it exists so the
    # optimization can be asserted in tests and measured in a real port.
    clips_skipped: int = 0
    # Subpaths a clip hid entirely and that were never built
    # ("Keep overflow" off). Reported in the console, not the popup.
    overflow_dropped: int = 0
    # Clips cut into the vectors instead of masked. Same reason as
    # clips_skipped: for measuring, not for the report.
    clips_baked: int = 0

    def warning_summary(self) -> str:
        """The tail of the import report, or "" when there is nothing to say.

        Lives here and not in the two callers because the operator and the
        listener are the same report reached by different paths, and a string
        written twice is a string that drifts once. It used to say
        "N item(s) skipped", which was false for every warning that skips
        nothing — a geometry fallback, a failed text conversion, the Blender
        version notice."""
        n = len(self.warnings)
        if not n:
            return ""
        return f" — {n} warning{'' if n == 1 else 's'} (see console)"


def port_z_reach(objects, settings) -> float:
    """How far the port reaches in Z: the top of its tallest object.

    Each one reaches its own height (what the stacking gave it) plus half its
    thickness plus the bevel IT WAS GRANTED. That last term used to be the
    panel's request, and the request is a ceiling, not a height: asking for a
    1000 mm bevel that no object could hold made this 30 m and the clip solid
    that hangs off it 120 m."""
    extrude = abs(getattr(settings, "extrude_depth", 0.0) or 0.0)
    reach = 0.0
    for obj in objects:
        try:
            reach = max(reach,
                        abs(obj.location[2]) + extrude + granted_bevel(obj))
        except (AttributeError, TypeError, IndexError):
            continue
    # A border is half an offset taller than the shape it wraps
    # (geometry.border_lift), and which objects are borders is not worth
    # asking here: it's the same allowance for all of them.
    return reach + abs(getattr(settings, "shape_offset", 0.0) or 0.0) / 2.0


def _batch_remove(ids):
    """Remove several datablocks in a single call.

    `bpy.data.batch_remove` takes each ID out of all its users and does the
    remapping ONCE for the whole batch instead of once per datablock. The
    difference is measured directly and it is two orders of magnitude
    (see `_remove_previous`). The API marks it experimental, so if it ever
    disappears this has to fail in plain sight rather than in silence: hence no
    `except` around it.
    """
    ids = [i for i in ids if i is not None]
    if ids:
        bpy.data.batch_remove(ids)


def _restart_rendered_views() -> None:
    """Make every view in Rendered start from scratch on its next draw.

    Cycles keeps its own copy of the scene while a view is in Rendered. An
    Update removes the old port and builds the new one with no draw in between,
    and some new objects came out wearing the geometry of a removed one until
    the user went to Solid and back (26-12-2026). Leaving Rendered throws that
    copy away; returning within the same tick means Solid is never seen."""
    wm = getattr(bpy.context, "window_manager", None)
    for window in getattr(wm, "windows", None) or []:
        for area in window.screen.areas:
            if area.type != 'VIEW_3D':
                continue
            shading = area.spaces.active.shading
            if shading.type == 'RENDERED':
                shading.type = 'SOLID'
                shading.type = 'RENDERED'


def _mark_port(col, key: str) -> None:
    """Identity of a port's collection, and when it was built: with several
    copies of one design in the file, Update takes the last one."""
    col["ai2b_key"] = key
    col["ai2b_built"] = time.time()


def _latest_port(key: str):
    """The most recent port of this design, or None. Ports built before
    23-12-2026 carry no date: they count as older than any that does, and among
    themselves the highest .001 suffix is the last one Blender named."""
    ports = [c for c in bpy.data.collections.values() if c.get("ai2b_key") == key]

    def age(col):
        suffix = re.search(r"\.(\d{3,})$", col.name)
        return (col.get("ai2b_built", 0.0), int(suffix[1]) if suffix else 0)

    return max(ports, key=age, default=None)


def _made_by_port(obj) -> bool:
    """Whether an object found in a port's collection tree was built by
    Porter. The port's objects carry `ai2b_port` (0.80.1, set in `_link`),
    the helpers `ai2b` (clip solid, stroke profile) and the null
    `ai2b_null`. Anything without any of the three is the user's."""
    return bool(obj.get("ai2b_port") or obj.get("ai2b") or obj.get("ai2b_null"))


class _Builder(_MaterialsMixin, _CurvesMixin, _ImagesMixin, _TextMixin):
    """Composed from the mixins above: each one owns the methods for its
    node type (materials, curves, images, text) and reads/writes the shared
    state set up in __init__ below. This class itself owns the state and
    the document-level orchestration — coordinate mapping, z-stacking,
    collection structure, and the replace/overwrite lifecycle."""

    def __init__(self, doc: Document, settings, context):
        self.doc = doc
        self.settings = settings
        self.context = context
        self.stats = BuildStats(warnings=list(doc.warnings))
        self.mat_cache: Dict = {}
        self.grad_cache: Dict = {}
        self.new_objects: List = []
        self.text_objects: List = []  # (object, style, em) for outline conversion
        # Footprints in draw order (core.build.stacking.Surface), and the
        # objects each one produced. Levels are assigned at the end, once all of
        # them are in: a shape's level depends on what it overlaps, so it cannot
        # be decided while building.
        self._surfaces: List = []     # Surface | None, one per placed node
        self._stacked: List = []      # (obj, footprint index, is_text)
        self._stack_slot = (-1, False)
        self.root_col = None
        self.profile_objects: List = []   # stroke sweep profiles (hidden)
        self._profile_cache: Dict = {}    # (w, h, r) -> profile object
        self._profiles_col = None
        self.mask_objects: List = []      # clip solids (hidden, Boolean operands)
        self._mask_shapes: Dict = {}      # mask object -> the subpaths it was built from
        self._frame_paint_bevel: Dict = {}  # clip subpaths (id) -> bevel of the frame's own paint
        self._late_clips: List = []       # (obj, clip solid, subpaths) decided at the end
        self._masks_col = None
        self._clip_stack: List = []       # clip solids the current node sits under
        self._frame_stack: List = []      # frames whose own paint takes their name
        self._frame_batches: List = []    # (name, coll, objs, key, centre, span, masks)
        self._reused_nulls: Dict = {}     # key -> Empty rescued from a replace
        self._null_origin: Dict = {}      # null's name -> design point it stands for
        self._kept_nulls: set = set()     # names of the nulls a replace reused
        self._purge_materials = False     # a replace ran: purge after the build
        self._worn: Dict = {}             # port key -> what its objects wore
        # Container borders, collected once: a fill whose outline lands on
        # one of these is the frame's background and gets inset (see
        # _border_inset). Whole tree, because the border is usually a
        # sibling of the group it wraps, not of the background inside it.
        self._borders = _border_bands(doc.children)

        s = settings.scale
        if settings.center_artboard:
            self.ox, self.oy = doc.width / 2.0, doc.height / 2.0
        else:
            self.ox, self.oy = 0.0, doc.height  # artboard bottom-left at origin
        self.scale = s

    # SVG document space (y down) -> Blender XY plane (y up), meters
    def tp(self, p):
        return ((p[0] - self.ox) * self.scale, (self.oy - p[1]) * self.scale)

    # -- z stacking ----------------------------------------------------------
    # The shape offset is NOT a blind cascade (shape N at N * offset — with
    # 120 shapes the last one floated 120 offsets high). A shape only rises
    # above what it ACTUALLY SITS ON, and "sits on" means its material rests
    # on the other's material, not that their boxes overlap: the whole model,
    # with the measurements behind it, is in core.build.stacking.
    #
    # Behaviour this guarantees: shapes that touch nothing stay at z = 0, the
    # glyphs of one text box all land on the same level, two sibling cards
    # share the levels of their contents (a level is a depth, not a counter),
    # and the pieces of one icon don't climb over each other when what's
    # inside a contour sits in its hole.
    #
    # And how far each one rises is decided by ITS OWN bevel, not its level's
    # (_STEP_PER_OBJECT, arriba).

    def _step_over(self, bevel: float, is_text: bool) -> float:
        """How far a shape rises over the surface it rests on.

        The offset is the separation, and the bevel is the extra that shape needs
        in order not to sink: its top edge rounds inwards, so
        lifted by less than its own bevel it reads as smaller instead of taller.

        Text rises by its own pair (Raise Text + Text Bevel) rather than the
        shapes': type usually wants to read flat while shapes separate. Never
        less than TEXT_MIN_RISE, which is what keeps it off its background."""
        if is_text:
            return (max(getattr(self.settings, "text_offset", 0.0),
                        TEXT_MIN_RISE * self.scale)
                    + max(bevel, 0.0))
        return max(self.settings.shape_offset, 0.0) + max(bevel, 0.0)

    def _shrink_off_walls(self, obj, axes):
        """Pull an object's outline _COPLANAR_OFFSET inwards, on the axes where
        it shares a wall plane with whatever contains it.

        Done by scaling the points about the shape's centre and not with an
        outline offset (see geometry.scale_inward). Thickness and bevel are left
        alone, because they are modifier inputs and not geometry, so the only
        thing that moves is the silhouette.

        And when the shape OVERFLOWS a clip this does not reach it, because then
        its wall is not its outline but the boolean's cut face: that case is
        geometry.CLIP_COPLANAR_INSET's job, on the mask solid."""
        data = getattr(obj, "data", None)
        if data is None or not any(axes):
            return
        if getattr(obj, "type", "") == 'CURVE':
            slots = curve_point_slots(data)
        elif getattr(obj, "type", "") == 'MESH':
            slots = [(v, "co") for v in getattr(data, "vertices", []) or []]
        else:
            slots = []
        scale_inward(slots, axes, _COPLANAR_OFFSET)

    def _refit_stack_heights(self):
        """Put every object at its height, once. Two things are only knowable
        here, and both are why the build places everything at z = 0 and this
        pass lifts it:

        - WHAT each shape sits on depends on shapes drawn after it too (see
          stacking.resolve), so it can't be decided while walking the document.
        - The bevel each object was GRANTED, which is the step's other half
          and is measured from the finished curve. Outlined text doesn't even
          have its real one until the convert, which runs just before this.

        Each object rises over the surface it rests on by ITS OWN pair (see
        _step_over and _STEP_PER_OBJECT), so nothing rises more than it needs.
        A border doesn't rise at all: it stays at the height of what it wraps
        and grows in place (geometry.border_lift). And whatever merely shares
        space gets separated by microns (_COPLANAR_OFFSET) without spending a
        level."""
        if not self._stacked:
            return
        levels, below, graze, walls = resolve(self._surfaces)
        n = len(self._surfaces)
        # What was granted and what role, per footprint: one node may have
        # produced several objects (a fill and its band, a text block split by
        # glyphs) and they share a height, so the largest of their bevels wins.
        granted = [0.0] * n
        is_text = [False] * n
        for obj, idx, text, _border in self._stacked:
            if not (0 <= idx < n):
                continue
            got = granted_bevel(obj)
            if got > granted[idx]:
                granted[idx] = got
            if text:
                is_text[idx] = True
        if not _STEP_PER_OBJECT:
            # Reverse gear (the 0.71.0 model): the largest granted bevel on a
            # level sets the step for the whole level, so a level comes out flat
            # from one end of the port to the other. It fell out of use because
            # an icon's step ended up being set by the roundest shape on its
            # level anywhere on the screen: on role-templates, half of level 2's
            # 132 shapes needed not one micron and rose the logo's 2 mm.
            per_level: Dict[tuple, float] = {}
            for i in range(n):
                key = (levels[i], is_text[i])
                if granted[i] > per_level.get(key, 0.0):
                    per_level[key] = granted[i]
            granted = [per_level.get((levels[i], is_text[i]), 0.0)
                       for i in range(n)]
        # One pass in draw order: every edge in `below` runs from whatever is
        # painted first to whatever is painted later (stacking.resolve).
        z = [0.0] * n
        for i in range(n):
            lift = 0.0
            if below[i]:
                base = max(z[j] for j in below[i])
                surface = self._surfaces[i]
                if surface is not None and surface.is_border:
                    # It keeps what it wraps, plus the coplanar microns. A
                    # border grows forwards and leaves its back FLUSH with its
                    # content (geometry.border_lift), so it never pokes out
                    # behind. But "flush" is two faces on
                    # one plane, and from behind that is a z-buffer tie: in
                    # `event details` the five container borders and the screen's
                    # background all landed at exactly z = -0.01 and the outline
                    # of each one was visible. Adding the offset pushes the
                    # border's back INTO the solid, so it still does not poke out
                    # and stops sharing a plane. Same number and same problem as
                    # 0.74.0 on the top faces and 0.75.0 on the walls; the back
                    # was the surface the sweep had missed.
                    lift = base + _COPLANAR_OFFSET
                else:
                    lift = base + self._step_over(granted[i], is_text[i])
            if graze[i]:
                # shares space without resting: microns, and never below what
                # its level entitles it to
                lift = max(lift, max(z[j] for j in graze[i]) + _COPLANAR_OFFSET)
            z[i] = lift
        # Both failures are counted and reported at the end. Staying quiet about
        # them is a failure mode that already bit once: `bp.co` was
        # written per component, it failed because in the mock it was a tuple,
        # and the except ate it. An object that does not rise its step is
        # indistinguishable by eye from one that was not supposed to.
        failed_shrink = failed_lift = 0
        for obj, idx, _text, border in self._stacked:
            if not (0 <= idx < n):
                continue
            try:
                # The band of a shape with both fill and stroke does not shrink
                # either, for the same reason as a lone border: its thickness is
                # the design.
                if any(walls[idx]) and not border:
                    self._shrink_off_walls(obj, walls[idx])
            except (AttributeError, TypeError, IndexError, ReferenceError):
                failed_shrink += 1
            lift = z[idx]
            if abs(lift) < 1e-12:
                continue
            # By the DELTA, not by setting z: whatever else moved the object in
            # Z (a border's half lift, the GN mode's centring) stays put.
            try:
                obj.location.z += lift
            except (AttributeError, TypeError, IndexError, ReferenceError):
                failed_lift += 1
        if failed_lift:
            self.stats.warnings.append(
                f"{failed_lift} object(s) couldn't be moved in Z, so they sit "
                "flat against what they overlap instead of stacking over it."
            )
        if failed_shrink:
            self.stats.warnings.append(
                f"{failed_shrink} object(s) couldn't be shrunk off the walls "
                "they share, which may show as flicker on those faces."
            )

    def restack_surface(self, node) -> None:
        """Re-register a node's footprint because its geometry just changed.

        The footprint is registered while walking the tree (stack_z), before the
        object is built, and everything the stacking decides reads it: who
        touches whom, who goes on top, and which walls two shapes share. When a
        clip is cut into the vectors the shape stops being the one that was
        registered, so this puts the cut one in its place (a panel that ends
        exactly on the frame's wall once cut still has to shrink off it like
        anything else contained)."""
        slot = getattr(self, "_stack_slot", None)
        if not slot:
            return
        try:
            self._surfaces[slot[0]] = surface_of(node)
        except (IndexError, TypeError, AttributeError) as exc:
            # If this fails, the stacking goes on looking at the shape from
            # BEFORE the cut, which is exactly the bug 0.76.1 closed. Staying
            # quiet leaves the symptom (a wall that does not shrink) with no
            # visible cause.
            self.stats.warnings.append(
                f"Couldn't re-register '{getattr(node, 'name', '?')}' after "
                f"clipping it ({exc}) — its stacking uses the shape it had "
                "before the cut."
            )

    def _clip_on_stack(self, clip_subpaths) -> bool:
        """Is this exact clip shape already one of the ones we're inside?
        Compared by geometry, because the two that arrive doubled are the same
        rectangle reached by different routes and share no name or id."""
        sig = subpaths_signature(clip_subpaths)
        return any(subpaths_signature(subs) == sig
                   for _, _, _, subs in self._clip_stack if subs)

    def stack_z(self, layer_i: int, node) -> float:
        """Register this node's footprint and return its height so far, which
        is zero: the levels are handed out at the end (_refit_stack_heights),
        because a shape's level depends on shapes that haven't been walked
        yet. Nothing during the build reads the height."""
        self._surfaces.append(surface_of(node))
        is_text = isinstance(node, TextNode) or getattr(node, "is_text", False)
        # Left for _link to pick up: one node can produce several objects (a
        # fill and its band, a text block split per glyph) and they all share
        # this footprint, which is what the refit wants.
        self._stack_slot = (len(self._surfaces) - 1, is_text)
        return 0.0

    # -- objects -----------------------------------------------------------

    def _link(self, obj, collection, footprint=None, needs_clip=True,
              is_border=False, shape=None):
        collection.objects.link(obj)
        # Every object of the port is marked HERE, the one place they all
        # pass through. Not `ai2b`: on an OBJECT that tag means helper (clip
        # solid, stroke profile) and the tests filter on it. Until now a port's
        # own objects carried nothing, so a replace could not tell them from
        # whatever the user had parked in the collection (auditoría sep 2026,
        # 1.3). The filter itself waits for Pit's answer; the tag does not.
        obj["ai2b_port"] = True
        # Non-destructive clip: a GN Clip Boolean modifier per container this
        # object sits under (the mask). The object's own geometry stays whole.
        # `footprint` is the box the finished object covers in document units;
        # given it, a clip that would cut nothing is skipped entirely. Without
        # it (live text, whose glyphs have no box until Blender lays them out)
        # the clip is kept, which is the safe answer. `shape` is that same
        # geometry as an outline: the box is the cheap answer and carries most
        # of a screen, the outline settles what bleeds to a rounded edge, where
        # a box with square corners can never say yes.
        self._apply_clip_modifiers(obj, footprint=footprint,
                                   needs_clip=needs_clip, shape=shape)
        idx, is_text = self._stack_slot
        self._stacked.append((obj, idx, is_text, is_border))
        self.new_objects.append(obj)

    # -- structure ----------------------------------------------------------

    def _frame_paint_name(self, obj, role: str, pen: float = 0.0,
                          side_band: bool = False, bbox=None):
        """Give the frame's own paint the frame's name.

        A frame's background and border come out of Figma as anonymous
        rectangles — "Rect 1" and "Rect 2" — which say nothing in the
        outliner. They're recognisable by geometry: their outline sits on the
        frame's box. That's the same test that keeps a border out of its own
        clip, and it needs the same allowance, because a border that arrives
        as a live stroke sits half a pen inside the box.

        Only the FIRST fill that lands on the box takes the name. Figma draws
        a frame's own background before its content, so that first one is the
        background; a full-bleed child behind it keeps the name
        the designer gave it."""
        stack = getattr(self, "_frame_stack", None)
        if not stack:
            return
        obj_bb = bbox if bbox is not None else _obj_xy_bbox(obj)
        if obj_bb is None:
            return
        for frame in reversed(stack):  # innermost frame first
            # The allowance covers the two ways the frame's own paint sits
            # off its box: a live border runs half a pen inside it, and a
            # background we shrank to meet its border ends a pen short.
            tol = 6.0 * self.scale + max(pen, 0.0) * self.scale
            if not _bbox_close(obj_bb, frame["box"], tol):
                # A border that only runs along one side is nowhere near the
                # box as a whole, but it lies on one of its edges end to end.
                if not (side_band
                        and any(e > 0.0 for e in _side_inset(
                            frame["box"], obj_bb, tol=0.5 * self.scale))):
                    continue
            if role == "fill":
                if frame["fill_claimed"]:
                    return
                frame["fill_claimed"] = True
                obj.name = f"{frame['name']}{_ROLE_SEP}Fill"
            else:
                obj.name = f"{frame['name']}{_ROLE_SEP}{role}"
            return

    def _doc_bbox_blender(self, bbox):
        """A document-space bbox in Blender XY. tp() flips y, so the corners
        swap sides and have to be re-ordered."""
        if not bbox:
            return None
        x0, y0 = self.tp((bbox[0], bbox[1]))
        x1, y1 = self.tp((bbox[2], bbox[3]))
        return (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))

    def _push_frame(self, group) -> bool:
        """Remember this frame so its own paint can take its name. True when
        something was pushed (the caller pops it)."""
        if not isinstance(group, GroupNode) or _is_generic_name(group.name):
            return False
        box = self._frame_box_blender(group)
        if box is None:
            return False
        self._frame_stack.append(
            {"box": box, "name": group.name, "fill_claimed": False})
        return True

    def _make_layer_collection(self, name: str, parent):
        """A sub-collection for a container that earned one. Blender keeps
        collection names unique on its own, same as objects."""
        col = bpy.data.collections.new(name)
        parent.children.link(col)
        return col

    def build_children(self, children, collection, layer_i: int, semantic=None):
        for child in children:
            # From here on the name is only ever read by Blender, so this is
            # where a paragraph-long text name gets cut down to something the
            # outliner can show. Everything that matches by name (the text
            # marking in payload.py) already ran.
            if isinstance(child, TextNode) or getattr(child, "is_text", False):
                child.name = short_name(child.name)
            if isinstance(child, (PathNode, ImageNode, TextNode)):
                # A nameless shape is named after the nearest ancestor
                # somebody named, plus what it is: "icon/export - Fill".
                # Nearest wins over furthest: the opposite order broke on
                # nested table cells.
                if semantic and _is_generic_name(child.name):
                    child.name = f"{semantic}{_ROLE_SEP}{_node_role(child)}"
            if isinstance(child, PathNode):
                if _is_invisible(child.style):
                    continue  # ghost shape (fill none, no stroke): skip silently
                self.build_path(child, collection, self.stack_z(layer_i, child),
                                inset=_border_inset(child, self._borders))
            elif isinstance(child, ImageNode):
                # A full-bleed image is the frame's background too, so it
                # gives way to the border like any other fill
                self.build_image(child, collection, self.stack_z(layer_i, child),
                                 inset=_border_inset(child, self._borders))
            elif isinstance(child, TextNode):
                self.build_text(child, collection, self.stack_z(layer_i, child))
            elif isinstance(child, GroupNode):
                sem = _semantic_of(child) or semantic
                # A container that groups more than one thing and isn't a
                # bare wrapper gets its own collection.
                # Everything else lends its name and spends no level.
                sub = collection
                if (getattr(self.settings, "layer_collections", False)
                        and _is_collection_container(child)):
                    sub = self._make_layer_collection(child.name, collection)
                pushed = False
                # A clip already on the stack is not pushed again. The same one
                # arrives twice on every port of a frame with rounded corners:
                # the sender sends the exported frame's own shape
                # (payload._apply_container_clip) and Figma also emits a
                # clipPath for it, so each object was getting two identical
                # Booleans and the Masks collection two identical solids
                # (measured on event details).
                if child.clip_subpaths and not self._clip_on_stack(child.clip_subpaths):
                    # The solid is only needed for the live Boolean. The stack
                    # entry goes on either way, because dropping the overflow
                    # (cull_overflow) works off the clip's SHAPE and nothing
                    # else — so it still happens if the solid can't be built
                    # (no bmesh, degenerate clip), and it can be tested offline.
                    # It may end up with no users at all when the overflow is
                    # dropped instead; _drop_unused_masks clears those.
                    clip_obj = self._make_clip_solid(child)
                    self._clip_stack.append(
                        (clip_obj, self._frame_box_blender(child),
                         child.name, child.clip_subpaths))
                    pushed = True
                # A frame we can put a box on: either the sender told us
                # (the exported frame) or the group clips its content, and
                # a clip is drawn on the frame's own box. Anything else is a
                # plain group, whose bbox is just the union of its children
                # and would hand its name to whatever happens to be biggest.
                framed = self._push_frame(child)
                try:
                    if self.settings.groups_as_one:
                        self.build_merged(child, sub, self.stack_z(layer_i, child))
                    else:
                        self.build_children(child.children, sub, layer_i, sem)
                finally:
                    if pushed:
                        self._clip_stack.pop()
                    if framed:
                        self._frame_stack.pop()

    def _drop_unused_masks(self):
        """Remove clip solids that no Boolean ended up pointing at.

        With the overflow dropped instead of masked, most clips lose every user
        (on a typical alert-details screen, 9 of 15 objects stop needing one), and a
        mask nobody reads is just a stray object in the outliner."""
        if not self.mask_objects:
            return
        used = set()
        for obj in self.new_objects:
            for mod in getattr(obj, "modifiers", []) or []:
                ng = getattr(mod, "node_group", None)
                if getattr(mod, "type", "") != 'NODES' or ng is None:
                    continue
                if _GN_CLIP_MOD_NAME not in getattr(ng, "name", ""):
                    continue
                for key in list(getattr(mod, "properties", None).inputs.keys()
                                if getattr(mod, "properties", None) else []):
                    try:
                        val = mod.properties.inputs[key]["value"]
                    except Exception:
                        continue
                    if val is not None and hasattr(val, "name"):
                        used.add(val.name)
        keep, dropped = [], set()
        for mask in self.mask_objects:
            if mask.name in used:
                keep.append(mask)
                continue
            try:
                data = mask.data
                dropped.add(id(mask))
                bpy.data.objects.remove(mask, do_unlink=True)
                if data is not None and not getattr(data, "users", 0):
                    bpy.data.meshes.remove(data)
            except (AttributeError, TypeError, ReferenceError, RuntimeError):
                dropped.discard(id(mask))
                keep.append(mask)
        self.mask_objects = keep
        # And if none of them survived, the group itself is an empty folder in
        # the outliner (e.g. a fixture whose only shape needs no clip).
        if self._masks_col is not None and not list(self._masks_col.objects):
            try:
                self.root_col.children.unlink(self._masks_col)
                bpy.data.collections.remove(self._masks_col)
            except (AttributeError, TypeError, RuntimeError, ReferenceError):
                pass
            self._masks_col = None
        if not dropped:
            return
        # The per-frame batches hold their own list of masks, and parenting
        # walks it afterwards: a removed object left in there raises
        # ReferenceError (found by the first live run).
        self._frame_batches = [
            batch[:6] + ([m for m in batch[6] if id(m) not in dropped],)
            for batch in self._frame_batches
        ]

    def _settle_late_clips(self):
        """Decide the clips of LIVE text now that Blender has laid it out.

        A FONT has no glyph geometry until it is evaluated, so during the build
        there is no box to ask "does this clip cut anything". Estimating it does
        not work: the estimate assumes an average advance of 0.62 em per
        character and comes out 1.1 to 1.75 times too wide on a real port, so
        every headline that fills its frame looked like it overflowed and kept a
        mask it did not need.

        So the modifier is not added during the build, it is added here — and
        the order matters, because a Boolean already attached would make the
        object measure as CLIPPED and then everything looks like it fits.

        One `view_layer.update()` for the whole port, and only when there is
        live text at all: with "Outline text" on, which is the usual way, this
        list is empty and nothing is evaluated."""
        if not self._late_clips:
            return
        ng = _ensure_gn_clip_group(self.stats)
        if ng is None:
            return
        ident = _clip_input_identifier(ng)
        self.context.view_layer.update()
        for obj, clip_obj, clip_subpaths in self._late_clips:
            if clip_obj is None:
                continue
            box = self._doc_box_of(obj)
            if box is not None and rect_inside_subpaths(box, clip_subpaths):
                self.stats.clips_skipped += 1
                continue
            mod = obj.modifiers.new(_GN_CLIP_MOD_NAME, 'NODES')
            if mod is None:
                continue
            mod.node_group = ng
            if not _mod_input_set(mod, ident, clip_obj):
                obj.modifiers.remove(mod)
                self._note_gn_input_failures([f"Clip ({ident})"])

    def _doc_box_of(self, obj):
        """The box an object really occupies, back in DOCUMENT units.

        `tp` maps document space to Blender's ((x - ox) * s, (oy - y) * s), so
        the way back is exact and this compares against the same numbers the
        parser produced."""
        if self.scale == 0.0:
            return None
        try:
            from mathutils import Vector
            corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
        except (AttributeError, ImportError, TypeError):
            # Outside Blender there is no laid out text to measure anyway, and
            # no answer is the safe one: the clip stays.
            return None
        if not corners:
            return None
        xs = [c[0] / self.scale + self.ox for c in corners]
        ys = [self.oy - c[1] / self.scale for c in corners]
        return (min(xs), min(ys), max(xs), max(ys))

    def _grow_masks_by_bevel(self):
        """In native mode the mask grows by the container's bevel.

        Without Geometry Nodes there is no compensation: a curve
        bevels OUTWARD, so every shape ends up its bevel radius past the design
        edge, the container's own paint included — and that paint is exempt from
        its own clip, so the container you SEE is that much bigger while the
        mask stays on the design edge. Anything reaching the edge got cut short
        of the container's own rim.

        In GN mode there is nothing to do: Mesh Bevel cuts inward, so the design
        edge is the edge."""
        if getattr(self.settings, "use_geometry_nodes", False):
            return
        for mask in self.mask_objects:
            subs = self._mask_shapes.get(mask)
            grow = self._frame_paint_bevel.get(id(subs), 0.0) if subs else 0.0
            if not subs or grow <= 0.0:
                continue
            span = float(mask.get("ai2b_clip_span", 0.0) or 0.0)
            half = clip_solid_half_height(port_z_reach(self.new_objects,
                                                      self.settings), span)
            # The bevel is in Blender units and the shape in document ones.
            me = clip_solid_mesh(mask.data.name, offset_subpaths(subs, grow / self.scale),
                                 self.tp, half_height=half)
            if me is None:
                continue
            scale_inward([(v, "co") for v in me.vertices], (True, True),
                         CLIP_COPLANAR_INSET)
            old = mask.data
            mask.data = me
            me["ai2b"] = True
            if old.users == 0:
                bpy.data.meshes.remove(old)

    def _fit_mask_heights(self):
        """Make every clip solid tall enough to swallow the content it cuts.

        Called once all objects are placed, because that is the earliest moment
        the port's z reach exists: an object's height is its own z (which the
        stacking decided, level by level) plus its extrude, bevel and lift. A
        clip that is shorter than that doesn't clip — it mangles, because the
        intersect starts cutting through the lid instead of the sides."""
        if not self.mask_objects:
            return
        reach = port_z_reach(self.new_objects, self.settings)
        for mask in self.mask_objects:
            try:
                span = float(mask.get("ai2b_clip_span", 0.0) or 0.0)
            except (AttributeError, TypeError, ValueError):
                span = 0.0
            set_solid_half_height(mask, clip_solid_half_height(reach, span))

    def _rescue_null(self, col, key: str):
        """Before wiping a port, take its null OUT of the collection and keep
        it alive: re-porting a screen you had moved, rotated
        or scaled by its null should not throw that away. The Empty survives
        with its transform, animation and constraints; the new geometry gets
        parented to the same object."""
        def find(c):
            for obj in list(c.objects):
                if obj.get("ai2b_null") == key:  # a copy has lost its mark
                    return obj
            for child in c.children:
                found = find(child)
                if found is not None:
                    return found
            return None

        null = find(col)
        if null is None:
            return None
        users = list(getattr(null, "users_collection", []) or [])
        for c in users:
            try:
                c.objects.unlink(null)
            except (RuntimeError, ValueError):
                pass
        if not users:
            # mocks and older APIs: unlink from the collection we know
            try:
                col.objects.unlink(null)
            except (RuntimeError, ValueError, AttributeError):
                pass
        # Nobody lets go of the null: the port's children are about to be
        # removed, and whatever the user hung from it stays, in the port's
        # collection or out of it. Until 24-12-2026 the ones outside lost
        # their parent, and jumped.
        self._reused_nulls[key] = null
        return null

    def _remove_previous(self, root_name: str, key: str):
        """Replace semantics: wipe the collection tree of a previous import of
        the SAME content. Identity is the ai2b_key custom prop (Figma node ids
        or file path); pushing different objects never replaces each other."""
        col = _latest_port(key)
        if col is None:
            col = bpy.data.collections.get(root_name)
            if col is not None and col.get("ai2b_key") not in (None, key):
                return  # same name but different content: keep it
        if not col:
            return

        # Audit Sep 2026, 1.3: a replace used to take EVERYTHING in the tree,
        # including a camera or a light the user had parked in the port's
        # collection. Now only what Porter built goes, and the rest moves up
        # to the collection that holds the port (`_park_foreign`). A port
        # built before 0.80.1 has no `ai2b_port` on anything, so its objects
        # cannot be told from the user's: that tree is wiped whole, as
        # before. Otherwise its own objects would survive as "the user's"
        # and every re-port of an old port would duplicate the screen.
        tree = []

        def walk(c):
            tree.extend(c.objects)
            for child in c.children:
                walk(child)

        walk(col)
        tree = list(dict.fromkeys(tree))  # an object can be linked twice
        legacy = not any(o.get("ai2b_port") for o in tree)
        # A duplicate carries our marks too: it loses them here, and is the
        # user's from now on.
        for copy in duplicates(tree):
            disown(copy)
        foreign = [] if legacy else [o for o in tree if not _made_by_port(o)]

        self._worn[key] = worn_materials(col)
        # keep the user's transformed null alive
        self._rescue_null(col, key)

        _restart_rendered_views()
        # The whole tree is gathered and removed IN ONE GO. One at a time cost
        # 8.05 ms per object in a 900-object scene (measured directly),
        # because every `remove` remaps references across the whole file:
        # replacing a 900-object port took some 7 seconds, and the price grew
        # with whatever was already in the scene rather than with what is being
        # removed. The same 840 objects and 294 collections with `batch_remove`:
        # 78 ms. And Update is the normal gesture when iterating a design, so it
        # is the path travelled most often.
        cols, objs = [], []

        def gather(c):
            cols.append(c)
            for child in list(c.children):
                gather(child)
            objs.extend(c.objects)

        gather(col)
        if foreign:
            objs = [o for o in objs if o not in foreign]
            self._park_foreign(foreign, col, cols, objs)
        # A clip solid or a profile that something outside this port reads (a
        # duplicate, another screen of the same push) stays. Its collection
        # goes, so it is in none: out of the way, still read, still on the null.
        if any(o.get("ai2b") for o in objs):
            going = set(objs)
            used = helpers_in_use(
                o for o in bpy.data.objects.values() if o not in going)
            objs = [o for o in objs if o not in used]
        # The datablocks are looked at AFTER the objects are gone, which is when
        # `users` tells the truth. One used by something outside the tree keeps
        # its users and survives, exactly as before.
        datas = list(dict.fromkeys(o.data for o in objs if o.data is not None))
        _batch_remove(objs)
        kinds = (bpy.types.Curve, getattr(bpy.types, "Mesh", ()))
        _batch_remove([d for d in datas
                       if isinstance(d, kinds) and d.users == 0])
        _batch_remove(cols)
        self._purge_orphans()
        # Materials are NOT purged here but after the new port is built
        # (`run`): one only this port used has no users right now, and
        # purging it would lose what the user adjusted in Blender. Left
        # alive, the new build finds it by its colour identity and reuses it.
        self._purge_materials = True

    def _park_foreign(self, foreign, col, cols, doomed):
        """Move the user's objects out of a port tree that is about to be
        wiped, into the collection that holds the port (the scene root if
        none does). An object parented to something that is about to go is
        unparented keeping where it is in the world. The world transform is
        only kept where the API has `matrix_world`: the mock has none, so
        that half is not covered by the suite."""
        target = None
        for c in bpy.data.collections.values():
            if col in list(c.children):
                target = c
                break
        if target is None:
            target = self.context.scene.collection
        for obj in foreign:
            if target not in list(getattr(obj, "users_collection", []) or []):
                target.objects.link(obj)
            for c in cols:
                if obj in list(c.objects):
                    c.objects.unlink(obj)
            if obj.parent is not None and obj.parent in doomed:
                world = getattr(obj, "matrix_world", None)
                world = world.copy() if world is not None else None
                obj.parent = None
                if world is not None:
                    obj.matrix_world = world

    @staticmethod
    def _purge_orphan_materials():
        """After the new port is built, remove OUR materials that nothing uses
        anymore: the ones whose colour left the design. Run after the build,
        not in `_remove_previous`, so a re-port keeps the materials the user
        adjusted (03-12-2026). Only touches what this addon created (custom
        prop 'ai2b'); one the user assigned elsewhere keeps its users. A copy
        the user made carries our props too, but not the name we gave."""
        for mat in list(bpy.data.materials.values()):
            if (mat.get("ai2b") and mat.users == 0
                    and mat.get("ai2b_name", mat.name) == mat.name):
                bpy.data.materials.remove(mat)

    @staticmethod
    def _purge_orphans():
        """After a replace, remove OUR images, stroke profiles and node groups
        that nothing uses anymore, so re-imports never accumulate .001
        duplicates. Materials wait until after the build
        (`_purge_orphan_materials`). Only touches datablocks this addon
        created (custom prop 'ai2b')."""
        # Helpers an earlier replace left in no collection because something
        # still read them (_remove_previous), once nothing does.
        loose = [o for o in bpy.data.objects.values()
                 if o.get("ai2b") and not o.users_collection]
        if loose:
            used = helpers_in_use(bpy.data.objects.values())
            loose = [o for o in loose if o not in used]
            datas = list(dict.fromkeys(o.data for o in loose if o.data is not None))
            _batch_remove(loose)
            _batch_remove([d for d in datas if d.users == 0])
        for img in list(bpy.data.images.values()):
            if img.get("ai2b") and img.users == 0:
                bpy.data.images.remove(img)
        for cu in list(bpy.data.curves.values()):
            if cu.get("ai2b") and cu.users == 0:
                bpy.data.curves.remove(cu)  # orphaned stroke profiles
        groups = getattr(bpy.data, "node_groups", None)
        if groups is not None:
            for ng in list(groups.values()):
                if ng.get("ai2b") and ng.users == 0:
                    groups.remove(ng)  # appended GN asset nothing uses anymore

    def _origin_to_geometry(self, obj):
        """Move the object's origin to its geometry's bbox center: leaving
        everything at 0,0 makes scaling a mess. The data shifts
        by -center and the object moves to +center: world position intact,
        transforms now pivot on the object itself. FONT objects already
        carry their position in the location.

        Until 0.54.0 gradient-filled objects were left at the origin,
        because the gradient material mapped absolute document coordinates
        in OBJECT space and moving the origin slid the gradient. Gradients
        now read the object's own box (Texture Coordinate -> Generated), so
        they travel with it and there's nothing left to exempt."""
        if obj.type == 'FONT':
            return
        xs: List[float] = []
        ys: List[float] = []
        if obj.type == 'CURVE':
            for sp in obj.data.splines:
                for bp in sp.bezier_points:
                    xs.append(bp.co[0])
                    ys.append(bp.co[1])
        elif obj.type == 'MESH':
            for v in obj.data.vertices:
                xs.append(v[0] if isinstance(v, (tuple, list)) else v.co[0])
                ys.append(v[1] if isinstance(v, (tuple, list)) else v.co[1])
        if not xs:
            return
        cx = (min(xs) + max(xs)) / 2.0
        cy = (min(ys) + max(ys)) / 2.0
        if obj.type == 'CURVE':
            for sp in obj.data.splines:
                for bp in sp.bezier_points:
                    bp.co = (bp.co[0] - cx, bp.co[1] - cy, bp.co[2])
                    bp.handle_left = (bp.handle_left[0] - cx,
                                      bp.handle_left[1] - cy, bp.handle_left[2])
                    bp.handle_right = (bp.handle_right[0] - cx,
                                       bp.handle_right[1] - cy, bp.handle_right[2])
        else:
            try:
                for v in obj.data.vertices:
                    v.co = (v.co[0] - cx, v.co[1] - cy, v.co[2])
            except (AttributeError, TypeError):
                obj.data.vertices = [
                    (v[0] - cx, v[1] - cy, v[2]) for v in obj.data.vertices
                ]
        obj.location.x += cx
        obj.location.y += cy

    def _set_curve_texspace(self, obj):
        """Pin the curve's texture space to its own box.

        Gradient materials read Texture Coordinate -> Generated, which comes
        from the data's texture space. Blender's AUTO texspace for curve
        data reports the half-extent plus one metre (measured in 5.2: a
        100x50 mm rectangle comes back as 1.05 x 1.025), so at design scale
        a gradient collapsed to a near-constant colour. Geometry Nodes
        doesn't go through this — it derives Generated from the mesh it
        produces — which is why the two modes disagreed until this was set.

        Pinned to the same box materials.py normalized the gradient against:
        the control points for a fill, and the swept ribbon for a stroke
        (which curves.py leaves in ai2b_gen_box, because a stroke's control
        points say nothing about its width — a straight line's would be flat
        and Generated collapsed the gradient onto a 0.1 mm band)."""
        if obj.type != 'CURVE' or getattr(obj, "data", None) is None:
            return
        box = obj.get("ai2b_gen_box")
        if box:
            # document units -> the object's own local space (no rotation or
            # scale on our objects, so subtracting the location is enough)
            p0 = self.tp((box[0], box[1]))
            p1 = self.tp((box[2], box[3]))
            lo_x, hi_x = sorted((p0[0], p1[0]))
            lo_y, hi_y = sorted((p0[1], p1[1]))
            xs = [lo_x - obj.location.x, hi_x - obj.location.x]
            ys = [lo_y - obj.location.y, hi_y - obj.location.y]
        else:
            xs, ys = [], []
            for sp in obj.data.splines:
                for bp in sp.bezier_points:
                    xs.append(bp.co[0])
                    ys.append(bp.co[1])
        if not xs:
            return
        cx = (min(xs) + max(xs)) / 2.0
        cy = (min(ys) + max(ys)) / 2.0
        # Half-extents, never zero: our curves are flat, so Z would be, and
        # a zero axis divides by zero when Generated is computed.
        sx = max((max(xs) - min(xs)) / 2.0, 1e-4)
        sy = max((max(ys) - min(ys)) / 2.0, 1e-4)
        try:
            obj.data.use_auto_texspace = False
            obj.data.texspace_location = (cx, cy, 0.0)
            obj.data.texspace_size = (sx, sy, 1e-4)
        except (AttributeError, TypeError):
            pass  # older/newer API, or a mock without texture space

    def _frame_box_blender(self, group):
        """The wrapper's own box in Blender XY, for the build-side own-paint
        exemption: an object whose bbox lands on this box is the frame's own
        fill/stroke and must not be clipped (R4). Uses the frame_box the sender
        gave (payload), or falls back to the clip shape's bounds for a parser
        <g> clip that has no sender box."""
        fb = getattr(group, "frame_box", None)
        if fb is not None:
            x, y, w, h = fb
            pts = [self.tp((x, y)), self.tp((x + w, y)),
                   self.tp((x + w, y + h)), self.tp((x, y + h))]
        else:
            pts = [self.tp(a.co) for sp in (group.clip_subpaths or [])
                   for a in sp.anchors]
        if not pts:
            return None
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        return (min(xs), min(ys), max(xs), max(ys))

    def _exclude_from_view_layer(self, col):
        """Set a collection's 'Exclude from View Layer' checkbox (its
        layer_collection.exclude). Used to collapse the Masks group out of the
        way with one toggle, without disabling the objects individually.

        Matched by IDENTITY, not by name: with layer collections on, the port
        carries whatever the designer named their layers, and one of them
        being called "Masks" would otherwise get excluded instead of ours."""
        if col is None:
            return
        vl = getattr(self.context, "view_layer", None)
        root = getattr(vl, "layer_collection", None) if vl else None
        if root is None:
            return

        def find(lc):
            if getattr(lc, "collection", None) is col:
                return lc
            for ch in getattr(lc, "children", []) or []:
                found = find(ch)
                if found is not None:
                    return found
            return None

        try:
            lc = find(root)
            if lc is not None:
                lc.exclude = True
        except (AttributeError, TypeError):
            pass

    def _design_center(self, node):
        """Centre of what this frame actually covers, in Blender coords.
        Taken from the DESIGN bounds (the union of the node footprints in
        document space), not from the objects' origins: an origin sits at
        the centre of its own shape, so the spread of origins is narrower
        than the artwork and put the null off-centre."""
        bbox = _subtree_footprint(node)
        if bbox is None:
            return None
        x0, y0, x1, y1 = bbox
        return self.tp(((x0 + x1) / 2.0, (y0 + y1) / 2.0))

    def _parent_keeping_transform(self, pairs):
        """Parent each group of helpers to its null, in register with the
        frame's own objects. Those had the design point the null stands for
        taken off their location (_make_null); a helper's data sits at absolute
        import coords, so it needs the same shift, as matrix_parent_inverse.

        Not the inverse of the null's world matrix, which is what it was until
        23-12-2026. For a null just created it is the same thing; for one the
        user had moved, rotated or scaled before an Update it pinned the clip
        solids to the old place while the content followed the null, and the
        Boolean cut the screen (half a panel gone on port-01, moved 350 mm)."""
        for null, objs in pairs:
            if null is None:
                continue
            for obj in objs:
                if obj.parent is not None:
                    continue
                obj.parent = null
                x, y = self._null_origin[null.name]
                obj.matrix_parent_inverse = Matrix(((1.0, 0.0, 0.0, -x),
                                                    (0.0, 1.0, 0.0, -y),
                                                    (0.0, 0.0, 1.0, 0.0),
                                                    (0.0, 0.0, 0.0, 1.0)))

    def _frame_span(self, node) -> Optional[float]:
        """Longer side of what this frame covers, in document units — the
        measure the null sizes itself by (see _null_arm_factor)."""
        bbox = _subtree_footprint(node)
        if bbox is None:
            return None
        side = max(bbox[2] - bbox[0], bbox[3] - bbox[1])
        return side if side > 0.0 else None

    def _make_null(self, name: str, objs: list, collection, size_factor: float,
                   key: Optional[str] = None, center=None,
                   span: Optional[float] = None):
        """One Empty at the center of these objects, with them parented to
        it and their world position preserved. On overwrite, the previous
        null of this same port is REUSED: its transform,
        animation and constraints survive, so re-porting a screen you had
        placed in the scene keeps it exactly where you put it."""
        if not objs:
            return None
        if center is not None:
            cx, cy = center
        else:  # fallback: centre of the objects' origins
            xs = [o.location.x for o in objs]
            ys = [o.location.y for o in objs]
            cx = (min(xs) + max(xs)) / 2.0
            cy = (min(ys) + max(ys)) / 2.0
        empty = self._reused_nulls.pop(key, None) if key else None
        reused = empty is not None
        if not reused:
            empty = bpy.data.objects.new(name, None)
            empty.location.x = cx
            empty.location.y = cy
        else:
            self._kept_nulls.add(empty.name)
        self._null_origin[empty.name] = (cx, cy)
        try:
            empty.empty_display_type = 'PLAIN_AXES'
            # Sized by the frame's own longer side, not by
            # the whole push: the same screen used to get a different null
            # depending on what else was selected. Factor ramps down for
            # bigger frames — see _null_arm_factor.
            if span:
                span_mm = span * self.scale * 1000.0
                empty.empty_display_size = span * self.scale * _null_arm_factor(span_mm)
            else:  # no footprint (loose text-only port): old behaviour
                empty.empty_display_size = (
                    max(self.doc.width, 10.0) * self.scale * size_factor)
        except AttributeError:
            pass
        if key:
            empty["ai2b_null"] = key
        collection.objects.link(empty)
        for obj in objs:
            if obj.parent is None and obj is not empty:
                obj.parent = empty
                # children sit relative to the design center; a reused null
                # keeps the user's placement and carries them along
                obj.location.x -= cx
                obj.location.y -= cy
        self.new_objects.append(empty)
        return empty

    def _push_top_clip(self, group) -> bool:
        """Honour a clip sitting on the TOP-LEVEL group, which until 0.77.18
        was lost: _build_top_level descends straight into a frame's children, so
        the stack never saw the frame's own clip. Same push build_children does
        one level down; the caller pops it.

        It only ever fires on a hand-imported SVG. Through the sender the layer
        never carries the clip itself — `payload._apply_container_clip` puts it
        on a wrapper group it creates around the children — so the port path
        can't reach this.

        What it was costing: a loose SVG of a square-cornered frame clipped
        nothing at all. A rounded one did clip, but by luck, because Figma emits
        that same clipPath twice and the deeper copy survived (measured on
        `event details`: one at level 1, lost, and one at level 3, honoured)."""
        if not isinstance(group, GroupNode):
            return False
        subs = getattr(group, "clip_subpaths", None)
        if not subs or self._clip_on_stack(subs):
            return False
        self._clip_stack.append((self._make_clip_solid(group),
                                 self._frame_box_blender(group),
                                 group.name, subs))
        return True

    def _build_top_level(self, doc_name, doc_key, multi_frame) -> None:
        """One collection per top-level frame, each with its own identity.

        Every top-level frame is an INDEPENDENT port: its own
        collection at scene level, its own identity (the sender's node id) and
        its own null. No wrapper collection, no parent null over the screens —
        and Overwrite replaces exactly the screens you re-port, one by one.
        """
        layer_i = 0
        self.root_col = None
        for child in self.doc.children:
            self.stats.parents.append(child.name)
            before = len(self.new_objects)
            mbefore = len(self.mask_objects)
            if multi_frame and isinstance(child, GroupNode):
                fname = child.name
                fkey = getattr(child, "key", None) or f"{doc_key}:{fname}"
                if self.settings.replace_existing:
                    self._remove_previous(fname, fkey)
                fcol = bpy.data.collections.new(fname)
                _mark_port(fcol, fkey)
                self.context.scene.collection.children.link(fcol)
                if self.root_col is None:
                    self.root_col = fcol  # helpers (profiles/masks) live here
                framed = self._push_frame(child)
                clipped = self._push_top_clip(child)
                try:
                    self.build_children(child.children, fcol, layer_i,
                                        _semantic_of(child))
                finally:
                    if clipped:
                        self._clip_stack.pop()
                    if framed:
                        self._frame_stack.pop()
                self._frame_batches.append(
                    (fname, fcol, self.new_objects[before:], fkey,
                     self._design_center(child), self._frame_span(child),
                     self.mask_objects[mbefore:]))
                layer_i += 1
            else:
                if self.root_col is None:
                    # A single top-level frame gets a collection named after IT
                    # (the layer name), not the document; truly loose
                    # top-level shapes fall back to the document name.
                    col_name = child.name if isinstance(child, GroupNode) else doc_name
                    if self.settings.replace_existing:
                        self._remove_previous(col_name, doc_key)
                    self.root_col = bpy.data.collections.new(col_name)
                    _mark_port(self.root_col, doc_key)
                    self.context.scene.collection.children.link(self.root_col)
                framed = self._push_frame(child)
                clipped = self._push_top_clip(child)
                try:
                    if isinstance(child, GroupNode):
                        self.build_children(child.children, self.root_col,
                                            layer_i, _semantic_of(child))
                    else:
                        self.build_children([child], self.root_col, layer_i)
                finally:
                    if clipped:
                        self._clip_stack.pop()
                    if framed:
                        self._frame_stack.pop()
                self._frame_batches.append(
                    (self.root_col.name, self.root_col, self.new_objects[before:],
                     doc_key, self._design_center(child), self._frame_span(child),
                     self.mask_objects[mbefore:]))
                layer_i += 1

        if self.root_col is None:  # empty document
            self.root_col = bpy.data.collections.new(doc_name)
            _mark_port(self.root_col, doc_key)
            self.context.scene.collection.children.link(self.root_col)

    def _finalise_objects(self) -> None:
        """Everything that needs every object to exist first, in order.

        The order is not free: the convert has to run before the heights,
        because outlined text does not have its real granted bevel until then,
        and the origins have to run after every conversion and before any
        parenting.
        """
        if not self.settings.import_text:
            self._convert_texts_to_outlines()
        # Heights from the bevels actually granted, now that every object has
        # one (outlined text gets its real one in the convert above).
        self._refit_stack_heights()
        for obj in self.new_objects:
            self._origin_to_geometry(obj)
            self._set_curve_texspace(obj)
        # Live text decides its clips here, with its real box: before dropping
        # the masks nobody reads, and before growing and refitting them.
        self._settle_late_clips()
        self._drop_unused_masks()
        self._grow_masks_by_bevel()
        self._fit_mask_heights()

    def _parent_helpers(self, first_null) -> None:
        """Hang the profiles and the leftover masks off the port's first null.

        Only the helpers SHARED between frames end up here: a clip solid born
        inside a frame already travels with that frame's null (see
        _parent_keeping_transform). A stroke profile can sit anywhere, because
        `bevel_object` reads the profile curve's data and not its transform.
        """
        helpers = [o for o in self.profile_objects + self.mask_objects
                   if o.parent is None]
        if not helpers or first_null is None:
            return
        self._parent_keeping_transform([(first_null, helpers)])

    def _create_nulls(self, multi_frame) -> None:
        """One null per port/screen, and no null above them.

        Named "driver - <frame>": the null drives the screen, and calling
        it after the layer keeps it distinct from the frame's own geometry,
        which is also named after the frame.
        """
        first_null = None
        new_null = None
        frame_nulls = []   # (null, masks of that frame)
        for (fname, fcol, fobjs, fkey, fcenter, fspan,
             fmasks) in self._frame_batches:
            reused = fkey in self._reused_nulls
            null = self._make_null(f"driver - {fname}", fobjs, fcol, 0.25,
                                   key=fkey, center=fcenter, span=fspan)
            if null is not None:
                if first_null is None:
                    first_null = null
                if not reused:
                    new_null = null
                frame_nulls.append((null, fmasks))
        # A clip solid must travel with the SCREEN IT CLIPS, not with the first
        # null of the push: its Boolean does honour the mask's
        # transform, so a mask left behind while its content moves re-cuts the
        # geometry — moving a screen 350 mm clipped it away entirely, measured
        # live.
        self._parent_keeping_transform(frame_nulls)
        self._parent_helpers(first_null)
        # A single-frame port pivots on the world origin: move its (new) null to
        # 0,0 AFTER everything is parented, so content and helpers travel with
        # it and stay aligned (the 1 mm offset was the frame's
        # render-bounds shift). A reused null keeps where the user put it;
        # multi-frame keeps each frame's own place.
        if new_null is not None and not multi_frame:
            new_null.location = (0.0, 0.0, 0.0)

    def _apply_unit_scale(self) -> None:
        """Metres to scene units, where the scene's Unit Scale is not 1. The
        last thing done to the port, and the only one that knows: see rescale."""
        k = units_per_metre(self.context.scene)
        if k != 1.0:
            rescale_port(
                self.new_objects + self.mask_objects + self.profile_objects,
                k, self._kept_nulls)

    def _settle_materials(self) -> None:
        """Note what each object was given, and give back what the user had put
        on the one it replaces (see keep_materials). In that order: the note is
        what tells the two apart in the next Update."""
        lost: List[str] = []
        ports = {key: col for _n, col, _o, key, *_rest in self._frame_batches}
        for key, col in ports.items():
            remember_given(col)
            lost += put_back(self._worn.get(key, {}), col)
        if lost:
            names = ", ".join(f"'{n}'" for n in dict.fromkeys(lost))
            self.stats.warnings.append(
                f"Couldn't put back the material you had assigned ({names}): "
                "its layer was renamed, moved or removed in the design."
            )

    def _hand_over(self) -> None:
        """Hide the helper groups, select the import and tidy the warnings."""
        # Hide the whole Masks and Profiles groups by excluding them from the
        # view layer, once everything is parented and placed. Contents
        # stay visible/selectable once re-included (one click brings them all
        # back to grab, move or edit). Excluding does NOT break either: GN
        # reads the clip's data regardless (verified live), and bevel_object
        # reads the profile curve's spline data directly, same as it doesn't
        # care about the profile's parent/null.
        self._exclude_from_view_layer(self._masks_col)
        self._exclude_from_view_layer(self._profiles_col)
        # Leave the import selected, ready to move/extrude
        for obj in bpy.context.selected_objects:
            obj.select_set(False)
        for obj in self.new_objects:
            obj.select_set(True)
        if self.new_objects:
            self.context.view_layer.objects.active = self.new_objects[0]
        # Deduplicate warnings, keep order
        seen = set()
        self.stats.warnings = [
            w for w in self.stats.warnings if not (w in seen or seen.add(w))
        ]

    def run(self) -> BuildStats:
        """The build, in the order the phases have to happen.

        Each step needs the previous one finished for every object, which is
        why they are phases and not something done while walking the document:
        a shape's level depends on shapes drawn after it, and a text's real
        bevel does not exist until the convert.
        """
        doc_name = self.doc.name.rsplit(".", 1)[0] or "Porter"
        doc_key = self.doc.key or doc_name
        frames = [c for c in self.doc.children if isinstance(c, GroupNode)]
        multi_frame = len(frames) > 1

        try:
            self._build_top_level(doc_name, doc_key, multi_frame)
            self._finalise_objects()
            if getattr(self.settings, "parent_empty", False):
                self._create_nulls(multi_frame)
            self._apply_unit_scale()
            self._settle_materials()
            note_identity(self.new_objects)
            self._hand_over()
        except Exception:
            self._return_rescued_nulls()
            raise
        if self._purge_materials:
            self._purge_orphan_materials()
        return self.stats

    def _return_rescued_nulls(self) -> None:
        """A replace wipes the previous port BEFORE the new one is built, and
        keeps its null alive unlinked, to hand it to the new geometry. If the
        build dies in between, that null is linked nowhere: it survives only
        until the file is saved, and its transform, animation and constraints
        — the one thing "re-import replaces" promises to keep — go with it.
        Put every null still waiting back into the scene, so a failed push
        costs the geometry and not the user's work on the null.

        The full fix (build first, remove after) is a change of order in
        `_build_top_level` and waits for a diff_port run; this is the floor."""
        for key, null in self._reused_nulls.items():
            if getattr(null, "users_collection", None):
                continue  # already linked somewhere
            # Back into the collection that carries its key — the one this
            # build had just created for it — so the next replace finds it
            # where _rescue_null looks. The scene root is only the fallback.
            target = _latest_port(key) or self.context.scene.collection
            try:
                target.objects.link(null)
            except (RuntimeError, ValueError):
                pass


def _leave_edit_mode(context) -> None:
    """A push can land while the user is editing something, and a replace may
    delete exactly that object. The build also selects, converts text and
    changes the active object, which only make sense in Object Mode."""
    if getattr(context, "mode", 'OBJECT') == 'OBJECT':
        return
    try:
        bpy.ops.object.mode_set(mode='OBJECT')
    except (RuntimeError, AttributeError):
        pass  # nothing active to switch: the build goes on as before


def build_document(doc: Document, settings, context) -> BuildStats:
    _leave_edit_mode(context)
    return _Builder(doc, settings, context).run()
