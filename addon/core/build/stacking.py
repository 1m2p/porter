"""What rests on what, and therefore what goes up a level.

Pure Python, no bpy: the level assignment can be measured against the fixtures
without opening Blender, which is the only way to argue about it with numbers.

THE FULL MODEL, its six numbers with the measurements behind them, and the
"what not to try again" section, live in `apilado-y-coplanares.md`. That
document is the one to read before touching anything here — CLAUDE.md says so
too. What follows is the short version, so that reading this file is enough to
know what it decides and what it must not do.

A shape goes up a level over another only if it **rests on its material**. Two
questions, and each one is answered by whoever knows:

1. **Do they touch?** The MATERIAL says so, not the box: what fraction of one
   shape's material rests on the other's. Below `_TOUCH` they do not touch (that
   threshold is sampling noise along the shared edge of two shapes meeting
   flush, not a design criterion). The box only says who to look at.

   What shares space without resting counts as GRAZING: the one painted later is
   moved a few microns off the other without spending a level (the reasoning and
   the number are in structure._COPLANAR_OFFSET). Two solids occupying exactly
   the same space are not a depth-buffer tie that resolves itself: they are two
   extruded, bevelled solids crossing, and that shows in EEVEE, in Cycles and
   while orbiting.

2. **Who goes on top?** The design's LAYER ORDER, always. In Blender depth comes
   from z, but in Figma it comes from the stack of layers, so that fact belongs
   to the design and is not up for discussion: whatever is painted later goes on
   top.

WHAT NOT TO TRY AGAIN, in one line each, with the full reasoning in the document:

- **Deciding by BOX instead of by material.** Both ways of being wrong show up on
  any real screen: what sits inside an icon's hole has its box inside and touches
  nothing, and the 11 rows of a table have their boxes overlapping by the pen
  width of a border. A role-templates port came out as a spiral staircase, 14
  levels and 32.5 mm of z where a designer sees three.
- **A grazing threshold of its own for strokes.** Two coincident border bands do
  not share "more than 2%", they share 100%, so no number would separate them
  from the staircase. What tells them apart is that they are trim, not content.
- **"Whoever is fully covered goes below" (_SUPPORT, 0.72.0).** It lasted one
  version. In `event details.svg` it sent a 648 x 2234 side panel, painted last
  and on top of everything, BELOW the 71 shapes it covers. A container painted
  after its content and a panel on top of that content are indistinguishable by
  geometry, and in Figma the second is the real case: a frame paints its
  background BEFORE its children.
"""

from __future__ import annotations

from typing import List, Optional

from ..svg_parser import GroupNode, ImageNode, PathNode, TextNode
from .naming import _node_footprint

# Material sampling: scan rows across the shape's box and, on each row, the
# midpoint of every filled run. It always lands ON material (unlike a grid,
# which on a thin shape does not hit a single point) and it costs one edge walk
# per row.
_SCAN_ROWS = 9
_MAX_POINTS = 27
_ARC_SAMPLES = 8       # points per curved segment when sampling an outline

# And a GLYPH's, coarser. This is not a matter of taste: the stacking uses these
# points for two questions, "is there material at this point" and "give me 27
# samples of my own material", and both are answered with a tolerance of 0.02
# (`_TOUCH`), which is a thousand times the sampling error of a glyph run taken
# at three points. What justifies it is the weight: on a 279-shape screen, the
# 153 text shapes hold 97% of the 35,679 anchors, and `stacking._index` was the
# most expensive function in the whole build profile. Measured: the build drops
# 12-16% and the scene comes out IDENTICAL object by object across the three
# screens in tests/stress-test/screen.
_ARC_TEXT = 3

_TOUCH = 0.02          # below this they do not touch (sampling noise)
# Two outlines whose sides fall closer than this share a wall plane. In document
# units, so half a tenth of a design pixel.
_WALL_TOL = 0.05

_BAND_EDGES = 4        # edges per band of the lookup index


_WEIGHT_CACHE = {}


def _weights(steps: int):
    """Bernstein's four weights per step, computed once per `steps`.

    Same order of operations as the arithmetic that used to be written out here,
    so the points come out bit for bit identical: all that goes away is
    recomputing the weights once per coordinate and once per segment.
    """
    ws = _WEIGHT_CACHE.get(steps)
    if ws is None:
        ws = []
        for k in range(steps):
            t = k / steps
            u = 1.0 - t
            ws.append((u*u*u, 3*u*u*t, 3*u*t*t, t*t*t))
        ws = tuple(ws)
        _WEIGHT_CACHE[steps] = ws
    return ws


def _sample_subpath(sp, arc: int = _ARC_SAMPLES) -> List[tuple]:
    """The subpath as a polyline. Straight runs are not oversampled."""
    anchors = getattr(sp, "anchors", None) or []
    n = len(anchors)
    if n < 2:
        return [tuple(a.co) for a in anchors]
    pts: List[tuple] = []
    closed = bool(getattr(sp, "closed", False))
    last = n if closed else n - 1
    for i in range(last):
        a = anchors[i]
        b = anchors[(i + 1) % n]
        p0, p1, p2, p3 = a.co, a.handle_r, b.handle_l, b.co
        straight = (abs(p1[0] - p0[0]) < 1e-9 and abs(p1[1] - p0[1]) < 1e-9
                    and abs(p2[0] - p3[0]) < 1e-9 and abs(p2[1] - p3[1]) < 1e-9)
        steps = 1 if straight else arc
        for w0, w1, w2, w3 in _weights(steps):
            pts.append((
                w0*p0[0] + w1*p1[0] + w2*p2[0] + w3*p3[0],
                w0*p0[1] + w1*p1[1] + w2*p2[1] + w3*p3[1],
            ))
    if not closed:
        pts.append(tuple(anchors[-1].co))
    return pts


def _rect_poly(box) -> List[tuple]:
    x0, y0, x1, y1 = box
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


class Surface:
    """A node's footprint, with what it takes to ask it whether there is
    material at a point: its outlines, its fill rule and an index of edges by
    bands of y (without it, a shape with 48 subpaths gets walked whole on every
    query)."""

    __slots__ = ("box", "polys", "evenodd", "is_border", "is_text",
                 "_pts", "_bands", "_band_y0", "_band_h", "_line")

    def __init__(self, box, polys, evenodd=False, is_border=False,
                 is_text=False, line=False):
        self.box = box
        self.polys = polys
        self.evenodd = evenodd
        self.is_border = is_border
        self.is_text = is_text
        # A line (a stroke with no fill) encloses no material: what it occupies
        # is the ribbon its path sweeps. Its own points ARE inside that ribbon,
        # so they serve as samples; as a supporting surface it does not count
        # (the ribbon is not in the outlines, and assuming it filled would say
        # an icon rests on the hole inside its own frame).
        self._line = line
        self._pts = None
        self._bands = None

    # -- is there material at this point? ----------------------------------

    def _index(self):
        if self._bands is not None:
            return
        edges = []
        for poly in self.polys:
            n = len(poly)
            for i in range(n):
                x0, y0 = poly[i]
                x1, y1 = poly[(i + 1) % n]
                if y0 != y1:
                    edges.append((x0, y0, x1, y1))
        y0b, y1b = self.box[1], self.box[3]
        count = max(1, min(64, len(edges) // _BAND_EDGES or 1))
        h = (y1b - y0b) / count if y1b > y0b else 1.0
        bands = [[] for _ in range(count)]
        for e in edges:
            lo, hi = (e[1], e[3]) if e[1] < e[3] else (e[3], e[1])
            i0 = int((lo - y0b) / h) if h > 0 else 0
            i1 = int((hi - y0b) / h) if h > 0 else 0
            i0 = 0 if i0 < 0 else (count - 1 if i0 > count - 1 else i0)
            i1 = 0 if i1 < 0 else (count - 1 if i1 > count - 1 else i1)
            for i in range(i0, i1 + 1):
                bands[i].append(e)
        self._bands = bands
        self._band_y0 = y0b
        self._band_h = h

    def _edges_at(self, y):
        self._index()
        i = int((y - self._band_y0) / self._band_h) if self._band_h > 0 else 0
        if i < 0 or i >= len(self._bands):
            return ()
        return self._bands[i]

    def filled(self, pt) -> bool:
        """Does this point land on the shape's material?"""
        if self._line:
            return False
        x, y = pt
        if not (self.box[0] <= x <= self.box[2] and self.box[1] <= y <= self.box[3]):
            return False
        w = 0
        for x0, y0, x1, y1 in self._edges_at(y):
            if y0 <= y < y1:
                if (x1 - x0) * (y - y0) - (x - x0) * (y1 - y0) > 0:
                    w += 1
            elif y1 <= y < y0:
                if (x1 - x0) * (y - y0) - (x - x0) * (y1 - y0) < 0:
                    w -= 1
        return (w % 2 == 1) if self.evenodd else (w != 0)

    # -- samples on the shape's own material --------------------------------

    def points(self) -> List[tuple]:
        if self._pts is not None:
            return self._pts
        self._pts = self._line_points() if self._line else self._area_points()
        return self._pts

    def _line_points(self) -> List[tuple]:
        pts = [p for poly in self.polys for p in poly]
        if len(pts) <= _MAX_POINTS:
            return pts
        step = len(pts) / float(_MAX_POINTS)
        return [pts[int(i * step)] for i in range(_MAX_POINTS)]

    def _area_points(self) -> List[tuple]:
        """Scan: on each row, the midpoint of every filled run."""
        x0, y0, x1, y1 = self.box
        if x1 <= x0 or y1 <= y0:
            return []
        out: List[tuple] = []
        for r in range(_SCAN_ROWS):
            y = y0 + (r + 0.5) * (y1 - y0) / _SCAN_ROWS
            xs = []
            for ex0, ey0, ex1, ey1 in self._edges_at(y):
                lo, hi = (ey0, ey1) if ey0 < ey1 else (ey1, ey0)
                if not (lo <= y < hi):
                    continue
                t = (y - ey0) / (ey1 - ey0)
                xs.append((ex0 + t * (ex1 - ex0), 1 if ey1 > ey0 else -1))
            if len(xs) < 2:
                continue
            xs.sort()
            w = 0
            for k in range(len(xs) - 1):
                w += xs[k][1]
                inside = (w % 2 == 1) if self.evenodd else (w != 0)
                if inside and xs[k + 1][0] > xs[k][0]:
                    out.append(((xs[k][0] + xs[k + 1][0]) / 2.0, y))
        if len(out) <= _MAX_POINTS:
            return out
        step = len(out) / float(_MAX_POINTS)
        return [out[int(i * step)] for i in range(_MAX_POINTS)]


def _subpaths_under(node, out):
    """The outlines of everything under a group (the groups_as_one case)."""
    for child in getattr(node, "children", []) or []:
        sps = getattr(child, "subpaths", None)
        if sps:
            out.append((sps, getattr(getattr(child, "style", None),
                                     "fill_rule", "nonzero")))
        _subpaths_under(child, out)


def surface_of(node) -> Optional[Surface]:
    """A node's footprint, or None if it has none that can be measured."""
    box = _node_footprint(node)
    if box is None:
        return None
    is_border = False
    if isinstance(node, PathNode):
        style = node.style
        is_border = (getattr(node, "is_border_band", False)
                     or (style.fill is None and not style.fill_gradient
                         and style.stroke is not None and style.stroke_width > 0))
        line = (style.fill is None and not style.fill_gradient
                and style.stroke is not None)
        arc = _ARC_TEXT if getattr(node, "is_text", False) else _ARC_SAMPLES
        polys = [_sample_subpath(sp, arc) for sp in (node.subpaths or [])]
        return Surface(box, polys,
                       evenodd=(getattr(style, "fill_rule", "nonzero") == "evenodd"),
                       is_border=is_border, line=line)
    if isinstance(node, ImageNode):
        sps = getattr(node, "subpaths", None)
        polys = ([_sample_subpath(sp) for sp in sps] if sps
                 else [_rect_poly(box)])
        return Surface(box, polys)
    if isinstance(node, TextNode):
        # Live text has no outlines until Blender lays the glyphs out, so its
        # material is estimated as its box, filled. That is enough for what is
        # really being asked (whether the text rests on the card below it); the
        # other way round it is generous, and generous by design, which is how
        # its footprint has always been estimated.
        return Surface(box, [_rect_poly(box)], is_text=True)
    if isinstance(node, GroupNode):
        gathered = []
        _subpaths_under(node, gathered)
        polys = [_sample_subpath(sp) for sps, _rule in gathered for sp in sps]
        if not polys:
            polys = [_rect_poly(box)]
        return Surface(box, polys)
    return None


def _boxes_overlap(a, b) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _shared_walls(inner, outer):
    """Axes on which `inner`, being INSIDE `outer`, shares a wall plane with it:
    (x, y). Returns (False, False) if it is not contained.

    This is the case z stacking cannot fix: a full-bleed panel
    inside a screen shares three walls with it, and those two faces look the
    SAME way and are both outside the union, so they fight. Raising the panel a
    level only fixes the top face.

    Two ADJACENT shapes do not count, which is why containment is required:
    there the shared wall falls inside the union and nobody sees it.
    """
    if not (inner[0] >= outer[0] - _WALL_TOL and inner[1] >= outer[1] - _WALL_TOL
            and inner[2] <= outer[2] + _WALL_TOL
            and inner[3] <= outer[3] + _WALL_TOL):
        return False, False
    x = (abs(inner[0] - outer[0]) <= _WALL_TOL
         or abs(inner[2] - outer[2]) <= _WALL_TOL)
    y = (abs(inner[1] - outer[1]) <= _WALL_TOL
         or abs(inner[3] - outer[3]) <= _WALL_TOL)
    return x, y


def _share(one: Surface, other: Surface) -> Optional[float]:
    """Fraction of `one`'s material that falls on `other`'s material."""
    pts = one.points()
    if not pts:
        return None
    on = 0
    for p in pts:
        if other.filled(p):
            on += 1
    return on / float(len(pts))


def resolve(surfaces: List[Optional[Surface]]):
    """(level, who is below, who it grazes) per footprint, in layer order.

    Level = 1 + the highest level of what it sits on; 0 if it sits on nothing.
    What it sits on is everything painted BEFORE it that shares material with
    it. A border does not spend a level of its own: it stays
    at the height of what it wraps and grows in place, so it takes the level of
    what it touches without adding one.

    `graze` are the pairs that share space without earning a level: a border
    under anything, two coincident bands, and whatever falls under the 2%
    floor. They only need microns of separation, so they are decided by BOX and
    not by material: a false positive costs a micron, not a step.

    `walls[i] = [x, y]` marks the shapes that also share a WALL PLANE with
    something containing them, per axis (see _shared_walls). Those are not
    fixed by z stacking, which only separates the top faces: they have to be
    shrunk.

    `below` and `graze` are returned because each object's height is computed
    from the height of what is below it, not from its level (see
    structure._refit_stack_heights). All their edges run from the earlier-drawn
    shape to the later-drawn one, so the graph cannot have cycles and a single
    pass in draw order resolves it.
    """
    n = len(surfaces)
    below: List[List[int]] = [[] for _ in range(n)]
    graze: List[List[int]] = [[] for _ in range(n)]
    walls: List[List[bool]] = [[False, False] for _ in range(n)]
    for i in range(n):
        si = surfaces[i]
        if si is None:
            continue
        for j in range(i + 1, n):     # j is drawn after i
            sj = surfaces[j]
            if sj is None or not _boxes_overlap(si.box, sj.box):
                continue
            # Is either one inside the other AND sharing a wall? The one that
            # shrinks is the INNER one, so the outer silhouette — the one you
            # see — stays exact.
            for inner, outer in ((j, i), (i, j)):
                if surfaces[inner].is_border:
                    # A border does not shrink: its thickness is a design value
                    # and 0.01 mm off a 1 px stroke is half a percentage point
                    # of it. Nor does it need to: border_lift separates it from
                    # its content, and the coplanar offset in z separates it
                    # from another band.
                    continue
                wx, wy = _shared_walls(surfaces[inner].box, surfaces[outer].box)
                if wx or wy:
                    walls[inner][0] = walls[inner][0] or wx
                    walls[inner][1] = walls[inner][1] or wy
                    break
            # A border is never a surface: it grows in place instead of
            # stacking (geometry.border_lift), so it can RECEIVE a level but
            # never hand one out. Without this, the border band of each table
            # row — drawn over the line it shares with the next row — pushed
            # that row up a step and the table came out as a staircase again
            # (measured: 14 levels in role-templates, the same as with the box
            # criterion).
            level_edge = not si.is_border
            if level_edge:
                up = _share(sj, si)       # j on i's material
                down = _share(si, sj)
                if up is not None or down is not None:
                    level_edge = max(up or 0.0, down or 0.0) >= _TOUCH
            (below[j] if level_edge else graze[j]).append(i)
    level = [0] * n
    for i in range(n):
        if not below[i]:
            continue
        under = max(level[j] for j in below[i])
        s = surfaces[i]
        level[i] = under if (s is not None and s.is_border) else under + 1
    return level, below, graze, walls


# The two below are NOT called by the add-on, which uses `resolve` and needs all
# four outputs. They exist to reproduce a strange level assignment offline
# against the SVG, which is what CLAUDE.md says to do before touching anything
# here, and that is why they are not deleted even though the dead-code sweep
# flags them.
def assign_levels(surfaces: List[Optional[Surface]]) -> List[int]:
    """The levels only, to read them without assembling the heights."""
    return resolve(surfaces)[0]


def graze_only(surfaces: List[Optional[Surface]]):
    """The grazes only, so they can be measured on their own."""
    return resolve(surfaces)[2]
