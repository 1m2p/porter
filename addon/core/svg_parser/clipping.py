"""Clip paths and masks: capturing a frame's clip shape, and recognizing the
Figma inside-stroke border pattern.

The clip shape captured here (`_clip_subpaths_for`) travels up to build.py,
where it becomes a non-destructive Boolean modifier (0.39.0's "clip as
mask" decision) instead of being cut into the geometry at parse time. An
earlier design (0.24.0-0.36.x) baked convex clips directly into subpath
geometry here; that code is gone (removed 26 jul, verified dead: nothing
called it once the Boolean-mask approach shipped)."""

from __future__ import annotations

from typing import List, Optional

from .model import Anchor, SubPath
from .xmlutil import _local
from .geometry import (
    mat_mul, parse_path_d, parse_transform,
    _segments_to_subpath, _shape_to_subpaths,
)


def _clip_subpaths_for(el, m, doc) -> Optional[List[SubPath]]:
    """If the element carries a MEANINGFUL clip-path, return its shape as
    subpaths in document space. Meaningful = rounded corners or smaller than
    the document; the plain full-document rect that wraps every exported
    frame is noise and returns None. Penpot's inner-stroke clips too."""
    cp = (el.get("clip-path") or "").strip().replace("'", "").replace('"', "")
    if not (cp.startswith("url(#") and cp.endswith(")")):
        return None
    cid = cp[5:-1]
    if cid.startswith("inner-stroke"):
        return None
    target = getattr(doc, "refs", {}).get(cid)
    if target is None or _local(target.tag) != "clipPath":
        return None

    subpaths: List[SubPath] = []
    for child in target:
        ctag = _local(child.tag)
        cm = mat_mul(m, parse_transform(child.get("transform") or ""))
        if ctag == "path":
            subpaths.extend(
                _segments_to_subpath(s, closed, cm)
                for s, closed in parse_path_d(child.get("d") or "")
            )
        elif ctag in ("rect", "circle", "ellipse", "polygon"):
            subpaths.extend(_shape_to_subpaths(child, ctag, cm))
    subpaths = [sp for sp in subpaths if sp.anchors]
    if not subpaths:
        return None

    # The plain full-document rect that wraps every exported frame used to be
    # dropped here as noise; since 0.77.18 it is kept. It is not noise: Figma
    # writes the overflowing geometry into the SVG and leaves this clipPath to
    # hide it, so dropping it meant a hand-imported square-cornered frame
    # clipped nothing at all — a circle hung 266 mm past the frame, whole.
    #
    # It read as noise because it appears on EVERY export whether anything
    # overflows or not. And it stayed invisible because a ROUNDED frame slipped
    # through anyway: its rect carries an `rx`, so it was never "plain" and the
    # filter let it pass. Every screen anyone ever tested was rounded.
    #
    # Warning about it would still be noise, and that is a different question
    # asked by a different function: `_is_benign_clip` in walker.py still
    # recognises this wrapper, so honouring the clip does NOT bring the
    # "imported unclipped" warning back on every import.
    return subpaths


def mask_band(el, m, doc):
    """Figma exports a per-side or inside stroke as a band at DOUBLE the
    width, centred on the edge, plus a mask that keeps one half of it. The
    mask's id says which half: '-inside-' keeps the half inside the shape,
    '-outside-' the half outside it (the mask is inverted, a white rect with
    the shape punched out of it). Ignoring either one makes the border twice
    as thick — observed as 2px arriving at 4mm.

    Returns (bbox of the shape the mask is built from, "inside"|"outside"),
    or None when this element isn't that pattern."""
    ref = (el.get("mask") or "").strip().replace("'", "").replace('"', "")
    if not (ref.startswith("url(#") and ref.endswith(")")):
        return None
    mid = ref[5:-1]
    if "-inside-" not in mid and "-outside-" not in mid:
        return None
    target = getattr(doc, "refs", {}).get(mid)
    if target is None or _local(target.tag) != "mask":
        return None
    mode = "inside" if "-inside-" in mid else "outside"
    xs: List[float] = []
    ys: List[float] = []
    for child in target:
        # An inverted mask (the '-outside-' one) is a white backdrop the size
        # of the canvas with the shape punched out of it in black. The
        # backdrop says nothing about where the border is, so skip it: the
        # shape is the child that doesn't paint itself white.
        if (child.get("fill") or "").strip().lower() == "white":
            continue
        ctag = _local(child.tag)
        cm = mat_mul(m, parse_transform(child.get("transform") or ""))
        sps: List[SubPath] = []
        if ctag == "path":
            sps = [_segments_to_subpath(s, c, cm)
                   for s, c in parse_path_d(child.get("d") or "")]
        elif ctag in ("rect", "circle", "ellipse", "polygon"):
            sps = _shape_to_subpaths(child, ctag, cm)
        for sp in sps:
            for a in sp.anchors:
                xs.append(a.co[0])
                ys.append(a.co[1])
    if not xs:
        return None
    return ((min(xs), min(ys), max(xs), max(ys)), mode)


def _is_orthogonal_polygon(sp: SubPath) -> bool:
    """Closed subpath made only of axis-aligned straight segments (no curve
    handles). The observed Figma border bands are always this."""
    if not sp.closed or len(sp.anchors) < 3:
        return False
    eps = 1e-6
    for a in sp.anchors:
        if (abs(a.handle_l[0] - a.co[0]) > eps or abs(a.handle_l[1] - a.co[1]) > eps
                or abs(a.handle_r[0] - a.co[0]) > eps or abs(a.handle_r[1] - a.co[1]) > eps):
            return False
    pts = [a.co for a in sp.anchors]
    for i in range(len(pts)):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % len(pts)]
        if abs(x1 - x2) > eps and abs(y1 - y2) > eps:
            return False
    return True


def _clip_polygon_to_rect(pts, rect):
    """Sutherland–Hodgman against an axis-aligned rect. Straight segments
    stay straight, so the result is still an exact polygon."""
    x0, y0, x1, y1 = rect

    def clip_edge(points, inside, intersect):
        out = []
        n = len(points)
        for i in range(n):
            a, b = points[i], points[(i + 1) % n]
            ain, bin_ = inside(a), inside(b)
            if ain:
                out.append(a)
                if not bin_:
                    out.append(intersect(a, b))
            elif bin_:
                out.append(intersect(a, b))
        return out

    def ix_v(x):
        return lambda a, b: (x, a[1] + (b[1] - a[1]) * (x - a[0]) / (b[0] - a[0]))

    def ix_h(y):
        return lambda a, b: (a[0] + (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]), y)

    for inside, ix in (
        (lambda p: p[0] >= x0 - 1e-9, ix_v(x0)),
        (lambda p: p[0] <= x1 + 1e-9, ix_v(x1)),
        (lambda p: p[1] >= y0 - 1e-9, ix_h(y0)),
        (lambda p: p[1] <= y1 + 1e-9, ix_h(y1)),
    ):
        pts = clip_edge(pts, inside, ix)
        if not pts:
            return []
    # collapse consecutive duplicates
    out = []
    for p in pts:
        if not out or abs(p[0] - out[-1][0]) > 1e-9 or abs(p[1] - out[-1][1]) > 1e-9:
            out.append(p)
    if len(out) > 1 and abs(out[0][0] - out[-1][0]) < 1e-9 and abs(out[0][1] - out[-1][1]) < 1e-9:
        out.pop()
    return out


def _poly_area(pts) -> float:
    a = 0.0
    for i in range(len(pts)):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % len(pts)]
        a += x1 * y2 - x2 * y1
    return abs(a) / 2.0


def has_stroke_seam(subpaths: List[SubPath], tol: float = 1e-6) -> bool:
    """True when this outline keeps the seam of the stroke it was outlined
    from: a redundant vertex sitting in the middle of a straight run.

    Figma only masks a band when it has to cut it (an inside or outside
    stroke). A CENTRED one is painted whole, so there's no mask to read and
    the band looks like any other filled shape. But the path still carries
    the stroke's own centre line as two extra points on the sides: a
    32 px centred bottom border comes over as
    'M400 300V284H0V300V316H400V300Z', where the 300s are the edge the
    stroke ran along. A plain rectangle never has them.

    It's a weak signal on its own, so the caller pairs it with the shape of
    the thing (a thin band lying along a fill's edge) before acting on it."""
    for sp in subpaths:
        if not _is_orthogonal_polygon(sp):
            continue
        pts = [a.co for a in sp.anchors]
        n = len(pts)
        if n < 5:
            continue
        for i in range(n):
            a, b, c = pts[i - 1], pts[i], pts[(i + 1) % n]
            if (abs(a[0] - b[0]) <= tol and abs(b[0] - c[0]) <= tol
                    and (b[1] - a[1]) * (c[1] - b[1]) > 0):
                return True
            if (abs(a[1] - b[1]) <= tol and abs(b[1] - c[1]) <= tol
                    and (b[0] - a[0]) * (c[0] - b[0]) > 0):
                return True
    return False


def _apply_outside_mask(subpaths: List[SubPath], rect) -> Optional[List[SubPath]]:
    """The other half of the same pattern: keep the part of the band that
    falls OUTSIDE the shape. A band straddles one edge, so what's left is
    the strip beyond that edge — still a rectangle, so the same clipper does
    it. A band that pokes out on more than one side would leave an L, which
    isn't one rectangle, so that goes back to the caller unhandled."""
    tol = 1e-6
    x0, y0, x1, y1 = rect
    out: List[SubPath] = []
    for sp in subpaths:
        pts = [a.co for a in sp.anchors]
        if not _is_orthogonal_polygon(sp):
            if _poly_area(pts) > 1e-9 or (not sp.closed and len(sp.anchors) > 3):
                return None
            continue  # degenerate junk subpath, drop silently
        bx0 = min(p[0] for p in pts)
        by0 = min(p[1] for p in pts)
        bx1 = max(p[0] for p in pts)
        by1 = max(p[1] for p in pts)
        strips = []
        if bx0 < x0 - tol:
            strips.append((bx0, by0, x0, by1))
        if bx1 > x1 + tol:
            strips.append((x1, by0, bx1, by1))
        if by0 < y0 - tol:
            strips.append((bx0, by0, bx1, y0))
        if by1 > y1 + tol:
            strips.append((bx0, y1, bx1, by1))
        if len(strips) != 1:
            return None
        clipped = _clip_polygon_to_rect(pts, strips[0])
        if len(clipped) >= 3 and _poly_area(clipped) > 1e-9:
            out.append(SubPath(
                anchors=[Anchor(co=p, handle_l=p, handle_r=p) for p in clipped],
                closed=True,
            ))
    return out or None


def _apply_inside_mask(subpaths: List[SubPath], rect) -> Optional[List[SubPath]]:
    """Clip a Figma inside-stroke band to the mask bbox. Exact for the
    observed pattern (orthogonal bands clipped by the shape's straight
    edges). Curved/rotated content -> None (caller keeps the old behavior:
    unclipped + warning). Zero-area junk subpaths (Figma pads per-side
    borders with degenerate moves) are dropped."""
    out: List[SubPath] = []
    for sp in subpaths:
        pts = [a.co for a in sp.anchors]
        if _is_orthogonal_polygon(sp):
            clipped = _clip_polygon_to_rect(pts, rect)
            if len(clipped) >= 3 and _poly_area(clipped) > 1e-9:
                out.append(SubPath(
                    anchors=[Anchor(co=p, handle_l=p, handle_r=p) for p in clipped],
                    closed=True,
                ))
        elif _poly_area(pts) > 1e-9 or (not sp.closed and len(sp.anchors) > 3):
            return None  # real non-orthogonal content: don't guess
        # else: degenerate junk subpath, drop silently
    return out or None
