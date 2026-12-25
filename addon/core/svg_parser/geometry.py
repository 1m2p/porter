"""Pure 2D geometry: SVG affine transforms, path-data grammar (including
arcs, converted to cubic beziers), the vector-cleanup pass (degenerate
segments + weld), and basic shapes (rect/circle/ellipse/line/poly...)
expressed as path data. No XML awareness beyond what parse_path_d needs;
no styling, no document model traversal — just math on points."""

from __future__ import annotations

import math
import re
from typing import List, Optional, Tuple

from .model import Anchor, SubPath, Vec
from .xmlutil import _NUM_RE, _floats

# ---------------------------------------------------------------------------
# Transforms (SVG 2x3 affine: x' = a*x + c*y + e ; y' = b*x + d*y + f)
# ---------------------------------------------------------------------------

IDENTITY = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)


def mat_mul(m1, m2):
    a1, b1, c1, d1, e1, f1 = m1
    a2, b2, c2, d2, e2, f2 = m2
    return (
        a1 * a2 + c1 * b2,
        b1 * a2 + d1 * b2,
        a1 * c2 + c1 * d2,
        b1 * c2 + d1 * d2,
        a1 * e2 + c1 * f2 + e1,
        b1 * e2 + d1 * f2 + f1,
    )


def mat_apply(m, p: Vec) -> Vec:
    a, b, c, d, e, f = m
    x, y = p
    return (a * x + c * y + e, b * x + d * y + f)


def mat_inverse(m):
    """Inverse of an affine SVG matrix (a, b, c, d, e, f), or None if it's
    degenerate (zero determinant: the transform collapses the plane)."""
    a, b, c, d, e, f = m
    det = a * d - c * b
    if abs(det) < 1e-15:
        return None
    return (
        d / det, -b / det, -c / det, a / det,
        (c * f - d * e) / det, (b * e - a * f) / det,
    )


_TRANSFORM_RE = re.compile(r"(matrix|translate|scale|rotate|skewX|skewY)\s*\(([^)]*)\)")


def parse_transform(s: str):
    m = IDENTITY
    for kind, args in _TRANSFORM_RE.findall(s or ""):
        v = _floats(args)
        if kind == "matrix" and len(v) == 6:
            t = tuple(v)
        elif kind == "translate":
            tx = v[0] if v else 0.0
            ty = v[1] if len(v) > 1 else 0.0
            t = (1, 0, 0, 1, tx, ty)
        elif kind == "scale":
            sx = v[0] if v else 1.0
            sy = v[1] if len(v) > 1 else sx
            t = (sx, 0, 0, sy, 0, 0)
        elif kind == "rotate":
            ang = math.radians(v[0]) if v else 0.0
            ca, sa = math.cos(ang), math.sin(ang)
            t = (ca, sa, -sa, ca, 0, 0)
            if len(v) >= 3:
                cx, cy = v[1], v[2]
                t = mat_mul(mat_mul((1, 0, 0, 1, cx, cy), t), (1, 0, 0, 1, -cx, -cy))
        elif kind == "skewX":
            t = (1, 0, math.tan(math.radians(v[0])), 1, 0, 0) if v else IDENTITY
        elif kind == "skewY":
            t = (1, math.tan(math.radians(v[0])), 0, 1, 0, 0) if v else IDENTITY
        else:
            continue
        m = mat_mul(m, t)
    return m


# ---------------------------------------------------------------------------
# Path data -> cubic bezier segments -> anchors
# ---------------------------------------------------------------------------

# No capturing group on purpose: that way `findall` returns the whole token and
# nothing has to ask each match which of the two alternatives fired. A command is
# a single letter and a number never starts with one, so that tells them apart.
_PATH_COMMANDS = frozenset("MmZzLlHhVvCcSsQqTtAa")
_PATH_TOKEN_RE = re.compile(r"[MmZzLlHhVvCcSsQqTtAa]|" + _NUM_RE.pattern)


def _tokenise(d: str) -> List:
    """`d` -> a list of command letters and numbers, in the order they arrive.

    This used to be a `finditer` with two `.group()` calls per token, and a dense
    screen is ~210,000 tokens: 420,000 calls to `re.Match.group` just to ask
    whether what matched is a letter or a number. Now it matches once in C and
    classifies by membership of the command set.

    A token that matches the number pattern is always convertible: the pattern
    needs at least one digit, so a lone `.`, `-` or `+` does not match (checked).
    """
    return [tok if tok in _PATH_COMMANDS else float(tok)
            for tok in _PATH_TOKEN_RE.findall(d or "")]

# A segment is (p0, c1, c2, p1), all cubic.
Segment = Tuple[Vec, Vec, Vec, Vec]


def _arc_to_cubics(p0: Vec, rx, ry, xrot_deg, large, sweep, p1: Vec) -> List[Segment]:
    """SVG elliptical arc -> cubic beziers (spec appendix F.6.5)."""
    if rx == 0 or ry == 0 or p0 == p1:
        return [(p0, p0, p1, p1)]
    rx, ry = abs(rx), abs(ry)
    phi = math.radians(xrot_deg)
    cphi, sphi = math.cos(phi), math.sin(phi)

    dx2, dy2 = (p0[0] - p1[0]) / 2.0, (p0[1] - p1[1]) / 2.0
    x1p = cphi * dx2 + sphi * dy2
    y1p = -sphi * dx2 + cphi * dy2

    lam = (x1p / rx) ** 2 + (y1p / ry) ** 2
    if lam > 1:
        s = math.sqrt(lam)
        rx, ry = rx * s, ry * s

    num = rx**2 * ry**2 - rx**2 * y1p**2 - ry**2 * x1p**2
    den = rx**2 * y1p**2 + ry**2 * x1p**2
    coef = math.sqrt(max(num / den, 0.0)) if den else 0.0
    if large == sweep:
        coef = -coef
    cxp = coef * rx * y1p / ry
    cyp = -coef * ry * x1p / rx

    cx = cphi * cxp - sphi * cyp + (p0[0] + p1[0]) / 2.0
    cy = sphi * cxp + cphi * cyp + (p0[1] + p1[1]) / 2.0

    def angle(ux, uy, vx, vy):
        dot = ux * vx + uy * vy
        norm = math.hypot(ux, uy) * math.hypot(vx, vy)
        a = math.acos(max(-1.0, min(1.0, dot / norm))) if norm else 0.0
        return -a if ux * vy - uy * vx < 0 else a

    theta1 = angle(1, 0, (x1p - cxp) / rx, (y1p - cyp) / ry)
    dtheta = angle(
        (x1p - cxp) / rx, (y1p - cyp) / ry, (-x1p - cxp) / rx, (-y1p - cyp) / ry
    )
    if not sweep and dtheta > 0:
        dtheta -= 2 * math.pi
    elif sweep and dtheta < 0:
        dtheta += 2 * math.pi

    n = max(1, int(math.ceil(abs(dtheta) / (math.pi / 2))))
    delta = dtheta / n
    alpha = 4.0 / 3.0 * math.tan(delta / 4.0)

    def point_at(t):
        ct, st = math.cos(t), math.sin(t)
        return (
            cx + rx * cphi * ct - ry * sphi * st,
            cy + rx * sphi * ct + ry * cphi * st,
        )

    def deriv_at(t):
        ct, st = math.cos(t), math.sin(t)
        return (
            -rx * cphi * st - ry * sphi * ct,
            -rx * sphi * st + ry * cphi * ct,
        )

    segments: List[Segment] = []
    t = theta1
    prev = point_at(t)
    for _ in range(n):
        t2 = t + delta
        nxt = point_at(t2)
        d1, d2 = deriv_at(t), deriv_at(t2)
        c1 = (prev[0] + alpha * d1[0], prev[1] + alpha * d1[1])
        c2 = (nxt[0] - alpha * d2[0], nxt[1] - alpha * d2[1])
        segments.append((prev, c1, c2, nxt))
        prev, t = nxt, t2
    return segments


INF = float("inf")
_ORIGIN = (0.0, 0.0)


class _BadPath(Exception):
    """The `d` attribute ends mid-command, or carries something that is not a
    number."""


def _straight(p0: Vec, p1: Vec) -> Segment:
    """A straight run, written as a cubic with its handles on its anchors.

    Everything in this parser is cubic, lines included, so the rest of the
    add-on never has to tell segment types apart. And the handles sit ON the
    anchors rather than a third of the way along, because that is what
    `_mark_straight_segments` recognises later to mark the run as straight in
    Blender.
    """
    return (p0, p0, p1, p1)


def _reflect(cur: Vec, prev: Optional[Vec]) -> Vec:
    """The previous control reflected across the current point, or that point.

    This is what SVG's smooth commands (`S` and `T`) ask for: their first control
    is the mirror of the previous command's last control, and with no previous
    command of the same family it coincides with the current point.
    """
    if not prev:
        return cur
    return (2 * cur[0] - prev[0], 2 * cur[1] - prev[1])


def _quad_to_cubic(p0: Vec, q: Vec, p1: Vec) -> Tuple[Vec, Vec]:
    """The two cubic controls of a quadratic whose control point is `q`.

    A quadratic IS exactly a cubic whose controls sit two thirds of the way from
    each end towards the quadratic control. It is not an approximation. Both `Q`
    and `T` need it, and they used to compute it with the same formula written
    twice.
    """
    return (
        (p0[0] + 2 / 3 * (q[0] - p0[0]), p0[1] + 2 / 3 * (q[1] - p0[1])),
        (p1[0] + 2 / 3 * (q[0] - p1[0]), p1[1] + 2 / 3 * (q[1] - p1[1])),
    )


def parse_path_d(d: str, warnings: Optional[List[str]] = None,
                 name: str = "") -> List[Tuple[List[Segment], bool]]:
    """Path data -> list of (segments, closed) per subpath, untransformed.

    A `d` cut mid-command ("M 0 0 C 1 1 2 2"), or carrying a token that is not a
    number, is abandoned cleanly: whatever was read is kept and a warning is
    emitted if the caller passes a list. It used to raise, and although neither
    real entry point actually broke (the listener catches per layer and the
    manual importer reports the whole failure), the message did not say which
    layer it was, and by the manual route the entire file was lost."""
    tokens = _tokenise(d)

    subpaths: List[Tuple[List[Segment], bool]] = []
    segs: List[Segment] = []
    cur: Vec = (0.0, 0.0)
    start: Vec = (0.0, 0.0)
    # The control that S and T reflect. Every command clears both unless it
    # sets one, so instead of five branches ending in the same reset they get
    # read into pc/pq and blanked once, right before the dispatch.
    prev_cubic_ctrl: Optional[Vec] = None
    prev_quad_ctrl: Optional[Vec] = None
    i = 0
    n_tokens = len(tokens)
    cmd = None

    def take(n):
        """The next `n` coordinates, or abandon the path.

        A non-numeric token shows up when the `d` carries junk: in "M NaN 0"
        the 'a' of NaN matches as an arc command and the rest comes in as
        coordinates. And an infinity (1e999) DOES parse as a number, which
        yields an infinite bounding box that contaminates the stacking and the
        null's centring without anything saying so. Those two and NaN all fail
        the same finite-range test — NaN compares false against everything —
        which is one comparison per coordinate instead of three, on the
        91.000 calls this takes for the three reference screens.
        """
        nonlocal i
        vals = tokens[i : i + n]
        i += n
        if len(vals) < n:
            raise _BadPath("missing coordinates")
        for v in vals:
            if type(v) is not float or not (-INF < v < INF):
                raise _BadPath("invalid coordinate")
        return vals

    def flush(closed):
        nonlocal segs
        if segs:
            subpaths.append((segs, closed))
        segs = []

    try:
        while i < n_tokens:
            if isinstance(tokens[i], str):
                cmd = tokens[i]
                i += 1
                if cmd in "Zz":
                    if segs and segs[-1][3] != start:
                        segs.append(_straight(segs[-1][3], start))
                    flush(True)
                    cur = start
                    prev_cubic_ctrl = prev_quad_ctrl = None
                    continue
            if cmd is None:
                break
            # The origin THIS command measures its coordinates from: the pen
            # when relative, (0,0) when absolute. This used to be a `pt()`
            # closure called once per coordinate — 186.000 calls across the
            # three reference screens — and hoisting it is safe because no
            # branch moves `cur` before reading its own operands.
            rel = cmd.islower()
            ox, oy = cur if rel else _ORIGIN
            pc, pq = prev_cubic_ctrl, prev_quad_ctrl
            prev_cubic_ctrl = prev_quad_ctrl = None

            C = cmd.upper()
            if C == "M":
                x, y = take(2)
                flush(False)
                cur = start = (ox + x, oy + y)
                # Any further pairs are implicit linetos OF THE SAME
                # relativity: "m 10 20 30 40" moves, then draws a RELATIVE
                # line. Nothing in the SVG corpus exercises this — Figma
                # writes every letter — so it rests on the edge cases of
                # tools/diff_parser.py.
                cmd = "l" if rel else "L"
            elif C == "L":
                x, y = take(2)
                p = (ox + x, oy + y)
                segs.append(_straight(cur, p))
                cur = p
            elif C == "H":
                (x,) = take(1)
                p = (ox + x, cur[1])
                segs.append(_straight(cur, p))
                cur = p
            elif C == "V":
                (y,) = take(1)
                p = (cur[0], oy + y)
                segs.append(_straight(cur, p))
                cur = p
            elif C == "C":
                x1, y1, x2, y2, x, y = take(6)
                c2, p = (ox + x2, oy + y2), (ox + x, oy + y)
                segs.append((cur, (ox + x1, oy + y1), c2, p))
                cur, prev_cubic_ctrl = p, c2
            elif C == "S":
                x2, y2, x, y = take(4)
                c2, p = (ox + x2, oy + y2), (ox + x, oy + y)
                segs.append((cur, _reflect(cur, pc), c2, p))
                cur, prev_cubic_ctrl = p, c2
            elif C == "Q":
                x1, y1, x, y = take(4)
                q, p = (ox + x1, oy + y1), (ox + x, oy + y)
                c1, c2 = _quad_to_cubic(cur, q, p)
                segs.append((cur, c1, c2, p))
                cur, prev_quad_ctrl = p, q
            elif C == "T":
                x, y = take(2)
                q, p = _reflect(cur, pq), (ox + x, oy + y)
                c1, c2 = _quad_to_cubic(cur, q, p)
                segs.append((cur, c1, c2, p))
                cur, prev_quad_ctrl = p, q
            elif C == "A":
                rx, ry, rot, large, sweep, x, y = take(7)
                p = (ox + x, oy + y)
                segs.extend(
                    _arc_to_cubics(cur, rx, ry, rot, bool(large), bool(sweep), p)
                )
                cur = p
            else:
                break  # unknown command: stop rather than misread coordinates

    except _BadPath as exc:
        # What was read up to here is kept: half a shape placed is more use than
        # none, and above all the rest of the file still comes in.
        if warnings is not None:
            who = f" '{name}'" if name else ""
            warnings.append(
                f"Path{who}: the d attribute is malformed ({exc}) — "
                "the part that could be read was imported."
            )

    flush(False)
    return subpaths


_EPS = 1e-6


def _is_degenerate(seg: Segment) -> bool:
    """Zero-length segment with no real handles: contributes nothing but a
    duplicated anchor, which pinches bevels at the weld point. Rounded rects
    with rx = h/2 (pills) produce these on their sides."""
    p0, c1, c2, p1 = seg
    return (
        math.hypot(p1[0] - p0[0], p1[1] - p0[1]) < _EPS
        and math.hypot(c1[0] - p0[0], c1[1] - p0[1]) < _EPS
        and math.hypot(c2[0] - p1[0], c2[1] - p1[1]) < _EPS
    )


# Boolean unions/subtractions in Figma sometimes leave near-duplicate
# anchors at the seam — not exactly coincident like the pill artifact above
# (that's floating-point noise from the boolean engine, not a formula), but
# close enough that Blender's bevel/extrude turns the sliver between them
# into a thin spike.
#
# Units: the weld runs AFTER the cumulative transform, so the threshold is
# in document units — px in a Figma export — and is uniform no matter how
# the shape is nested or scaled inside groups.
#
# Threshold: anchors within 1 px of each other merge — in a
# deliberately drawn shape two anchors that close make no design sense.
# BUT the threshold is capped per subpath at a fraction of its bounding-box
# diagonal, because not every path was drawn anchor-by-anchor: outlined
# text at small sizes and tiny icons have legitimate sub-pixel anchor
# distances (the eye of a 12 px 'e', a 0.5 px corner radius). A 200 px
# clock hand gets the full 1 px weld; a 7 px glyph is automatically capped
# to ~0.2 px and keeps its detail. No setting to explain to anyone.
_WELD_EPS = 1.0
_WELD_CAP = 0.025  # max weld distance as a fraction of the subpath diagonal


def _weld_threshold(anchors: List["Anchor"]) -> float:
    xs = [a.co[0] for a in anchors]
    ys = [a.co[1] for a in anchors]
    diag = math.hypot(max(xs) - min(xs), max(ys) - min(ys))
    return min(_WELD_EPS, _WELD_CAP * diag)


def _weld_close_anchors(anchors: List["Anchor"]) -> List["Anchor"]:
    """Merge anchors sitting within the weld threshold of their neighbor.
    Keeps the earlier anchor's left handle and the later anchor's right
    handle, so the curve's shape doesn't change at the weld — only the
    redundant point disappears; deviation is bounded by the threshold.
    Vector cleanup pass for messy boolean exports; general-purpose, runs on
    every path."""
    if len(anchors) < 2:
        return anchors
    eps = _weld_threshold(anchors)
    if eps <= 0.0:
        return anchors
    out: List[Anchor] = [anchors[0]]
    for a in anchors[1:]:
        prev = out[-1]
        if math.hypot(a.co[0] - prev.co[0], a.co[1] - prev.co[1]) < eps:
            prev.handle_r = a.handle_r
            continue
        out.append(a)
    if len(out) > 2:
        first, last = out[0], out[-1]
        if math.hypot(first.co[0] - last.co[0], first.co[1] - last.co[1]) < eps:
            first.handle_l = last.handle_l
            out.pop()
    return out


# Figma's boolean union also leaves zero-WIDTH spurs where two lobes meet: the
# outline runs ~2 px along a straight line and comes straight back to the same
# point (`C483.26 193.501 482.601 193.501 481.943 193.501 H483.918`), and
# sometimes the same out-and-back is a subpath of its own
# (`M194.918 482.5H196.892C... 194.918 482.5Z`). They enclose no area, so no
# design tool shows them, but the weld can't catch them (the tip is 2 px away)
# and in Blender they are not harmless: the tip becomes a vertex INSIDE the
# triangulated cap, the GN Mesh Bevel insets the outline around it and leaves it
# where it was, and the cap triangles hinged on it fold over. Measured on a
# four-lobe shape with a 4 mm bevel (17-12-2026): 16 cap triangles flipped,
# 604 mm² of folded cap, read as long streaks across the face from each valley;
# 0 with the spurs removed, at 2, 4 and 8 mm.
#
# Only CLOSED subpaths of an UNSTROKED path: on a stroke the out-and-back is a
# visible tick, so the walker asks for this only when the element has no
# stroke, and an open path is only ever a stroke anyway. Both segments must be straight and the return
# must land on the start, each within _SPUR_TOL of the spur's own length, so the
# test means the same at any scale. A thin but real spike (a needle) has a
# base, so it doesn't return to its start and is kept.
#
# Outlining a stroke, Figma closes the round cap with the same out-and-back but
# through a few micro segments, so the return misses the start by about 1%
# (`icon/question-negative`, a 1.33 px spur). It got past the relative test,
# tore the icon into spikes and dragged its cap down to 0.44 mm where the shape
# holds 0.99 (22-12-2026). Hence the second, absolute allowance: a miss this
# small, in path units, is the same point whatever the length. It stays far
# under the base of any needle somebody drew.
_SPUR_TOL = 1e-3
_SPUR_GAP = 0.05
_SPUR_GAP_SHARE = 0.03   # and never more than this share of the spur itself


def _spur_slack(length: float) -> float:
    """How far off the return (or a control point) may be for this spur."""
    return max(_SPUR_TOL * length, min(_SPUR_GAP, _SPUR_GAP_SHARE * length))


def _is_straight(seg: Segment, length: float) -> bool:
    """Both control points on the chord's line (a line written as C)."""
    p0, c1, c2, p1 = seg
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    for c in (c1, c2):
        if abs((c[0] - p0[0]) * dy - (c[1] - p0[1]) * dx) / length > _spur_slack(length):
            return False
    return True


def _drop_spurs(segments: List[Segment]) -> List[Segment]:
    """Remove zero-width out-and-back pairs from a CLOSED subpath's segments.
    A spur made of several segments goes too, innermost pair first. A subpath
    that is nothing but a spur comes back empty."""
    segs = list(segments)
    changed = True
    while changed and len(segs) >= 2:
        changed = False
        n = len(segs)
        for k in range(n):
            out_seg, back_seg = segs[k], segs[(k + 1) % n]
            a, b, back_to = out_seg[0], out_seg[3], back_seg[3]
            length = math.hypot(b[0] - a[0], b[1] - a[1])
            if length == 0.0:
                continue
            if math.hypot(back_to[0] - a[0], back_to[1] - a[1]) > _spur_slack(length):
                continue
            if not (_is_straight(out_seg, length) and _is_straight(back_seg, length)):
                continue
            if n == 2:
                return []
            nxt = (k + 2) % n
            p0, c1, c2, p1 = segs[nxt]
            segs[nxt] = (a, c1, c2, p1)  # rejoin exactly where the spur left
            segs = [s for i, s in enumerate(segs) if i not in (k, (k + 1) % n)]
            changed = True
            break
    return segs


def _segments_to_subpath(segments: List[Segment], closed: bool, ctm,
                         drop_spurs: bool = False) -> SubPath:
    """Cubic segments -> anchors with handles, transformed by ctm.
    `drop_spurs` is the caller's to decide: it knows whether the outline is
    stroked (see _drop_spurs)."""
    segments = [s for s in segments if not _is_degenerate(s)]
    if closed and drop_spurs:
        segments = _drop_spurs(segments)
    if not segments:
        return SubPath([], closed)

    # Weld the endpoint back onto the start for closed paths
    if closed:
        first, last = segments[0][0], segments[-1][3]
        if math.hypot(first[0] - last[0], first[1] - last[1]) < _EPS:
            pass  # already welded via Z handling
    anchors: List[Anchor] = []
    n = len(segments)
    for k in range(n):
        p0, c1, c2, p1 = segments[k]
        if k == 0:
            # left handle of the very first anchor
            if closed:
                left = segments[-1][2]
            else:
                left = p0
            anchors.append(Anchor(co=p0, handle_l=left, handle_r=c1))
        else:
            anchors[-1].handle_r = c1  # already set below; keep in sync
        if k < n - 1:
            anchors.append(Anchor(co=p1, handle_l=c2, handle_r=segments[k + 1][1]))
        else:
            if closed:
                # last point coincides with first: fold handles into anchor 0
                if math.hypot(p1[0] - anchors[0].co[0], p1[1] - anchors[0].co[1]) < _EPS:
                    anchors[0].handle_l = c2
                else:
                    anchors.append(Anchor(co=p1, handle_l=c2, handle_r=p1))
            else:
                anchors.append(Anchor(co=p1, handle_l=c2, handle_r=p1))

    for a in anchors:
        a.co = mat_apply(ctm, a.co)
        a.handle_l = mat_apply(ctm, a.handle_l)
        a.handle_r = mat_apply(ctm, a.handle_r)

    # Weld in document space (post-transform) so _WELD_EPS means the same
    # distance everywhere, regardless of group scaling.
    anchors = _weld_close_anchors(anchors)
    return SubPath(anchors, closed)


# ---------------------------------------------------------------------------
# Basic shapes -> path data
# ---------------------------------------------------------------------------

_KAPPA = 0.5522847498307936  # circle-from-beziers constant


def _shape_to_subpaths(el, tag: str, ctm) -> List[SubPath]:
    def f(attr, default=0.0):
        try:
            return float(el.get(attr))
        except (TypeError, ValueError):
            return default

    if tag == "rect":
        x, y, w, h = f("x"), f("y"), f("width"), f("height")
        rx, ry = f("rx"), f("ry")
        if rx and not ry:
            ry = rx
        if ry and not rx:
            rx = ry
        rx, ry = min(rx, w / 2), min(ry, h / 2)
        if rx <= 0 or ry <= 0:
            d = f"M{x},{y} L{x+w},{y} L{x+w},{y+h} L{x},{y+h} Z"
        else:
            kx, ky = rx * _KAPPA, ry * _KAPPA
            d = (
                f"M{x+rx},{y} L{x+w-rx},{y} "
                f"C{x+w-rx+kx},{y} {x+w},{y+ry-ky} {x+w},{y+ry} "
                f"L{x+w},{y+h-ry} "
                f"C{x+w},{y+h-ry+ky} {x+w-rx+kx},{y+h} {x+w-rx},{y+h} "
                f"L{x+rx},{y+h} "
                f"C{x+rx-kx},{y+h} {x},{y+h-ry+ky} {x},{y+h-ry} "
                f"L{x},{y+ry} "
                f"C{x},{y+ry-ky} {x+rx-kx},{y} {x+rx},{y} Z"
            )
    elif tag in ("circle", "ellipse"):
        cx, cy = f("cx"), f("cy")
        rx = f("r") if tag == "circle" else f("rx")
        ry = f("r") if tag == "circle" else f("ry")
        kx, ky = rx * _KAPPA, ry * _KAPPA
        d = (
            f"M{cx+rx},{cy} "
            f"C{cx+rx},{cy+ky} {cx+kx},{cy+ry} {cx},{cy+ry} "
            f"C{cx-kx},{cy+ry} {cx-rx},{cy+ky} {cx-rx},{cy} "
            f"C{cx-rx},{cy-ky} {cx-kx},{cy-ry} {cx},{cy-ry} "
            f"C{cx+kx},{cy-ry} {cx+rx},{cy-ky} {cx+rx},{cy} Z"
        )
    elif tag == "line":
        d = f"M{f('x1')},{f('y1')} L{f('x2')},{f('y2')}"
    elif tag in ("polyline", "polygon"):
        pts = _floats(el.get("points"))
        if len(pts) < 4:
            return []
        pairs = [f"{pts[k]},{pts[k+1]}" for k in range(0, len(pts) - 1, 2)]
        d = "M" + " L".join(pairs) + (" Z" if tag == "polygon" else "")
    else:
        return []

    return [_segments_to_subpath(s, c, ctm) for s, c in parse_path_d(d)]


def rounded_rect_subpaths(x: float, y: float, w: float, h: float,
                          radii=(0.0, 0.0, 0.0, 0.0)) -> List[SubPath]:
    """A rectangle with a radius per corner (top-left, top-right,
    bottom-right, bottom-left), as document-space subpaths.

    SVG's own <rect> only has one radius for the whole shape, so this can't
    go through _shape_to_subpaths. It exists for clips a sender describes to
    us directly instead of drawing them in the SVG — see the container clip
    in payload.py."""
    tl, tr, br, bl = (max(0.0, float(r)) for r in radii)
    lim = min(abs(w), abs(h)) / 2.0
    tl, tr, br, bl = (min(r, lim) for r in (tl, tr, br, bl))
    k = _KAPPA
    d = (
        f"M{x+tl},{y} L{x+w-tr},{y} "
        f"C{x+w-tr+tr*k},{y} {x+w},{y+tr-tr*k} {x+w},{y+tr} "
        f"L{x+w},{y+h-br} "
        f"C{x+w},{y+h-br+br*k} {x+w-br+br*k},{y+h} {x+w-br},{y+h} "
        f"L{x+bl},{y+h} "
        f"C{x+bl-bl*k},{y+h} {x},{y+h-bl+bl*k} {x},{y+h-bl} "
        f"L{x},{y+tl} "
        f"C{x},{y+tl-tl*k} {x+tl-tl*k},{y} {x+tl},{y} Z"
    )
    return [_segments_to_subpath(s, c, (1, 0, 0, 1, 0, 0))
            for s, c in parse_path_d(d)]


_DASH_SAMPLES_PER_SEGMENT = 32  # bezier arc length has no closed form;
# approximate it by sampling this many straight pieces per curve segment —
# same idea as the curved-clip sampling elsewhere in this module. Fine for
# the straight lines dashing is normally used on (exact, since a straight
# segment sampled into more straight points is still exactly straight); a
# dashed CURVE comes in slightly faceted rather than true bezier
# sub-segments, which is an accepted simplification for v1.
_DASH_MIN_LEN = 1e-4  # drop a dash run shorter than this (numerical noise)


def _cubic_point(p0: Vec, c1: Vec, c2: Vec, p1: Vec, t: float) -> Vec:
    mt = 1.0 - t
    a, b, c, d = mt * mt * mt, 3 * mt * mt * t, 3 * mt * t * t, t * t * t
    return (
        a * p0[0] + b * c1[0] + c * c2[0] + d * p1[0],
        a * p0[1] + b * c1[1] + c * c2[1] + d * p1[1],
    )


def _subpath_segments(sp: SubPath) -> List[Segment]:
    """The subpath's anchors as an ordered list of cubic segments, including
    the closing segment when the subpath is closed."""
    n = len(sp.anchors)
    segs: List[Segment] = []
    for i in range(n - 1):
        a, b = sp.anchors[i], sp.anchors[i + 1]
        segs.append((a.co, a.handle_r, b.handle_l, b.co))
    if sp.closed and n > 1:
        a, b = sp.anchors[-1], sp.anchors[0]
        segs.append((a.co, a.handle_r, b.handle_l, b.co))
    return segs


def _is_straight_segment(p0: Vec, c1: Vec, c2: Vec, p1: Vec) -> bool:
    """A cubic segment whose handles sit exactly on its endpoints is a
    straight line in disguise (the convention every straight command in
    this parser already uses — see _shape_to_subpaths' line/rect corners).
    No point sampling it into 32 pieces: the two endpoints ARE the polyline."""
    return (math.hypot(c1[0] - p0[0], c1[1] - p0[1]) < _EPS
            and math.hypot(c2[0] - p1[0], c2[1] - p1[1]) < _EPS)


def _polyline_with_lengths(sp: SubPath):
    """Sample the subpath into a dense polyline: (points, cumulative arc
    length at each point). points[0] is the subpath's start; for a closed
    subpath the sampled polyline does NOT repeat the start point at the end
    (the closing segment already leads back to it). Straight segments keep
    just their two endpoints (exact, and keeps a dashed straight LINE — the
    common case — down to 2 points per dash instead of ~9)."""
    segs = _subpath_segments(sp)
    if not segs:
        return [], []
    points: List[Vec] = [segs[0][0]]
    for p0, c1, c2, p1 in segs:
        if _is_straight_segment(p0, c1, c2, p1):
            points.append(p1)
        else:
            for k in range(1, _DASH_SAMPLES_PER_SEGMENT + 1):
                points.append(_cubic_point(p0, c1, c2, p1, k / _DASH_SAMPLES_PER_SEGMENT))
    lengths = [0.0]
    for a, b in zip(points, points[1:]):
        lengths.append(lengths[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
    return points, lengths


def stroke_ribbon_bbox(subpaths, half_pen: float):
    """Bounding box of the ribbon a stroke sweeps: the centre line offset by
    half a pen to EACH SIDE, which is not the same as its box padded on all
    four sides.

    Measured on a real import (0.54.1): an 80x0 centre line with an 8 pen
    produces an 80x8 mesh, because the sweep grows perpendicular to the path
    and a butt cap adds nothing along it. Padding X as well pushed the
    gradient 4.5% down the line. Caps that DO extend (round/square) are the
    caller's business — it passes the already extended subpaths."""
    xs: List[float] = []
    ys: List[float] = []
    for sp in subpaths or []:
        points, _ = _polyline_with_lengths(sp)
        if len(points) < 2:
            if points:
                xs.extend((points[0][0] - half_pen, points[0][0] + half_pen))
                ys.extend((points[0][1] - half_pen, points[0][1] + half_pen))
            continue
        seq = list(points) + ([points[0]] if sp.closed else [])
        for a, b in zip(seq, seq[1:]):
            dx, dy = b[0] - a[0], b[1] - a[1]
            ln = math.hypot(dx, dy)
            if ln < 1e-12:
                continue
            nx, ny = -dy / ln * half_pen, dx / ln * half_pen
            for p in (a, b):
                xs.extend((p[0] + nx, p[0] - nx))
                ys.extend((p[1] + ny, p[1] - ny))
    if not xs:
        return None
    return (min(xs), min(ys), max(xs), max(ys))


def _point_at_length(points, lengths, s: float) -> Vec:
    if s <= 0.0:
        return points[0]
    if s >= lengths[-1]:
        return points[-1]
    lo, hi = 0, len(lengths) - 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if lengths[mid] <= s:
            lo = mid
        else:
            hi = mid
    seg_len = lengths[hi] - lengths[lo]
    t = (s - lengths[lo]) / seg_len if seg_len > 1e-12 else 0.0
    p0, p1 = points[lo], points[hi]
    return (p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t)


def _emit_dash(points, lengths, s0: float, s1: float, out: List[SubPath]):
    if s1 - s0 < _DASH_MIN_LEN:
        return
    p0, p1 = _point_at_length(points, lengths, s0), _point_at_length(points, lengths, s1)
    # Straight handles (handle == anchor): a dash is a polyline, same
    # convention the rest of the parser uses for straight segments.
    anchors = [Anchor(co=p0, handle_l=p0, handle_r=p0)]
    for pt, ln in zip(points, lengths):
        if s0 < ln < s1:
            anchors.append(Anchor(co=pt, handle_l=pt, handle_r=pt))
    anchors.append(Anchor(co=p1, handle_l=p1, handle_r=p1))
    out.append(SubPath(anchors=anchors, closed=False))


def dash_subpaths(subpaths: List[SubPath], pattern, offset: float = 0.0) -> List[SubPath]:
    """SVG stroke-dasharray: replace each subpath with its dash runs (the
    gaps between them are simply dropped, so a dashed line becomes several
    short open subpaths instead of one long one).

    Only meant for stroke-only paths — see walker.py, which is the only
    caller and decides when a path qualifies. A closed subpath dashes
    around its whole perimeter once, starting at its first anchor (no
    attempt to make the seam symmetric if the pattern doesn't divide the
    perimeter evenly — an accepted simplification, real dashed strokes in
    UI design are overwhelmingly open lines/dividers).

    An invalid pattern (empty, all-zero, or containing a negative value —
    the SVG spec says stroke-dasharray is then ignored, rendered solid)
    returns `subpaths` unchanged, same shape, same object."""
    pat = list(pattern)
    if not pat or any(v < 0 for v in pat) or sum(pat) <= 0:
        return subpaths
    if len(pat) % 2 == 1:  # SVG: an odd-length list repeats itself once
        pat = pat + pat
    total_pattern = sum(pat)

    out: List[SubPath] = []
    for sp in subpaths:
        points, lengths = _polyline_with_lengths(sp)
        total = lengths[-1] if lengths else 0.0
        if total <= 0.0:
            continue

        # Where in the (dash, gap, dash, gap...) cycle does path-length 0
        # fall, given the offset? Walk the pattern virtually to find it.
        phase = offset % total_pattern
        idx = 0
        while phase >= pat[idx]:
            phase -= pat[idx]
            idx = (idx + 1) % len(pat)
        remaining = pat[idx] - phase
        drawing = (idx % 2 == 0)  # the pattern always starts on a dash

        s = 0.0
        run_start = 0.0 if drawing else None
        while s < total:
            step = min(remaining, total - s)
            s += step
            remaining -= step
            if remaining <= 1e-9:
                if drawing:
                    _emit_dash(points, lengths, run_start, s, out)
                    run_start = None
                else:
                    run_start = s
                idx = (idx + 1) % len(pat)
                remaining = pat[idx]
                drawing = not drawing
        if drawing and run_start is not None:
            _emit_dash(points, lengths, run_start, total, out)
    return out


_RECT_TOL = 1e-3  # document units; Figma writes 6 decimals


def as_rounded_rect(sp: SubPath, tol: float = _RECT_TOL):
    """(x, y, w, h, (tl, tr, br, bl)) when this subpath is an axis-aligned
    rectangle, with or without rounded corners. None otherwise.

    Worth recognising because offsetting a rounded rectangle is exact and
    trivial (box grows by d, every radius grows by d) while offsetting an
    arbitrary bezier outline is not. Measured on a fixture with radius 24
    and a pen of 8: scaling about the bbox leaves the inner radius at 19.6
    where the design says 16, a 22% error that shows in a corner. Every
    container border in a UI is a rectangle, so the exact path covers the
    cases that matter and the scaling stays as the fallback.

    Detection is geometric, on the final subpath, so it also catches the
    rounded rects Figma emits as a plain <path> instead of a <rect>."""
    if not sp.closed or not (4 <= len(sp.anchors) <= 8):
        return None
    xs = [a.co[0] for a in sp.anchors]
    ys = [a.co[1] for a in sp.anchors]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    w, h = x1 - x0, y1 - y0
    if w <= tol or h <= tol:
        return None
    for a in sp.anchors:
        # every anchor on the boundary, and every handle running along an
        # edge (a rounded rect's handles are axis-aligned by construction)
        if not (abs(a.co[0] - x0) <= tol or abs(a.co[0] - x1) <= tol
                or abs(a.co[1] - y0) <= tol or abs(a.co[1] - y1) <= tol):
            return None
        for hp in (a.handle_l, a.handle_r):
            if abs(hp[0] - a.co[0]) > tol and abs(hp[1] - a.co[1]) > tol:
                return None
    radii = []
    for cx, cy in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)):  # tl tr br bl
        # the two anchors of a rounded corner sit at distance r from it
        # along each edge, so the corner's radius is the nearest anchor
        r = min(max(abs(a.co[0] - cx), abs(a.co[1] - cy)) for a in sp.anchors)
        radii.append(0.0 if r <= tol else r)
    # A rounded rect has one anchor per sharp corner and two per rounded one,
    # and nothing else. That's what tells this apart from any other eight-point
    # blob whose points happen to sit on its own bbox. Corners can be mixed:
    # cutting a rounded rect with a rounded clip leaves some of each.
    #
    # Minus the anchors two corners SHARE. When the radii at both ends of a side
    # add up to that side's length, the straight run between them is zero long
    # and their two anchors land on the same point, so the count is one lower
    # per side that happens on. That is the pill (a radius at 100%, where left
    # and right vanish and eight anchors arrive as six) and, with all four sides
    # gone, the circle — which IS a rounded rect with r = w/2 = h/2 and reads as
    # one. Until 0.77.21 the count was flat and a pill-shaped container was
    # refused, so nothing under it ever got cut as the radius swept up to
    # 100%.
    #
    # The parser welds anchors closer than a unit (_WELD_EPS), so a radius a
    # hair under 100% arrives already merged while the arithmetic still reads
    # 153.9 + 153.9 against a side of 308. The allowance is that weld, and the
    # radii snap to half the side on a merged side, which is the shape the weld
    # actually left behind rather than an approximation on top of it.
    radii = list(radii)
    expected = 4 + sum(1 for r in radii if r > tol)
    missing = expected - len(sp.anchors)
    if missing:
        # Explain the shortfall, and only then: a side whose two radii add up to
        # its length has no straight run and shares one anchor. The allowance is
        # the weld and not _RECT_TOL, and it is applied ONLY when an anchor is
        # genuinely absent, so a radius one unit short of 100% (where the weld
        # left both anchors in place) is not read as a pill.
        for (i, j), side in ((( 0, 1), w), ((1, 2), h), ((2, 3), w),
                             ((3, 0), h)):
            if missing <= 0:
                break
            if radii[i] <= tol or radii[j] <= tol:
                continue
            if abs(radii[i] + radii[j] - side) <= _WELD_EPS:
                radii[i] = radii[j] = side / 2.0
                missing -= 1
    if missing:
        return None
    # And a rounded corner has to be an ARC, not a chamfer. Without this an
    # octagon whose eight points sit on its own bbox reads as a rounded rect of
    # radius 20 and would come back out with arcs where the design has straight
    # cuts. An arc's handles run along the edges at kappa times the radius; a
    # chamfer's sit on the anchor.
    for cx, cy in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)):
        r = min(max(abs(a.co[0] - cx), abs(a.co[1] - cy)) for a in sp.anchors)
        if r <= tol:
            continue
        near = [a for a in sp.anchors
                if max(abs(a.co[0] - cx), abs(a.co[1] - cy)) <= r + tol]
        want = r * _KAPPA
        if not any(abs(math.hypot(h[0] - a.co[0], h[1] - a.co[1]) - want)
                   <= max(tol, want * 0.05)
                   for a in near for h in (a.handle_l, a.handle_r)):
            return None
    return (x0, y0, w, h, tuple(radii))


def offset_subpaths(subpaths, d: float):
    """Grow (d > 0) or shrink (d < 0) a shape by `d` on every side.

    Exact for rectangles, rounded or not. Anything else falls back to the
    bbox scaling of `inset_subpaths`, which keeps the silhouette right and
    only approximates corner radii."""
    if d == 0.0:
        return list(subpaths)
    out = []
    for sp in subpaths:
        rect = as_rounded_rect(sp)
        if rect is None:
            out.extend(inset_subpaths([sp], -d))
            continue
        x, y, w, h, radii = rect
        if w + 2 * d <= 0.0 or h + 2 * d <= 0.0:
            out.append(sp)  # would collapse: leave it alone
            continue
        # A square corner stays square. SVG joins strokes with a miter by
        # default, so the outside of a right-angled border comes to a point;
        # rounding it would be the 'round' join, which is not what the design
        # says (a 32 px border's outer contour would otherwise come in
        # rounded). A corner that IS rounded grows and shrinks with the
        # offset, which is the true offset of an arc.
        out.extend(rounded_rect_subpaths(
            x - d, y - d, w + 2 * d, h + 2 * d,
            tuple(max(0.0, r + d) if r > _RECT_TOL else 0.0 for r in radii),
        ))
    return out


def inset_subpaths_edges(subpaths, edges):
    """Shrink a shape by a different amount on each side: (left, top, right,
    bottom) in document coordinates, so top is the low-y side.

    A border doesn't always run all the way round. Figma exports a per-side
    stroke as a filled band along that side, and the background underneath
    has to give way on that side only (e.g. the divider under a card). Exact
    for rectangles; any other outline is left alone, because
    cutting one side off an arbitrary bezier contour isn't a scale."""
    if not any(e > 0.0 for e in edges):
        return list(subpaths)
    if max(edges) - min(edges) <= _RECT_TOL:
        return offset_subpaths(subpaths, -edges[0])
    left, top, right, bottom = edges
    out = []
    for sp in subpaths:
        rect = as_rounded_rect(sp)
        if rect is None:
            out.append(sp)
            continue
        x, y, w, h, radii = rect
        nw, nh = w - left - right, h - top - bottom
        if nw <= 0.0 or nh <= 0.0:
            out.append(sp)
            continue
        tl, tr, br, bl = radii
        out.extend(rounded_rect_subpaths(
            x + left, y + top, nw, nh,
            (max(0.0, tl - max(left, top)), max(0.0, tr - max(right, top)),
             max(0.0, br - max(right, bottom)), max(0.0, bl - max(left, bottom))),
        ))
    return out


def reverse_subpath(sp: SubPath) -> SubPath:
    """Same outline, opposite winding. Reversing swaps which side each
    handle is on, so they swap with the anchors."""
    return SubPath(
        anchors=[Anchor(co=a.co, handle_l=a.handle_r, handle_r=a.handle_l)
                 for a in reversed(sp.anchors)],
        closed=sp.closed,
    )


def ring_subpaths(subpaths, half_pen: float):
    """A closed outline plus its pen width, as the filled band the renderer
    would paint: the outline grown by half a pen, with the outline shrunk by
    half a pen as a hole inside it.

    This is what a stroke IS, drawn as a shape. Blender then extrudes it like
    any other fill instead of sweeping a profile along the curve, so a border
    ends up the same height as everything else in the design.

    The hole winds the other way so the ring reads as a ring under the
    non-zero fill rule too, not just even-odd."""
    if half_pen <= 0.0:
        return list(subpaths)
    outer = offset_subpaths(subpaths, half_pen)
    inner = offset_subpaths(subpaths, -half_pen)
    return outer + [reverse_subpath(sp) for sp in inner]


def inset_subpaths(subpaths, amount: float):
    """Shrink a shape by `amount` on every side, scaling about its own bbox
    centre. Corner radii scale with it, which for the border widths this is
    used on (1-2 px on a 320 px card) is invisible — and unlike a curve
    offset it also works in Geometry Nodes mode, where the curve has to
    arrive already correct.

    Lives here, in the bpy-free layer, because both sides need it: the
    builder shrinks a filled shape by half its pen, and payload.py needs the
    same shrink BEFORE a container clip so the clip meets the body it will
    actually build."""
    xs = [a.co[0] for sp in subpaths for a in sp.anchors]
    ys = [a.co[1] for sp in subpaths for a in sp.anchors]
    if not xs:
        return subpaths
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    w, h = x1 - x0, y1 - y0
    if w <= 2 * amount or h <= 2 * amount:
        return subpaths  # would collapse the shape: leave it alone
    sx, sy = (w - 2 * amount) / w, (h - 2 * amount) / h
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0

    def scaled(p):
        return (cx + (p[0] - cx) * sx, cy + (p[1] - cy) * sy)

    return [
        SubPath(
            anchors=[
                Anchor(co=scaled(a.co), handle_l=scaled(a.handle_l),
                       handle_r=scaled(a.handle_r))
                for a in sp.anchors
            ],
            closed=sp.closed,
        )
        for sp in subpaths
    ]


_INSIDE_SAMPLES = 12  # points per curved segment when sampling a region outline


def _subpath_polygon(sp: SubPath, samples: int = _INSIDE_SAMPLES) -> List[Vec]:
    """The subpath as a closed polygon whose vertices all sit ON the curve, so
    a convex arc is cut by its chords and the polygon is never LARGER than the
    shape it approximates.

    That direction is the whole point: this feeds a containment test, and a
    polygon that can only be smaller can only ever answer "not inside" when
    the truth is "inside" — never the other way round. Erring towards keeping
    a clip is free; erring towards dropping one changes what you see."""
    pts: List[Vec] = []
    for (p0, c1, c2, p1) in _subpath_segments(sp):
        if _is_straight_segment(p0, c1, c2, p1):
            pts.append(p0)
        else:
            for k in range(samples):
                pts.append(_cubic_point(p0, c1, c2, p1, k / samples))
    if not sp.closed and sp.anchors:
        pts.append(sp.anchors[-1].co)
    out: List[Vec] = []
    for p in pts:
        if not out or abs(p[0] - out[-1][0]) > _EPS or abs(p[1] - out[-1][1]) > _EPS:
            out.append(p)
    return out


def _point_in_polygon(pt: Vec, poly: List[Vec]) -> bool:
    """Even-odd ray cast. A point exactly on the boundary is undefined, which
    is fine here: callers keep a safety margin on purpose."""
    x, y = pt
    inside = False
    n = len(poly)
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        if (y0 > y) != (y1 > y):
            xc = x0 + (y - y0) * (x1 - x0) / (y1 - y0)
            if x < xc:
                inside = not inside
    return inside


def _seg_hits_rect(a: Vec, b: Vec, rect) -> bool:
    """Any part of segment a-b inside or on the axis-aligned rect
    (x0, y0, x1, y1). Liang-Barsky, so it costs four comparisons."""
    x0, y0, x1, y1 = rect
    dx, dy = b[0] - a[0], b[1] - a[1]
    t0, t1 = 0.0, 1.0
    for p, q in ((-dx, a[0] - x0), (dx, x1 - a[0]),
                 (-dy, a[1] - y0), (dy, y1 - a[1])):
        if p == 0.0:
            if q < 0.0:
                return False  # parallel and outside this edge
            continue
        r = q / p
        if p < 0.0:
            if r > t1:
                return False
            t0 = max(t0, r)
        else:
            if r < t0:
                return False
            t1 = min(t1, r)
    return True


def rect_inside_subpaths(rect, subpaths, samples: int = _INSIDE_SAMPLES) -> bool:
    """True when the axis-aligned rect (x0, y0, x1, y1) lies ENTIRELY inside
    the region the subpaths enclose.

    What it is for: a container clip is applied as a Boolean per object, and on
    a real screen most of those Booleans cut nothing at all — the shape sits
    well inside the frame. Measured on a role-templates screen, 191 of 205
    clip modifiers were redundant, and dropping them took moving the port from
    1553 ms to 535 ms with a byte-identical result.

    The test is a rectangle against one closed outline, and it is deliberately
    conservative on three counts: a clip with holes returns False (a shape
    could sit inside a hole), the outline is sampled INTO the shape
    (_subpath_polygon), and the caller pads the rect by whatever the finished
    geometry will grow. Corners inside plus no outline edge reaching into the
    rect proves containment: if any part of the rect were outside, the outline
    would have to pass through it."""
    polys = [_subpath_polygon(sp, samples) for sp in subpaths or [] if sp.closed]
    polys = [p for p in polys if len(p) >= 3]
    if len(polys) != 1:
        return False
    poly = polys[0]
    x0, y0, x1, y1 = rect
    corners = ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
    if not all(_point_in_polygon(c, poly) for c in corners):
        return False
    n = len(poly)
    for i in range(n):
        if _seg_hits_rect(poly[i], poly[(i + 1) % n], rect):
            return False
    return True


_CLIP_FIT_SAMPLES = 24   # points per curved segment on the SHAPE being tested
_CLIP_EDGE_SAMPLES = 64  # ... and on the clip outline, which needs more


def _dist_point_segment(p: Vec, a: Vec, b: Vec) -> float:
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = dx * dx + dy * dy
    if length <= 0.0:
        return math.hypot(p[0] - a[0], p[1] - a[1])
    t = ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / length
    t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
    return math.hypot(p[0] - a[0] - t * dx, p[1] - a[1] - t * dy)


def subpaths_inside_clip(subpaths, clip_subpaths, tol: float = 0.0,
                         clearance: float = 0.0) -> bool:
    """True when this SHAPE fits inside the clip, so the clip has nothing to
    cut off it.

    The bbox test next door (rect_inside_subpaths) can't answer this, and on a
    rounded container it can't ever say yes for anything that bleeds to an
    edge: the box of a rounded shape has square corners, so it pokes out of
    the clip's arc at all four corners even when the shape's own radius is
    identical to the clip's. Measured on an event-details screen, the nav
    panel (240x1082, radius 16 against a clip of radius 16) came out 0.001
    document units outside, and that micron was buying it a Boolean whose cut
    face has no bevel.

    So this measures the outline instead, and it needs a tolerance because both
    curves are compared as sampled polylines. `tol` is how far outside the clip
    a point may sit and still count as inside; it has to beat the clip's own
    chord error, which is r*7.5e-5 at _CLIP_EDGE_SAMPLES (0.001 for a radius of
    16, 0.04 for a radius of 500) plus the shape's, r*5.4e-4. What it costs when
    it's wrong is that much overhang left uncut, tenths of a micron at UI radii.

    `clearance` is how far INSIDE the boundary every point has to sit, for the
    caller that knows the finished geometry will grow (native mode's bevel
    grows the silhouette by its radius per side; GN's Mesh Bevel cuts inward
    and needs none). Conservative in the safe direction on every count that
    isn't measurable: a clip with holes, or anything degenerate, answers False
    and keeps the Boolean."""
    if not subpaths or not clip_subpaths:
        return False
    clips = [_subpath_polygon(c, _CLIP_EDGE_SAMPLES)
             for c in clip_subpaths if c.closed]
    clips = [c for c in clips if len(c) >= 3]
    if len(clips) != 1:
        return False  # holes: a shape could sit inside one, so don't guess
    clip = clips[0]
    n = len(clip)
    cx0, cy0, cx1, cy1 = _polygon_bbox(clip)
    need = clearance - tol
    for sp in subpaths:
        if paints_nothing(sp):
            continue
        pts = _subpath_polygon(sp, _CLIP_FIT_SAMPLES)
        if not pts:
            return False
        for p in pts:
            # Cheap reject first: outside the clip's own box by more than the
            # tolerance can't be inside it.
            if (p[0] < cx0 - tol or p[0] > cx1 + tol
                    or p[1] < cy0 - tol or p[1] > cy1 + tol):
                return False
            d = min(_dist_point_segment(p, clip[i], clip[(i + 1) % n])
                    for i in range(n))
            if not _point_in_polygon(p, clip):
                d = -d
            if d < need:
                return False
    return True


def paints_nothing(sp: SubPath, tol: float = 1e-9) -> bool:
    """True when this subpath can't enclose any area, so as part of a FILL it
    paints nothing at all and no clip has anything to do with it.

    Figma exports a per-side border as a band per side, and the sides with no
    border come out as zero-width lines: three of the four subpaths of a
    nav-panel border are 2-point lines along the panel's other three edges.
    They paint nothing, but they reach the screen's square corner, and that was
    enough to buy the object a Boolean it had no use for.

    The test is the box of the CONTROL HULL, handles included, being flat in one
    axis. A curve lies inside its control hull, so a flat hull encloses nothing:
    that makes this provably safe, unlike a shoelace over the anchors, which
    would also read zero for a two-anchor lens whose handles bulge."""
    xs, ys = [], []
    for a in sp.anchors:
        for p in (a.co, a.handle_l, a.handle_r):
            xs.append(p[0])
            ys.append(p[1])
    if not xs:
        return True
    return (max(xs) - min(xs) <= tol) or (max(ys) - min(ys) <= tol)


def _in_rounded_rect(p: Vec, rr, tol: float) -> bool:
    """Is this point inside an (x, y, w, h, radii) rounded rect, tol to spare?"""
    x0, y0, w, h, (tl, tr, br, bl) = rr
    x1, y1 = x0 + w, y0 + h
    if not (x0 - tol <= p[0] <= x1 + tol and y0 - tol <= p[1] <= y1 + tol):
        return False
    for (cx, cy, r, sx, sy) in ((x0, y0, tl, 1, 1), (x1, y0, tr, -1, 1),
                                (x1, y1, br, -1, -1), (x0, y1, bl, 1, -1)):
        if r <= tol:
            continue
        # Inside this corner's r-by-r square, the boundary is the arc.
        dx, dy = (p[0] - cx) * sx, (p[1] - cy) * sy
        if dx < r and dy < r:
            ax, ay = r - dx, r - dy  # distance from the arc's centre
            if math.hypot(ax, ay) > r + tol:
                return False
    return True


def _winding(anchors) -> float:
    """Twice the signed area through the anchors: only its sign is of use."""
    n = len(anchors)
    return sum(anchors[i].co[0] * anchors[(i + 1) % n].co[1]
               - anchors[(i + 1) % n].co[0] * anchors[i].co[1] for i in range(n))


def clip_rounded_rects(subpaths, clip_subpaths, tol: float = 0.05):
    """Cut a rectangular shape against a rounded-rect clip, in 2D and exactly.
    Returns the cut subpaths (an empty list if nothing survives), or None when
    the pair isn't one this can answer, so the caller falls back to the 3D
    Boolean mask.

    The approach: subtract the mask from the VECTORS before the shape
    becomes a curve, instead of intersecting solids afterwards. It
    fixes what a Boolean can't — the cut face arrives with no bevel while the
    rest of the object has one, and the cut wall comes out faceted — and it
    costs nothing to evaluate, because there's no modifier left.

    Restricted on purpose to what can be answered exactly: an axis-aligned
    rounded rect against another. That's what a container clip always is, and
    it covers the shapes that bleed into one (a panel, a bar, a scrollbar). The
    intersection of two such rects is a third one: the overlap box, with each
    corner taking the radius of whichever shape has a corner there, or the
    LARGER of the two when both do (the wider arc cuts more, so its region is
    the one inside). A corner that lands mid-arc, or a radius that no longer
    fits the overlap, means the result isn't a rounded rect at all: that's the
    None. Holes need no special case, because cutting each subpath separately
    is exactly (A - B) ∩ C = (A ∩ C) - (B ∩ C)."""
    if not subpaths or not clip_subpaths:
        return None
    closed = [c for c in clip_subpaths if c.closed]
    if len(closed) != 1:
        return None
    clip = as_rounded_rect(closed[0])
    if clip is None:
        return None
    cx0, cy0, cw, ch, cr = clip
    cx1, cy1 = cx0 + cw, cy0 + ch
    out: List[SubPath] = []
    changed = False
    for sp in subpaths:
        if paints_nothing(sp):
            # Passed through untouched: it isn't a rectangle and it doesn't
            # matter, because it paints nothing wherever it ends up.
            out.append(sp)
            continue
        rr = as_rounded_rect(sp)
        if rr is None:
            return None
        ax0, ay0, aw, ah, ar = rr
        ax1, ay1 = ax0 + aw, ay0 + ah
        x0, y0 = max(ax0, cx0), max(ay0, cy0)
        x1, y1 = min(ax1, cx1), min(ay1, cy1)
        if x1 - x0 <= tol or y1 - y0 <= tol:
            changed = True
            continue  # nothing of this subpath is inside the clip
        radii = []
        for i, (px, py) in enumerate(((x0, y0), (x1, y0), (x1, y1), (x0, y1))):
            corners = (((ax0, ay0), (ax1, ay0), (ax1, ay1), (ax0, ay1))[i],
                       ((cx0, cy0), (cx1, cy0), (cx1, cy1), (cx0, cy1))[i])
            r = 0.0
            for (qx, qy), src in zip(corners, (ar[i], cr[i])):
                if abs(px - qx) <= tol and abs(py - qy) <= tol:
                    r = max(r, src)
            radii.append(r)
            # A corner of the overlap that neither shape owns has to be a
            # genuine crossing of two straight edges. Land it inside either
            # shape's corner arc and the real boundary curves there, so the
            # rectangle we'd emit would poke outside it.
            if r <= tol and not (_in_rounded_rect((px, py), rr, tol)
                                 and _in_rounded_rect((px, py), clip, tol)):
                return None
        lim = min(x1 - x0, y1 - y0) / 2.0
        if any(r > lim + tol for r in radii):
            return None  # the intersection isn't a rounded rect
        if (abs(x0 - ax0) > tol or abs(y0 - ay0) > tol
                or abs((x1 - x0) - aw) > tol or abs((y1 - y0) - ah) > tol
                or any(abs(r - s) > tol for r, s in zip(radii, ar))):
            changed = True
        cut = rounded_rect_subpaths(x0, y0, x1 - x0, y1 - y0, radii)
        # Rebuilt from its numbers, so it comes out winding the standard way. A
        # hole winds the other way (ring_subpaths), and losing that turned a
        # border cut by its container into a solid plate under the non-zero
        # rule: a text field in `alert-details` came in filled, 67.715 mm2
        # where the ring has 807 (22-12-2026).
        if any(_winding(c.anchors) * _winding(sp.anchors) < 0.0 for c in cut):
            cut = [reverse_subpath(c) for c in cut]
        out.extend(cut)
    # Nothing to cut: hand back the caller's own list, so it can tell by
    # identity that this clip left the shape alone and count only real cuts.
    return out if changed else subpaths


# ---------------------------------------------------------------------------
# The exact cut for ANY shape against a rounded rect
#
# `clip_rounded_rects` above answers a rectangle against a rounded rect with
# arithmetic. This answers a glyph, a star, a circle, an icon: anything. It is
# still not a general path boolean — the CLIP has to be a rounded rect, which a
# container clip always is — and that restriction is what keeps it small, because
# the whole problem reduces to crossing a cubic with a straight line.
#
# Three facts do the work, and none of them is an approximation:
#
#   1. A line's equation is AFFINE, so f(B(t)) for a cubic B is a cubic
#      polynomial whose Bernstein coefficients are just f of the four control
#      points. The crossings come out of a closed-form cubic solve (Cardano),
#      not out of sampling.
#   2. Splitting a cubic at a parameter is EXACT (De Casteljau): the curve does
#      not move, only its parametrisation. Same fact the adaptive subdivision of
#      0.65.0 rests on.
#   3. The bridge between where the outline leaves and where it comes back is a
#      straight run along the clip's own edge, which is exactly representable.
#
# What is NOT done here is the rounded CORNER, where the boundary is an arc
# (crossing a cubic with a circle is degree six and has no closed form). Instead
# of approximating it, the result is verified against the true rounded rect at
# the end and the whole answer is withdrawn if anything falls outside. So the
# answer is exact or it does not exist; it is never nearly right.
# ---------------------------------------------------------------------------

def _cubic_roots(a: float, b: float, c: float, d: float) -> List[float]:
    """Real roots of a t^3 + b t^2 + c t + d, unfiltered."""
    eps = 1e-12
    if abs(a) < eps:
        if abs(b) < eps:
            return [] if abs(c) < eps else [-d / c]
        disc = c * c - 4.0 * b * d
        if disc < 0.0:
            return []
        s = math.sqrt(disc)
        return [(-c + s) / (2.0 * b), (-c - s) / (2.0 * b)]
    b, c, d = b / a, c / a, d / a
    shift = b / 3.0
    p = c - b * b / 3.0
    q = 2.0 * b * b * b / 27.0 - b * c / 3.0 + d
    disc = q * q / 4.0 + p * p * p / 27.0
    if disc > eps:                                    # one real root
        s = math.sqrt(disc)
        return [_cbrt(-q / 2.0 + s) + _cbrt(-q / 2.0 - s) - shift]
    if disc >= -eps:                                  # a double root
        u = _cbrt(-q / 2.0)
        return [2.0 * u - shift, -u - shift]
    r = math.sqrt(-p * p * p / 27.0)                  # three real roots
    phi = math.acos(max(-1.0, min(1.0, -q / (2.0 * r))))
    m = 2.0 * math.sqrt(-p / 3.0)
    return [m * math.cos((phi + 2.0 * math.pi * k) / 3.0) - shift
            for k in range(3)]


def _cbrt(v: float) -> float:
    return math.copysign(abs(v) ** (1.0 / 3.0), v)


def _seg_point(seg, t: float) -> Vec:
    (x0, y0), (x1, y1), (x2, y2), (x3, y3) = seg
    mt = 1.0 - t
    a, b, c, d = mt * mt * mt, 3 * mt * mt * t, 3 * mt * t * t, t * t * t
    return (a * x0 + b * x1 + c * x2 + d * x3,
            a * y0 + b * y1 + c * y2 + d * y3)


def _seg_split(seg, t: float):
    """De Casteljau: the two halves, both exact."""
    def mid(p, q):
        return (p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t)
    p0, p1, p2, p3 = seg
    a, b, c = mid(p0, p1), mid(p1, p2), mid(p2, p3)
    d, e = mid(a, b), mid(b, c)
    f = mid(d, e)
    return (p0, a, d, f), (f, e, c, p3)


def _seg_between(seg, t0: float, t1: float):
    if t0 <= 0.0 and t1 >= 1.0:
        return seg
    if t0 > 0.0:
        seg = _seg_split(seg, t0)[1]
        if t1 < 1.0:
            t1 = (t1 - t0) / (1.0 - t0)
    if t1 < 1.0:
        seg = _seg_split(seg, t1)[0]
    return seg


def _seg_crossings(seg, f) -> List[float]:
    """Where this cubic crosses the line f = 0, as sorted parameters in (0, 1).

    f is affine, so f(B(t)) is the cubic with Bernstein coefficients f(P0..P3).
    Converting those to the power basis and solving is closed form."""
    d0, d1, d2, d3 = (f(p) for p in seg)
    a = -d0 + 3.0 * d1 - 3.0 * d2 + d3
    b = 3.0 * d0 - 6.0 * d1 + 3.0 * d2
    c = -3.0 * d0 + 3.0 * d1
    return sorted(t for t in _cubic_roots(a, b, c, d0) if 1e-9 < t < 1.0 - 1e-9)


def _seg_bbox(seg):
    xs = [p[0] for p in seg]
    ys = [p[1] for p in seg]
    return (min(xs), min(ys), max(xs), max(ys))


def _seg_reverse(seg):
    return (seg[3], seg[2], seg[1], seg[0])


# How far a curve's control-hull box may still be from settling before a
# crossing is called found. Ten nanometres at design scale: five orders of
# magnitude under _CLIP_FIT_TOL, and tightening it further only costs time (the
# search is 0.50 ms at this value against 0.66 at 1e-7, measured).
_CROSS_TOL = 1e-5
# Two curves that lie along each other cross infinitely often. Past this many
# hits the honest answer is not to answer, and the caller keeps its mask.
_CROSS_LIMIT = 64
# How far a kappa bezier quarter-arc can sit from the true circle it draws, as a
# fraction of the radius. A cut that rides the clip's own bezier corner is then
# that far from the circle the inside test measures against, so the final check
# has to allow it or the cut would reject its own bridge on a big radius.
# Bounded analytically at ~2.7e-4; measured 0.005 on a radius of 30 (1.7e-4).
_ARC_CIRCLE_SLACK = 4.0e-4


def _curve_crossings(sa, sb, tol: float = _CROSS_TOL, limit: int = _CROSS_LIMIT):
    """Where two cubics cross, as (parameter on sa, parameter on sb) pairs.
    None when they overlap along a stretch instead of crossing at points.

    By recursive subdivision of the control hulls. A curve lies INSIDE its own
    hull, so two hulls that don't touch can't hide a crossing: that makes the
    search provably complete, unlike sampling, which can step over one. It ends
    when both hulls are smaller than `tol`.

    Crossing a cubic with a circle would be degree six and crossing two cubics
    has no closed form either, so unlike the straight-edge case there is no
    formula here. What there is instead is a bound that cannot miss."""
    out = []
    stack = [(sa, 0.0, 1.0, sb, 0.0, 1.0)]
    while stack:
        if len(out) > limit:
            return None
        a, a0, a1, b, b0, b1 = stack.pop()
        ax0, ay0, ax1, ay1 = _seg_bbox(a)
        bx0, by0, bx1, by1 = _seg_bbox(b)
        if ax1 < bx0 or bx1 < ax0 or ay1 < by0 or by1 < ay0:
            continue
        wa = max(ax1 - ax0, ay1 - ay0)
        wb = max(bx1 - bx0, by1 - by0)
        if wa <= tol and wb <= tol:
            out.append(((a0 + a1) / 2.0, (b0 + b1) / 2.0))
            continue
        if wa >= wb:
            am = (a0 + a1) / 2.0
            left, right = _seg_split(a, 0.5)
            stack.append((left, a0, am, b, b0, b1))
            stack.append((right, am, a1, b, b0, b1))
        else:
            bm = (b0 + b1) / 2.0
            left, right = _seg_split(b, 0.5)
            stack.append((a, a0, a1, left, b0, bm))
            stack.append((a, a0, a1, right, bm, b1))
    out.sort()
    merged = []            # a tangency arrives as a cluster of neighbouring hulls
    for ta, tb in out:
        if merged and abs(ta - merged[-1][0]) < 1e-5 and abs(tb - merged[-1][1]) < 1e-5:
            continue
        merged.append((ta, tb))
    return merged


def _corner_arcs(rect):
    """The clip's rounded corners as cubics, plus each one's circle.

    Built with the SAME kappa formula `rounded_rect_subpaths` uses, on purpose:
    that makes them literally the curve the container paints, so a shape cut
    against them lands exactly on the container's own edge instead of a
    hairline off it. Cutting against the mathematical circle would not.

    Returns [(arc segment, circle centre, radius), ...], rounded corners only."""
    x, y, w, h, (tl, tr, br, bl) = rect
    k = _KAPPA
    out = []
    if tl > 0:
        out.append((((x, y + tl), (x, y + tl - tl * k),
                     (x + tl - tl * k, y), (x + tl, y)), (x + tl, y + tl), tl))
    if tr > 0:
        out.append((((x + w - tr, y), (x + w - tr + tr * k, y),
                     (x + w, y + tr - tr * k), (x + w, y + tr)),
                    (x + w - tr, y + tr), tr))
    if br > 0:
        out.append((((x + w, y + h - br), (x + w, y + h - br + br * k),
                     (x + w - br + br * k, y + h), (x + w - br, y + h)),
                    (x + w - br, y + h - br), br))
    if bl > 0:
        out.append((((x + bl, y + h), (x + bl - bl * k, y + h),
                     (x, y + h - bl + bl * k), (x, y + h - bl)),
                    (x + bl, y + h - bl), bl))
    return out


def _clip_corner(segs, arc, centre, radius: float, tol: float):
    """Cut one closed contour against ONE rounded corner of the clip.

    Same shape as `_clip_halfplane`, with two differences: the crossings come
    from curve-against-curve instead of a cubic root solve, and the bridge is a
    SUB-SEGMENT of the clip's own arc, taken by De Casteljau, so it is exact
    rather than an arc approximation.

    Only the corner's own r-by-r square can violate this constraint, so a
    segment whose box misses that square is kept whole without any intersection
    work. That gate is what makes this affordable: the search costs 0.5 ms and
    the gate costs one microsecond."""
    cx, cy = centre
    # The r-by-r square this corner owns, read off the arc's own endpoints and
    # its centre so no sign juggling per corner is needed: the two endpoints sit
    # on the box's edges and the centre is the square's inner corner.
    xs = (arc[0][0], arc[3][0], cx)
    ys = (arc[0][1], arc[3][1], cy)
    qx0, qx1 = min(xs), max(xs)
    qy0, qy1 = min(ys), max(ys)

    def inside(p) -> bool:
        """Allowed by THIS corner: either out of its square, or within the
        circle. Everything else is the notch the straight edges can't remove."""
        if not (qx0 - tol <= p[0] <= qx1 + tol
                and qy0 - tol <= p[1] <= qy1 + tol):
            return True
        return math.hypot(p[0] - cx, p[1] - cy) <= radius + tol

    pieces = []
    for seg in segs:
        bx0, by0, bx1, by1 = _seg_bbox(seg)
        if bx1 < qx0 or qx1 < bx0 or by1 < qy0 or qy1 < by0:
            pieces.append((seg, True, None, None))
            continue
        found = _curve_crossings(seg, arc)
        if found is None:
            return None
        marks = [(0.0, None)]
        marks += [(ts, ta) for ts, ta in found if 1e-9 < ts < 1.0 - 1e-9]
        marks.append((1.0, None))
        for (t0, a0), (t1, a1) in zip(marks, marks[1:]):
            if t1 - t0 < 1e-12:
                continue
            piece = _seg_between(seg, t0, t1)
            pieces.append((piece, inside(_seg_point(piece, 0.5)), a0, a1))
    if not pieces:
        return []
    if all(ok for _p, ok, _a, _b in pieces):
        return [segs]
    if not any(ok for _p, ok, _a, _b in pieces):
        return []
    start = next(i for i in range(len(pieces))
                 if pieces[i][1] and not pieces[i - 1][1])
    pieces = pieces[start:] + pieces[:start]
    runs, run = [], []
    for piece in pieces:
        if piece[1]:
            run.append(piece)
        elif run:
            runs.append(run)
            run = []
    if run:
        runs.append(run)
    out = []
    for run in runs:
        leave, enter = run[-1][3], run[0][2]
        if leave is None or enter is None:
            return None      # no arc parameter to bridge with: don't guess
        body = [p[0] for p in run]
        if abs(leave - enter) > 1e-12:
            piece = _seg_between(arc, min(leave, enter), max(leave, enter))
            body.append(piece if leave < enter else _seg_reverse(piece))
        if not _flat_hull(body):
            out.append(body)
    return out


def _flat_hull(segs, tol: float = 1e-9) -> bool:
    """A control hull flat in one axis can't enclose area, so this contour
    paints nothing. Same provable test as `paints_nothing`, and it's what
    discards the sliver a run that travels ALONG the clip edge leaves behind."""
    xs = [p[0] for seg in segs for p in seg]
    ys = [p[1] for seg in segs for p in seg]
    if not xs:
        return True
    return (max(xs) - min(xs) <= tol) or (max(ys) - min(ys) <= tol)


def _clip_halfplane(segs, f, bridge):
    """Cut one closed contour down to the half-plane f >= 0.

    Returns a list of closed contours, because the intersection of a shape with
    a half-plane can come out in separate pieces (a U straddling the edge), and
    each piece is a contour of its own. A piece keeps the ORIGINAL direction of
    travel, which is what makes a concave bite come out wound against its
    parent and cancel under non-zero fill."""
    pieces = []
    for seg in segs:
        bounds = [0.0] + _seg_crossings(seg, f) + [1.0]
        for t0, t1 in zip(bounds, bounds[1:]):
            if t1 - t0 < 1e-12:
                continue
            piece = _seg_between(seg, t0, t1)
            pieces.append((piece, f(_seg_point(piece, 0.5)) >= 0.0))
    if not pieces:
        return []
    if all(inside for _p, inside in pieces):
        # Hand back the caller's own list, BY IDENTITY: that is how four passes
        # in a row can still report "nothing was cut" at the end.
        return [segs]
    if not any(inside for _p, inside in pieces):
        return []
    # Start where the outline comes IN, so one run never arrives split in two.
    start = next(i for i in range(len(pieces))
                 if pieces[i][1] and not pieces[i - 1][1])
    pieces = pieces[start:] + pieces[:start]
    runs, run = [], []
    for piece, inside in pieces:
        if inside:
            run.append(piece)
        elif run:
            runs.append(run)
            run = []
    if run:
        runs.append(run)
    out = []
    for run in runs:
        closing = bridge(run[-1][3], run[0][0])
        segs_out = run + ([closing] if closing is not None else [])
        if not _flat_hull(segs_out):
            out.append(segs_out)
    return out


def _straight_seg(p: Vec, q: Vec):
    """A straight run as a cubic, handles ON the anchors so `build/curves.py`
    recognises it as straight and marks it VECTOR (an unmarked straight run
    gets subdivided and its extra points wreck a sharp corner's bevel
    cap)."""
    if abs(p[0] - q[0]) < 1e-12 and abs(p[1] - q[1]) < 1e-12:
        return None
    return (p, p, q, q)


def _subpath_to_segs(sp: SubPath):
    n = len(sp.anchors)
    if n < 2:
        return []
    return [(sp.anchors[i].co, sp.anchors[i].handle_r,
             sp.anchors[(i + 1) % n].handle_l, sp.anchors[(i + 1) % n].co)
            for i in range(n if sp.closed else n - 1)]


def _segs_to_subpath(segs) -> SubPath:
    """Back to anchors: each anchor is where two segments meet, taking the
    incoming segment's second control point as handle_l and the outgoing one's
    first as handle_r."""
    anchors = []
    for i, seg in enumerate(segs):
        prev = segs[i - 1]
        anchors.append(Anchor(co=seg[0], handle_l=prev[2], handle_r=seg[1]))
    return SubPath(anchors=anchors, closed=True)


def clip_subpaths_exact(subpaths, clip_subpaths, tol: float = 0.05):
    """Cut ANY shape against a rounded-rect clip, exactly, keeping beziers.
    Returns the cut subpaths, [] if nothing survives, or None when the answer
    can't be exact — and then the caller keeps its 3D Boolean mask.

    The companion of `clip_rounded_rects`: that one is tried first because a
    rectangle against a rounded rect stays a rounded rect (radii and all), and
    this one picks up everything it declines.

    Only closed subpaths. An open one is a stroke's centre line, and cutting a
    centre line does not give the same shape as cutting the ribbon it sweeps
    (trazos-representacion.md), so those are declined whole."""
    if not subpaths or not clip_subpaths:
        return None
    closed = [c for c in clip_subpaths if c.closed]
    if len(closed) != 1:
        return None
    rect = as_rounded_rect(closed[0])
    if rect is None:
        return None
    x0, y0, w, h, _radii = rect
    x1, y1 = x0 + w, y0 + h
    planes = (
        (lambda p: p[0] - x0, lambda a, b: _straight_seg((x0, a[1]), (x0, b[1]))),
        (lambda p: x1 - p[0], lambda a, b: _straight_seg((x1, a[1]), (x1, b[1]))),
        (lambda p: p[1] - y0, lambda a, b: _straight_seg((a[0], y0), (b[0], y0))),
        (lambda p: y1 - p[1], lambda a, b: _straight_seg((a[0], y1), (b[0], y1))),
    )
    out, changed = [], False
    for sp in subpaths:
        if paints_nothing(sp):
            out.append(sp)          # no area to cut, wherever it sits
            continue
        if not sp.closed:
            return None
        segs = _subpath_to_segs(sp)
        if not segs:
            return None
        work = [segs]
        for f, bridge in planes:
            nxt = []
            for contour in work:
                nxt.extend(_clip_halfplane(contour, f, bridge))
            work = nxt
            if not work:
                break
        # The straight edges are done; now each rounded corner, whose notch the
        # box clip cannot remove. Runs after them on purpose: by here the
        # contour is inside the box, including the straight bridges the passes
        # above laid along its edges, and those are exactly what the arc has to
        # trim back (0.77.20).
        for arc, centre, radius in _corner_arcs(rect):
            nxt = []
            for contour in work:
                cut = _clip_corner(contour, arc, centre, radius, tol)
                if cut is None:
                    return None
                nxt.extend(cut)
            work = nxt
            if not work:
                break
        if len(work) != 1 or work[0] is not segs:
            changed = True
        for contour in work:
            if not _all_inside(contour, rect, tol):
                return None
            out.append(_segs_to_subpath(contour))
    return out if changed else subpaths


# How many points per segment the final check reads off the CURVE.
_VERIFY_SAMPLES = 16


def _all_inside(contour, rect, tol: float) -> bool:
    """The safety net: does everything emitted actually land inside the clip?

    Read off the CURVE and not off the control points, which was the first
    version and was wrong in kind: a bezier arc's control hull bulges OUTSIDE
    the circle it draws while the curve stays in (measured: a bridge arc on a
    radius of 60 had handles 7.2 units past it). A hull test rejects a correct
    cut.

    This is a net and not the guarantee — the guarantee is that every crossing
    is solved and every bridge rides the clip's own edge. What it catches is a
    bug or a degeneracy, and it is why the whole answer is withdrawn instead of
    patched when it fires."""
    # The allowance is the tolerance plus the kappa arc's own deviation from the
    # true circle: a bridge rides the clip's BEZIER corner, so it sits that far
    # from the circle this test measures against, and without the allowance a
    # big radius would make the cut reject its own bridge.
    slack = tol + _ARC_CIRCLE_SLACK * max(rect[4])
    for seg in contour:
        for i in range(_VERIFY_SAMPLES + 1):
            if not _in_rounded_rect(_seg_point(seg, i / _VERIFY_SAMPLES),
                                    rect, slack):
                return False
    return True


def subpaths_signature(subpaths, places: int = 4):
    """A hashable identity for a set of subpaths, for spotting the SAME shape
    twice. Two clips that are geometrically identical want one mask, not two:
    Figma emits a clipPath for the exported frame's own rounding at the same
    time the sender sends that frame's shape, so every object under it was
    getting the same Boolean applied twice (measured on event details)."""
    return tuple(
        (sp.closed,) + tuple(
            (round(a.co[0], places), round(a.co[1], places),
             round(a.handle_l[0], places), round(a.handle_l[1], places),
             round(a.handle_r[0], places), round(a.handle_r[1], places))
            for a in sp.anchors
        )
        for sp in subpaths or []
    )


def _polygon_bbox(poly: List[Vec]):
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    return (min(xs), min(ys), max(xs), max(ys))


def _segments_cross(a: Vec, b: Vec, c: Vec, d: Vec) -> bool:
    """Proper intersection of segments a-b and c-d (touching counts)."""
    def side(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    d1, d2 = side(a, b, c), side(a, b, d)
    d3, d4 = side(c, d, a), side(c, d, b)
    if ((d1 > 0) != (d2 > 0)) and ((d3 > 0) != (d4 > 0)):
        return True
    # collinear/touching cases: treat any zero as a hit, which errs towards
    # "they meet" — and this feeds a DROP decision, so erring towards keeping
    # the geometry is the safe direction.
    return d1 == 0.0 or d2 == 0.0 or d3 == 0.0 or d4 == 0.0


def subpath_outside_clip(sp: SubPath, clip_subpaths,
                         samples: int = _INSIDE_SAMPLES) -> bool:
    """True when this subpath lies ENTIRELY outside the region a clip encloses,
    so nothing of it would survive and it doesn't need to be built at all.

    This is what "Keep overflow" off does: never cut a glyph in half, just
    don't create the ones that are wholly hidden. Measured on an
    alert-details screen, 157 of a paragraph's 315 glyph outlines are
    wholly outside and NOT ONE straddles the border — a clip edge falls in the
    leading between two lines, not through a line of type.

    Conservative in one direction on purpose: it answers False whenever it
    isn't certain (a clip with holes, a subpath that merely touches the
    boundary, anything degenerate), because a wrong True deletes artwork while
    a wrong False only leaves a Boolean in place."""
    if not clip_subpaths:
        return False
    shape = _subpath_polygon(sp, samples)
    if len(shape) < 2:
        return False
    sb = _polygon_bbox(shape)
    clips = [_subpath_polygon(c, samples) for c in clip_subpaths if c.closed]
    clips = [c for c in clips if len(c) >= 3]
    if not clips:
        return False
    # Outside the clip's own bounding box is the cheap, certain answer, and the
    # one that carries the paragraph case.
    cb = [_polygon_bbox(c) for c in clips]
    ub = (min(b[0] for b in cb), min(b[1] for b in cb),
          max(b[2] for b in cb), max(b[3] for b in cb))
    if sb[2] < ub[0] or sb[0] > ub[2] or sb[3] < ub[1] or sb[1] > ub[3]:
        return True
    if len(clips) != 1:
        return False  # holes: the bbox answer above is all we trust
    clip = clips[0]
    if any(_point_in_polygon(p, clip) for p in shape):
        return False
    if any(_point_in_polygon(p, shape) for p in clip):
        return False  # the subpath swallows the clip whole
    n, m = len(shape), len(clip)
    for i in range(n):
        a, b = shape[i], shape[(i + 1) % n]
        for j in range(m):
            if _segments_cross(a, b, clip[j], clip[(j + 1) % m]):
                return False
    return True


def _subpaths_box(subpaths):
    xs = [a.co[0] for sp in subpaths for a in sp.anchors]
    ys = [a.co[1] for sp in subpaths for a in sp.anchors]
    if not xs:
        return None
    return (min(xs), min(ys), max(xs), max(ys))


def glyph_groups(subpaths, reading_order: bool = True):
    """Split a block of outlined text into one group of subpaths per GLYPH.

    A letter is not a subpath: an 'o' is two (the outline and its counter) and
    an '8' is three. Splitting per subpath would leave the letter solid and its
    hole beside it as a separate object, so the counters have to travel with
    the letter that owns them. Containment by bounding box is what decides
    that, which is the same rule a renderer uses to know it's a hole.

    Returned in reading order when asked: lines top to bottom, glyphs left to
    right within a line. The SVG has no idea WHICH character each one is — the
    outlines carry no character code — so reading order is the closest thing to
    a meaningful name the caller can build ("Title 001, 002...")."""
    boxes = [(_subpaths_box([sp]), sp) for sp in subpaths or []]
    boxes = [(b, sp) for b, sp in boxes if b is not None]
    if not boxes:
        return []

    def inside(a, b):  # a strictly within b
        return (a[0] >= b[0] and a[1] >= b[1] and a[2] <= b[2] and a[3] <= b[3]
                and (a[2] - a[0]) * (a[3] - a[1]) < (b[2] - b[0]) * (b[3] - b[1]))

    parent = [None] * len(boxes)
    for i, (bi, _) in enumerate(boxes):
        best = None
        for j, (bj, _) in enumerate(boxes):
            if i == j or not inside(bi, bj):
                continue
            # the SMALLEST container wins, so a counter inside a letter inside
            # a frame belongs to the letter
            if best is None or ((bj[2] - bj[0]) * (bj[3] - bj[1])
                                < (boxes[best][0][2] - boxes[best][0][0])
                                * (boxes[best][0][3] - boxes[best][0][1])):
                best = j
        parent[i] = best

    def root(i):
        seen = set()
        while parent[i] is not None and i not in seen:
            seen.add(i)
            i = parent[i]
        return i

    buckets = {}
    for i, (_, sp) in enumerate(boxes):
        buckets.setdefault(root(i), []).append(sp)
    groups = [buckets[k] for k in sorted(buckets)]
    if not reading_order:
        return groups

    boxed = [(_subpaths_box(g), g) for g in groups]
    heights = sorted((b[3] - b[1]) for b, _ in boxed)
    line_h = heights[len(heights) // 2] or 1.0
    boxed.sort(key=lambda t: (t[0][1] + t[0][3]) / 2.0)
    ordered, line, last = [], 0, None
    for box, g in boxed:
        cy = (box[1] + box[3]) / 2.0
        if last is not None and cy - last > line_h * 0.5:
            line += 1
        last = cy
        ordered.append((line, (box[0] + box[2]) / 2.0, g))
    ordered.sort(key=lambda t: (t[0], t[1]))
    return [g for _, _, g in ordered]


def _tangent_out(tip: Vec, handle: Vec, neighbor: Vec) -> Vec:
    """Unit direction pointing OUT of the curve at an open end: from the
    handle towards the tip if the segment there is curved, else from the
    neighbouring anchor towards the tip (a straight corner has its handle
    collapsed onto the anchor, so the handle alone can't give a direction)."""
    dx, dy = tip[0] - handle[0], tip[1] - handle[1]
    length = math.hypot(dx, dy)
    if length < 1e-9:
        dx, dy = tip[0] - neighbor[0], tip[1] - neighbor[1]
        length = math.hypot(dx, dy)
        if length < 1e-9:
            return (0.0, 0.0)
    return (dx / length, dy / length)


def extend_stroke_caps(subpaths: List[SubPath], amount: float) -> List[SubPath]:
    """SVG's round/square stroke-linecap both extend the visible line past
    its nominal endpoint by half the stroke width (round rounds that
    extension off, square keeps it flat) — see trazos-representacion.md.
    Native curve+bevel_object sweeps only know how to close an end flat
    (use_fill_caps), so butt is already right but round/square came up
    short of the design. This adds a straight extension
    tail at each open end, along the curve's own local tangent there —
    same LENGTH as the design for both round and square; the flat native
    profile can't tell the two tip SHAPES apart, so both render as square
    in native mode (GN mode gets the real tip shape).

    Closed subpaths (rings) have no ends and are returned untouched.
    `amount` is already in the same units/scale as the subpath coordinates
    (the caller multiplies stroke_width by the scene scale first)."""
    if amount <= 0:
        return subpaths
    out: List[SubPath] = []
    for sp in subpaths:
        if sp.closed or len(sp.anchors) < 2:
            out.append(sp)
            continue
        anchors = list(sp.anchors)
        start, nxt = anchors[0], anchors[1]
        end, prev = anchors[-1], anchors[-2]

        start_dir = _tangent_out(start.co, start.handle_r, nxt.co)
        end_dir = _tangent_out(end.co, end.handle_l, prev.co)
        start_ext = (start.co[0] + start_dir[0] * amount,
                     start.co[1] + start_dir[1] * amount)
        end_ext = (end.co[0] + end_dir[0] * amount,
                   end.co[1] + end_dir[1] * amount)

        # The new tail segment is straight: linear handles at both its ends.
        # start.handle_r / end.handle_l (into the curve body) are untouched,
        # so the existing curve shape doesn't move at all.
        anchors[0] = Anchor(co=start.co, handle_l=start.co, handle_r=start.handle_r)
        anchors[-1] = Anchor(co=end.co, handle_l=end.handle_l, handle_r=end.co)
        anchors = (
            [Anchor(co=start_ext, handle_l=start_ext, handle_r=start_ext)]
            + anchors
            + [Anchor(co=end_ext, handle_l=end_ext, handle_r=end_ext)]
        )
        out.append(SubPath(anchors=anchors, closed=False))
    return out
