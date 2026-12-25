# Push payload parsing: the JSON that the Figma and Penpot senders
# POST to the Blender listener -> a single svg_parser.Document.
#
# ARCHITECTURE RULE: no bpy here (same as svg_parser.py) — testable anywhere.
#
# Payload shape:
# {
#   "source": "figma",
#   "name": "File — Page",            -> Document.name (collection name, replace key)
#   "layers": [
#     {"name": "Hero", "x": -120.0, "y": 40.0, "width": 800, "height": 600,
#      "svg": "<svg ...>...</svg>",
#      "text_tokens": {"ai2b-text-0": "Grow your savings"},
#      "stroke_tokens": {"ai2b-stroke-0": {"name": "Card", "weight": 2,
#                                          "align": "INSIDE"}}},
#     ...
#   ]
# }
# Each layer is exported at its own origin; x/y are absolute page coords.
# We normalize so the top-left of the combined bounding box is (0, 0) and
# wrap each layer in a GroupNode, which build.py turns into a collection.

from __future__ import annotations

import json
import math
from typing import List, Optional, Tuple

from . import svg_parser
from .names import is_generic_name, name_key, same_layer_name
from .svg_parser import Document, GroupNode, ImageNode, PathNode, TextNode


def _finite(value) -> float:
    """float() that refuses what float() accepts and geometry cannot take:
    "nan", "inf" and anything past the float range. Everything numeric that
    arrives on the port goes through here, because the port is open to
    whatever speaks HTTP on this machine, not only to our two senders, and a
    NaN extrude would travel into the curves without a single check."""
    f = float(value)
    if not math.isfinite(f):
        raise ValueError(f"non-finite number: {value!r}")
    return f


class SettingsOverlay:
    """Scene settings with per-call overrides on top. What the caller doesn't
    specify falls through to the Blender panel. Used by the listener (sender
    settings) and the manual import operator (Import vs Update button)."""

    def __init__(self, base, overrides: dict):
        object.__setattr__(self, "_base", base)
        object.__setattr__(self, "_overrides", overrides)

    def __getattr__(self, name):
        overrides = object.__getattribute__(self, "_overrides")
        if name in overrides:
            return overrides[name]
        return getattr(object.__getattribute__(self, "_base"), name)


def _translate_subpaths(subpaths, dx: float, dy: float):
    for sp in subpaths or []:
        for a in sp.anchors:
            a.co = (a.co[0] + dx, a.co[1] + dy)
            a.handle_l = (a.handle_l[0] + dx, a.handle_l[1] + dy)
            a.handle_r = (a.handle_r[0] + dx, a.handle_r[1] + dy)


def _mark_all_paths(nodes: list):
    """Every PathNode under here used to be text."""
    for n in nodes:
        if isinstance(n, GroupNode):
            _mark_all_paths(n.children)
        elif isinstance(n, PathNode):
            n.is_text = True


def _clear_frame_clips(nodes, fbox, tol: float = 1.5) -> None:
    """Drop the SVG's own <g clip-path> for the exported frame, wherever it
    sits, so there is ONE clip per wrapper (the sender's) instead of two
    fighting. A group whose clip covers the same frame box is that redundant
    clip; an inner frame's clip (a different shape) is left alone. Recursive:
    Figma nests the frame clip a couple of groups deep."""
    fx0, fy0, fx1, fy1 = fbox
    for n in nodes:
        if not isinstance(n, GroupNode):
            continue
        subs = n.clip_subpaths
        if subs:
            xs = [a.co[0] for sp in subs for a in sp.anchors]
            ys = [a.co[1] for sp in subs for a in sp.anchors]
            if xs and (abs(min(xs) - fx0) <= tol and abs(max(xs) - fx1) <= tol
                       and abs(min(ys) - fy0) <= tol and abs(max(ys) - fy1) <= tol):
                n.clip_subpaths = None
                n.clip_id = None
        _clear_frame_clips(n.children, fbox, tol)


def _apply_container_clip(sub, clip: dict, warnings: List[str]) -> None:
    """Clip a layer's contents to the exported frame's own rounded shape.

    Figma writes a <clipPath> for the frames INSIDE an export, but not for
    the frame being exported: that one is only cropped to the canvas, so its
    corner rounding is nowhere in the SVG. A progress bar can come in with
    the track rounded and the fill square, because the fill is a plain
    rectangle that Figma clips on canvas and not on export.

    The sender knows the shape (it has the node), so it sends it: size,
    offset inside the SVG canvas and the four corner radii. From there this
    is the same bake the parser already does for inner frames."""
    try:
        w = _finite(clip.get("width") or 0.0)
        h = _finite(clip.get("height") or 0.0)
        x = _finite(clip.get("x") or 0.0)
        y = _finite(clip.get("y") or 0.0)
        radii = [_finite(r or 0.0) for r in (clip.get("radii") or [])]
    except (TypeError, ValueError):
        return
    # A square-cornered frame gets clipped too (0.77.17). It used to be skipped
    # here and in the sender, both on the assumption that a frame export already
    # arrives cropped. It does NOT: Figma writes the overflowing geometry into
    # the SVG and leaves a <clipPath> to hide it. Measured on a test fixture, a
    # circle at cy=398 r=176 inside a 308-tall frame reached y=574 and came into
    # Blender hanging 266 mm past the frame, uncut and unmasked.
    #
    # The rounded case never showed it: Figma writes that frame's clipPath with
    # an `rx`, so the parser's plain-full-document noise filter lets it through
    # and the clip arrives anyway. Square corners have no `rx`, so it was
    # dropped there AND not sent from here, and nothing clipped at all.
    if w <= 0 or h <= 0 or len(radii) != 4:
        return

    try:
        weight = max(0.0, _finite(clip.get("stroke_weight") or 0.0))
    except (TypeError, ValueError):
        weight = 0.0
    align = str(clip.get("stroke_align") or "CENTER").upper()
    if not sub.children:
        return

    # The clip boundary is the INNER edge of the container's stroke, not the
    # fill's outline: the stroke renders on top of the content, so an inside
    # stroke covers the outer pen of what's inside, a centred one covers half,
    # an outside one covers nothing. So inset the clip by the stroke's inner
    # portion. A 10 px box with a 1 px inside stroke clips its
    # children to 8.
    inset = weight if align == "INSIDE" else (weight / 2.0 if align == "CENTER" else 0.0)
    cx, cy = x + inset, y + inset
    cw, ch = w - 2.0 * inset, h - 2.0 * inset
    cradii = [max(r - inset, 0.0) for r in radii]
    if cw <= 0 or ch <= 0:
        return

    # ONE clip per wrapper: wrap ALL of the layer's children in a single group
    # named after the wrapper (so the clip solid is "Clip <wrapper>"). Nothing
    # is cut — the build turns this into a Boolean mask. The frame's OWN paint
    # is NOT separated here: the build exempts it by geometry (frame_box), so a
    # border nested anywhere under the frame — even inside the SVG's own <g> —
    # is left alone (R4). We DO drop the SVG's redundant <g> clip for this same
    # frame, so there is a single clip and not two.
    clip_group = GroupNode(name=sub.name, children=list(sub.children))
    clip_group.clip_subpaths = svg_parser.rounded_rect_subpaths(cx, cy, cw, ch, cradii)
    clip_group.clip_id = None
    clip_group.frame_box = (x, y, w, h)
    _clear_frame_clips(clip_group.children, (x, y, x + w, y + h))
    sub.children = [clip_group]


def _mark_tokenised_text(nodes: list, tokens: dict) -> int:
    """Flag the paths the sender tokenised and give them their real name back.

    The sender renames every TEXT layer in its throwaway export clone to
    "ai2b-text-<n>" and sends the token -> real name map in the payload (see
    tagTextLayers in figma-plugin/code.js). The token comes back to us in the
    SVG id, which is where the layer name lands, so the match is exact,
    ASCII-only and immune to two layers sharing a name.

    Returns how many nodes were marked, so the caller knows whether the
    name-matching fallback is needed at all."""
    if not tokens:
        return 0
    marked = 0
    for n in nodes:
        real = tokens.get(n.name)
        if real is None and isinstance(n, GroupNode):
            marked += _mark_tokenised_text(n.children, tokens)
            continue
        if real is None:
            continue
        n.name = real
        if isinstance(n, GroupNode):
            _mark_all_paths(n.children)
            marked += 1
        elif isinstance(n, PathNode):
            n.is_text = True
            marked += 1
    return marked


# How far the fill body has to shrink, as a multiple of the pen, for each
# Figma stroke alignment. The band the sender outlined sits where the stroke
# was painted, so the body has to end at that band's INNER face: a whole pen
# in for an inside border, half for a centred one, nothing for an outside
# one, which grows away from the shape.
_STROKE_ALIGN_INSET = {"INSIDE": 1.0, "CENTER": 0.5, "OUTSIDE": 0.0}


def _inset_paths(nodes: list, amount: float) -> None:
    """Shrink every path below this node. Usually one path, but Figma wraps
    a shape in a <g> when it carries more than one fill or an effect."""
    for n in nodes:
        if isinstance(n, GroupNode):
            _inset_paths(n.children, amount)
        elif isinstance(n, PathNode):
            n.subpaths = svg_parser.offset_subpaths(n.subpaths, -amount)


def _apply_stroke_tokens(nodes: list, tokens: dict) -> int:
    """Fit the fill bodies whose border the sender outlined, and give them
    their real name back.

    With "Outline strokes" on, the sender turns a shape's border into a
    filled band of its own and leaves the body behind at its nominal size,
    so the two overlap on the outer ring. Live, the shape said `stroke` and
    build/curves.py shrank the body half a pen; outlined, that attribute is
    gone and nothing in the SVG says this ever was a border (Familia B, see
    trazos-representacion.md). So the sender tokenises the body and sends
    the pen and the alignment it had, and we do the same shrink here — in
    document units, before anything is scaled or clipped.

    Same token mechanism as the text layers (0.34.0), and for the same
    reason: a layer NAME is a human label that Figma will happily duplicate
    or double-encode, while a token we wrote ourselves comes back intact."""
    if not tokens:
        return 0
    applied = 0
    for n in nodes:
        info = tokens.get(n.name)
        if info is None:
            if isinstance(n, GroupNode):
                applied += _apply_stroke_tokens(n.children, tokens)
            continue
        real = info.get("name")
        if real:
            n.name = str(real)
        align = str(info.get("align") or "CENTER").upper()
        try:
            weight = float(info.get("weight") or 0.0)
        except (TypeError, ValueError):
            weight = 0.0
        inset = weight * _STROKE_ALIGN_INSET.get(align, 0.5)
        if inset > 0.0:
            if isinstance(n, GroupNode):
                _inset_paths(n.children, inset)
            elif isinstance(n, PathNode):
                n.subpaths = svg_parser.offset_subpaths(n.subpaths, -inset)
        applied += 1
    return applied


def _mark_stroke_band(node) -> int:
    """Flag a node (and everything under it, if the SVG wrapped the band in
    a group) as a border band."""
    if isinstance(node, PathNode):
        node.is_border_band = True
        return 1
    if isinstance(node, GroupNode):
        return sum(_mark_stroke_band(c) for c in node.children)
    return 0


def _apply_stroke_band_tokens(nodes: list, tokens: dict) -> int:
    """Mark the bands the sender outlined, and give them their real name.

    The body of an outlined shape is handled by _apply_stroke_tokens above;
    this is the other half, the band itself. Outlined, it is an ordinary
    filled path: no stroke attribute, and Figma only emits its inside /
    outside mask for some alignments, so a centred border on a plain shape
    arrives with nothing at all saying it was ever a stroke. Blender then
    stacks it over the body like one more shape instead of giving it the
    border's height (seen with a layer named "Rectangulo - bordex1", where
    the band sat a whole step above and its back face didn't line up).

    The sender knows which node it is, because it just made it, so it
    tokenises it exactly like the text layers. is_border_band is the same
    flag the parser sets when it does recognise a band by its mask or its
    seam, so from here on both routes are the same shape."""
    if not tokens:
        return 0
    marked = 0
    for n in nodes:
        real = tokens.get(n.name)
        if real is None:
            if isinstance(n, GroupNode):
                marked += _apply_stroke_band_tokens(n.children, tokens)
            continue
        n.name = real
        marked += _mark_stroke_band(n)
    return marked


# How much a shape whose name ALREADY says it is text is forgiven before it
# stops counting as that layer's. Half the box's own height, because the thing
# being forgiven scales with the type: what pokes out of a text layer's box is
# glyph ink against a LAYOUT box, so a descender on a 105pt headline hangs 1.4
# units below it while the same descender at 14pt hangs 0.06 (both measured, the
# second one measured live). The name has already identified the layer
# here; this only has to keep a shape called the same from somewhere else out.
_TEXT_NAME_PAD = 0.5

# And how much a NAMELESS shape is forgiven, which is the other way round: here
# the box is what identifies it, so the slack has to stay small. A quarter of
# the box height, with a floor for coordinate noise on tiny type.
_TEXT_BOX_TOL_FRACTION = 0.25
_TEXT_BOX_TOL_MIN = 1.0


def _same_layer_name(svg_name, layer_name) -> bool:
    """The SVG id against the layer name in Figma."""
    return same_layer_name(svg_name, layer_name)


def _paths_bbox(node) -> Optional[Tuple[float, float, float, float]]:
    """The box of a PathNode in the coordinates of its layer's SVG."""
    xs = [a.co[0] for sp in (node.subpaths or []) for a in sp.anchors]
    ys = [a.co[1] for sp in (node.subpaths or []) for a in sp.anchors]
    if not xs:
        return None
    return (min(xs), min(ys), max(xs), max(ys))


def _inside(bb, rect, pad: float) -> bool:
    x0, y0, x1, y1 = rect
    return (bb[0] >= x0 - pad and bb[1] >= y0 - pad
            and bb[2] <= x1 + pad and bb[3] <= y1 + pad)


def _mark_text_by_boxes(nodes: list, boxes: list) -> int:
    """Which paths of the SVG used to be a text layer.

    What is CERTAIN and what is a join, because the difference decides the whole
    design. Certain: the sender walks the live tree and asks Figma for the nodes
    of type TEXT, so the list of what is text, what it is called and where it
    sits is Figma's own answer, not a guess. What we do not have is which path of
    the exported SVG is which of those nodes: the SVG carries `id`, `d` and
    `fill` and nothing else (checked over a real port), so there is no mark
    saying "this was text". Only three things cross from the live tree to the
    SVG: the name (which is what Figma writes into `id`), the position, and the
    drawing order. None of them is an identifier.

    So the join is made twice, and the two cover each other:

    1. BY NAME. Not by reading the name — nothing here decides that a name
       "looks like a sentence". The SVG id is compared against the list of names
       of the real TEXT nodes, so a text layer called "Rectangle" matches
       perfectly well. The name is looked for on the shape and on its ancestors,
       because Figma puts the id on the `<g>` when the shape itself is anonymous.
       The box is then only asked whether the shape is anywhere near that layer,
       which is what keeps a shape called the same somewhere else out.
       The one case this cannot resolve is a name shared with a layer that is NOT
       text; the sender detects that in the live tree and tokenises those layers
       (see `_mark_tokenised_text`), which is exact and only paid where there is
       real doubt.

    2. BY BOX, for shapes nobody named, where the name has nothing to say. This
       is the 0.77.0 route and it is now the fallback rather than the gate: it
       asked for the glyph ink to fall inside the LAYOUT box, and those are two
       different boxes. Measured across four real screens, texts pass that test
       by 0.06 and 0.14 units at interface sizes; on a 105pt headline the same
       descender hangs 1.4 units out and the layer came in as a shape, with the
       Text Bevel lost and the wrong z. Hence the tolerance being a fraction of
       the box instead of a fixed number.

    Measured against the previous method over the 900 shapes of a real four
    screen port: same answer on 899, and the one that changes is an eye icon of
    14x10 sitting inside the box of a text called "Optional helper text", which
    used to come in as text.

    Returns how many nodes were marked, so the caller knows whether the
    name-only fallback (Penpot, senders older than the boxes) is needed."""
    if not boxes:
        return 0
    by_name = {}
    for box in boxes:
        if box.get("name"):
            by_name.setdefault(name_key(box["name"]), []).append(box)

    def mark(nodes, chain):
        marked = 0
        for n in nodes:
            if isinstance(n, GroupNode):
                marked += mark(n.children, chain + [n.name])
                continue
            if not isinstance(n, PathNode):
                continue
            bb = _paths_bbox(n)
            if bb is None:
                continue
            # Nearest name first: an icon inside a text-named group would
            # otherwise inherit a name that is not its own.
            found = None
            for candidate in [n.name] + chain[::-1]:
                for box in by_name.get(name_key(candidate), ()):
                    rect = box["rect"]
                    if _inside(bb, rect, _TEXT_NAME_PAD * (rect[3] - rect[1])):
                        found = box
                        break
                if found:
                    break
            if found is None:
                found = _text_box_around(n, bb, chain, boxes)
            if found is None:
                continue
            n.is_text = True
            # The real name, without the suffix Figma uses to disambiguate two
            # layers called the same ("Label" and "Label_2"): from there Blender
            # gets "Label" and "Label.001".
            if found.get("name"):
                n.name = found["name"]
            marked += 1
        return marked

    return mark(nodes, [])


def _text_box_around(n, bb, chain, boxes):
    """The box route, for a shape nobody named. If the design gave this shape
    or the thing it lives in a name of its own and that name is not a text
    layer's, then it is that thing and not text: that is the eye icon above."""
    if any(not is_generic_name(nm) for nm in [n.name] + chain):
        return None
    best = None
    for box in boxes:
        x0, y0, x1, y1 = box["rect"]
        tol = max(_TEXT_BOX_TOL_MIN, _TEXT_BOX_TOL_FRACTION * (y1 - y0))
        if not _inside(bb, box["rect"], tol):
            continue
        # The SMALLEST box containing the shape wins, for the same reason as in
        # glyph_groups: if one text layer fell inside another's box, the counter
        # would travel with its letter.
        area = (x1 - x0) * (y1 - y0)
        if best is None or area < best[0]:
            best = (area, box)
    if best is None:
        return None
    # A second signal, because the box alone lets through the odd small shape
    # drawn ON TOP of the text, like a hand-made strikethrough: three subpaths
    # or more is text of at least three glyphs and not an icon.
    if len(n.subpaths or []) < 3:
        return None
    return best[1]


def _parse_text_boxes(raw) -> list:
    """The boxes as the sender sends them, already in the coordinates of the
    layer's SVG (the sender subtracts the export origin, which is where Figma
    puts the 0,0 of the file it emits)."""
    out = []
    for item in raw or []:
        if not isinstance(item, dict):
            continue
        try:
            x = _finite(item.get("x"))
            y = _finite(item.get("y"))
            w = _finite(item.get("width"))
            h = _finite(item.get("height"))
        except (TypeError, ValueError):
            continue
        if w <= 0 or h <= 0:
            continue
        out.append({"rect": (x, y, x + w, y + h),
                    "name": str(item.get("name") or "") or None,
                    "align": _ALIGN.get(str(item.get("align") or "").upper())})
    return out


# Figma's textAlignHorizontal -> what the addon does with it. JUSTIFIED lands
# on "left" on purpose: Blender's JUSTIFY needs a text box width to stretch
# to, and the design's box is not the object's box. A sender older than
# 0.79.14 sends no align at all and every text stays "left", which is exactly
# what the addon did before this existed.
_ALIGN = {"LEFT": "left", "CENTER": "center", "RIGHT": "right",
          "JUSTIFIED": "left"}


def _apply_text_alignment(nodes: list, boxes: list) -> int:
    """Give each LIVE text its alignment and its layer box, from the sender.

    Only the sender knows: Figma writes no text-anchor, and the x of each
    tspan cannot tell centred from right-aligned (both fit the same
    geometry — it takes the rendered width of a line to break the tie, and
    the parser has no font). Outlined text does not come through here: its
    glyphs are already placed.

    Matching is by layer name first, and by the smallest box containing the
    first baseline when the name says nothing — the same two signals
    _mark_text_by_boxes uses for outlined text."""
    if not boxes:
        return 0
    by_name = {}
    for b in boxes:
        if b.get("name"):
            by_name.setdefault(name_key(b["name"]), []).append(b)
    applied = 0

    def contains(box, pt):
        x0, y0, x1, y1 = box["rect"]
        return x0 - 0.5 <= pt[0] <= x1 + 0.5 and y0 - 0.5 <= pt[1] <= y1 + 0.5

    def pick(n):
        named = [b for b in by_name.get(name_key(n.name), ()) if contains(b, n.pos)]
        if len(named) == 1:
            return named[0]
        pool = named or [b for b in boxes if contains(b, n.pos)]
        if not pool:
            return None
        return min(pool, key=lambda b: ((b["rect"][2] - b["rect"][0])
                                        * (b["rect"][3] - b["rect"][1])))

    def walk(ns):
        nonlocal applied
        for n in ns:
            if isinstance(n, GroupNode):
                walk(n.children)
                continue
            if not isinstance(n, TextNode):
                continue
            box = pick(n)
            if box is None or box.get("align") is None:
                continue
            n.align = box["align"]
            # La caja se guarda solo cuando ANCLA algo. Un texto a la
            # izquierda —y un JUSTIFIED, que cae en izquierda— se queda
            # anclado en la pluma de su primera linea, exactamente como
            # antes de que esto existiera, asi que "box is not None"
            # significa "este texto lo coloca su caja" y nada mas.
            if n.align in ("center", "right"):
                n.box = box["rect"]
            applied += 1

    walk(nodes)
    return applied


def _mark_outlined_text(nodes: list, names: set):
    """Recurse into groups and flag any PathNode that used to be text (see the
    call site in parse_payload for why). No-op when the sender didn't send
    names — plain SVG imports and pushes with 'Outline text' off never touch
    PathNode.is_text at all.

    The name can land on the path itself OR on the group wrapping it: when
    Figma outlines a text layer it emits the glyphs as a single unnamed
    <path> inside a <g> carrying the layer name, so matching only paths
    missed every outlined text — glyphs came in with the SHAPE bevel instead
    of Text Bevel, capped by pen width to 0.32mm.
    A group match marks everything below it, which is what the group means."""
    if not names:
        return
    for n in nodes:
        if isinstance(n, GroupNode):
            if n.name in names:
                _mark_all_paths(n.children)
            else:
                _mark_outlined_text(n.children, names)
        elif isinstance(n, PathNode) and n.name in names:
            n.is_text = True


def _geometry_bbox(nodes: list, box=None):
    """Bbox of a layer's artwork in its own SVG coords, INK EXCLUDED (no
    stroke pad). This is the box Figma reports as the node's width/height,
    while the SVG itself is exported at the render bounds — stroke included."""
    xs: List[float] = []
    ys: List[float] = []

    def walk(ns):
        for n in ns:
            if isinstance(n, GroupNode):
                walk(n.children)
                continue
            if isinstance(n, PathNode):
                subs = n.subpaths
            elif isinstance(n, ImageNode):
                for x, y in n.corners:
                    xs.append(x)
                    ys.append(y)
                continue
            elif isinstance(n, TextNode):
                xs.append(n.pos[0])
                ys.append(n.pos[1])
                continue
            else:
                continue
            for sp in subs or []:
                for a in sp.anchors:
                    for p in (a.co, a.handle_l, a.handle_r):
                        xs.append(p[0])
                        ys.append(p[1])

    walk(nodes)
    if not xs:
        return None
    return (min(xs), min(ys), max(xs), max(ys))


def _max_half_pen(nodes: list) -> float:
    """Widest half stroke in the layer — the most its ink can hang outside
    the node's own box, and therefore the cap for the anchor correction."""
    worst = 0.0

    def walk(ns):
        nonlocal worst
        for n in ns:
            if isinstance(n, GroupNode):
                walk(n.children)
            elif isinstance(n, PathNode):
                st = n.style
                if st.stroke is not None and st.stroke_width:
                    worst = max(worst, st.stroke_width / 2.0)

    walk(nodes)
    return worst


def _anchor_correction(layer: dict, sub) -> Tuple[float, float]:
    """The sender gives x/y of the NODE's box; Figma exports the SVG at the
    RENDER bounds, which are bigger when the ink hangs outside (a curve with
    caps, a centred border). Placing the SVG box at x then pushes the whole
    layer right and down by that overhang — the bug behind the staggered
    nulls (the offsets were exactly the path's first x).

    Figma is not consistent about it, so this decides per axis by asking
    which candidate matches the width the sender reports:

      - LINE nodes: the centre line is shortened so the render fits the node
        box, so box width == node width -> place the box, no correction.
      - vectors, rects, frames: the ink hangs out, so geometry width == node
        width -> place the GEOMETRY, correcting by its inset in the box.

    A correction is only trusted up to the layer's widest half pen: anything
    larger is not an overhang (unclipped content overflowing its frame, say),
    and falls back to no correction rather than guessing.

    When the sender knows the overhang exactly it says so (ink_dx/ink_dy =
    node box minus render box, which Figma gives us straight), and that wins
    over the deduction. Penpot and plain SVG files have no such field."""
    exact = []
    for k in ("ink_dx", "ink_dy"):
        v = layer.get(k)
        try:
            exact.append(-float(v))
        except (TypeError, ValueError):
            exact = None
            break
    if exact is not None:
        return (exact[0], exact[1])
    geo = _geometry_bbox(sub.children)
    if geo is None:
        return (0.0, 0.0)
    node_w = float(layer.get("width") or 0.0)
    node_h = float(layer.get("height") or 0.0)
    box_w, box_h = float(sub.width or 0.0), float(sub.height or 0.0)
    limit = _max_half_pen(sub.children) + 1e-6
    out = []
    for lo, hi, node, box in ((geo[0], geo[2], node_w, box_w),
                              (geo[1], geo[3], node_h, box_h)):
        if abs((hi - lo) - node) <= abs(box - node) and lo <= limit:
            out.append(-lo)
        else:
            out.append(0.0)
    return (out[0], out[1])


def _translate_nodes(nodes: list, dx: float, dy: float):
    for n in nodes:
        if isinstance(n, GroupNode):
            _translate_subpaths(n.clip_subpaths, dx, dy)
            # The frame box travels with everything else. It's what build.py
            # compares an object's bbox against to recognise the frame's own
            # paint and leave it out of the frame's clip, so a box left
            # behind means the border gets clipped away by its own container.
            fb = getattr(n, "frame_box", None)
            if fb:
                n.frame_box = (fb[0] + dx, fb[1] + dy, fb[2], fb[3])
            _translate_nodes(n.children, dx, dy)
        elif isinstance(n, PathNode):
            _translate_subpaths(n.subpaths, dx, dy)
        elif isinstance(n, TextNode):
            n.pos = (n.pos[0] + dx, n.pos[1] + dy)
            # La caja de la capa es el ANCLA de un texto alineado, asi que
            # viaja con el, igual que el frame_box de arriba. Dejarla atras
            # no rompe nada visible salvo los centrados y los alineados a la
            # derecha, corridos justo lo que se movio su capa.
            if n.box is not None:
                n.box = (n.box[0] + dx, n.box[1] + dy,
                         n.box[2] + dx, n.box[3] + dy)
        elif isinstance(n, ImageNode):
            n.corners = [(x + dx, y + dy) for x, y in n.corners]
            _translate_subpaths(n.subpaths, dx, dy)


# Settings the sender may include (all optional). Distances in mm, scale in
# mm per document unit — converted to Blender units (meters) here so the
# listener can overlay them 1:1 onto the scene settings.
_SETTING_CONVERSIONS = {
    "scale_mm_per_unit": ("scale", 0.001),
    "extrude_mm": ("extrude_depth", 0.001),  # half the thickness, both ends
    "bevel_mm": ("bevel_depth", 0.001),
    "text_bevel_mm": ("bevel_text", 0.001),
    "text_offset_mm": ("text_offset", 0.001),
    "shape_offset_mm": ("shape_offset", 0.001),
}
# (curve_resolution dropped in 0.60.0: an older sender may still send it and
# it is simply ignored, because the resolution is decided per spline now.)
_SETTING_INTS = {}
_SETTING_FLAGS = {
    "editable_text": "import_text",
    "create_materials": "create_materials",
    "groups_as_one": "groups_as_one",
    "replace_existing": "replace_existing",
    "center_artboard": "center_artboard",
    "create_parent": "parent_empty",
    "use_geometry_nodes": "use_geometry_nodes",
    "outline_strokes": "outline_strokes",
    "optimize_small_text": "optimize_small_text",
    "keep_overflow": "keep_overflow",
    "keep_text_block": "keep_text_block",
    "adaptive_resolution": "adaptive_resolution",
    "layer_collections": "layer_collections",
}


def parse_settings(data: dict) -> dict:
    """Sender settings dict -> {blender_setting_name: value} overrides."""
    raw = data.get("settings") or {}
    out = {}
    for key, (attr, factor) in _SETTING_CONVERSIONS.items():
        if key in raw:
            try:
                out[attr] = _finite(raw[key]) * factor
            except (TypeError, ValueError):
                pass  # not a number, or not a finite one: the panel's value stays
    for key, attr in _SETTING_INTS.items():
        if key in raw:
            try:
                out[attr] = max(1, int(raw[key]))
            except (TypeError, ValueError):
                pass
    for key, attr in _SETTING_FLAGS.items():
        if key in raw:
            out[attr] = bool(raw[key])
    return out


def parse_payload(text: str) -> Tuple[Document, dict]:
    """Push body -> (Document, settings overrides)."""
    data = json.loads(text)
    name = str(data.get("name") or data.get("source") or "Push")
    key = str(data.get("key") or "") or None
    overrides = parse_settings(data)
    styles = {
        str(k).upper(): str(v)
        for k, v in (data.get("styles") or {}).items() if v
    }
    raw_layers = data.get("layers") or []

    parsed: List[Tuple[dict, Document]] = []
    warnings: List[str] = []
    for layer in raw_layers:
        svg = layer.get("svg") or ""
        layer_name = str(layer.get("name") or f"Layer {len(parsed) + 1}")
        if not svg.strip():
            warnings.append(f"Layer '{layer_name}' arrived empty — skipped.")
            continue
        try:
            sub = svg_parser.parse_svg(svg, name=layer_name)
        except Exception as exc:  # a broken layer shouldn't kill the push
            warnings.append(f"Layer '{layer_name}' could not be parsed: {exc}")
            continue
        # "Outline text" resolves the text to plain path geometry inside
        # Figma's own exporter — by the time we see the SVG there's no
        # <text> left to mark, and build.py needs to know (text bevel, text
        # offset). The sender tells us, in one of two ways: tokens it wrote
        # into its export clone (preferred, exact) or the plain layer names
        # (fallback for when the clone couldn't be made).
        tokens = {
            str(k): str(v)
            for k, v in (layer.get("text_tokens") or {}).items() if k
        }
        clip = layer.get("clip")
        if isinstance(clip, dict):
            _apply_container_clip(sub, clip, warnings)
        # Before the text marking: an outlined border leaves the body under
        # its own name again, and that name is what the text matching reads.
        stroke_tokens = {
            str(k): v
            for k, v in (layer.get("stroke_tokens") or {}).items()
            if k and isinstance(v, dict)
        }
        _apply_stroke_tokens(sub.children, stroke_tokens)
        _apply_stroke_band_tokens(
            sub.children,
            {
                str(k): str(v)
                for k, v in (layer.get("stroke_band_tokens") or {}).items() if k
            },
        )
        # Three routes to knowing what was text, and the first two now run one
        # after the other rather than instead of each other. The tokens are the
        # exact one and the sender only writes them where a name is shared with
        # a layer that is not text, so there are none in a normal port; the
        # names and boxes resolve the rest. The plain names are the last
        # fallback, for Penpot and for senders older than the boxes.
        marked = _mark_tokenised_text(sub.children, tokens)
        boxes = _parse_text_boxes(layer.get("text_boxes"))
        marked += _mark_text_by_boxes(sub.children, boxes)
        # Live text is already known to be text; what it needs from the boxes
        # is the alignment and the box itself.
        _apply_text_alignment(sub.children, boxes)
        if not marked:
            text_names = {
                str(n) for n in (layer.get("text_layer_names") or []) if n
            }
            _mark_outlined_text(sub.children, text_names)
        parsed.append((layer, sub))
        warnings.extend(sub.warnings)

    if not parsed:
        return (
            Document(
                name=name, width=100.0, height=100.0, children=[], gradients={},
                warnings=warnings or ["Push contained no importable layers."],
                key=key, styles=styles,
            ),
            overrides,
        )

    # Normalize absolute coords: combined bbox top-left becomes (0, 0)
    min_x = min(float(layer.get("x") or 0.0) for layer, _ in parsed)
    min_y = min(float(layer.get("y") or 0.0) for layer, _ in parsed)
    max_x = max(
        float(layer.get("x") or 0.0) + (float(layer.get("width") or 0.0) or sub.width)
        for layer, sub in parsed
    )
    max_y = max(
        float(layer.get("y") or 0.0) + (float(layer.get("height") or 0.0) or sub.height)
        for layer, sub in parsed
    )

    children = []
    gradients = {}
    for layer, sub in parsed:
        cx, cy = _anchor_correction(layer, sub)
        dx = float(layer.get("x") or 0.0) - min_x + cx
        dy = float(layer.get("y") or 0.0) - min_y + cy
        _translate_nodes(sub.children, dx, dy)
        # Gradient coordinates live in the layer's own document space and
        # must travel with the artwork. With a gradientTransform the shift
        # composes AFTER it; without one it goes straight into the coords.
        for g in sub.gradients.values():
            if g.transform:
                g.transform = svg_parser.mat_mul((1, 0, 0, 1, dx, dy), g.transform)
            else:
                for k in ("x1", "x2", "cx", "fx"):
                    if k in g.coords:
                        g.coords[k] += dx
                for k in ("y1", "y2", "cy", "fy"):
                    if k in g.coords:
                        g.coords[k] += dy
        # Per-frame key (senders send one id per layer since 0.26.0): each
        # top-level frame becomes an independent port in Blender, so
        # Overwrite replaces exactly the screens you re-port.
        frame = GroupNode(name=sub.name, children=sub.children)
        frame.clip_id = None
        frame.key = str(layer.get("id") or "") or None
        # The exported frame's own box, always — not just when it clips. The
        # build uses it to recognise the frame's own paint, which is how the
        # background and the border get the frame's name instead of coming in
        # as "Rect 1" and "Rect 2".
        try:
            fw = float(layer.get("width") or 0.0)
            fh = float(layer.get("height") or 0.0)
        except (TypeError, ValueError):
            fw = fh = 0.0
        if fw > 0.0 and fh > 0.0:
            frame.frame_box = (
                float(layer.get("x") or 0.0) - min_x,
                float(layer.get("y") or 0.0) - min_y, fw, fh,
            )
        children.append(frame)
        gradients.update(sub.gradients)

    return (
        Document(
            name=name,
            width=max(max_x - min_x, 1.0),
            height=max(max_y - min_y, 1.0),
            children=children,
            gradients=gradients,
            warnings=warnings,
            key=key,
            styles=styles,
        ),
        overrides,
    )
