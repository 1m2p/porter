"""Two unrelated-but-small concerns that both operate on the parsed tree
before any Blender object exists, so they live together in one file:

- Semantic naming: deciding whether a merged group should lend its name to
  the single object it collapsed into ("Tap Bar Icon" instead of
  "Vector.003"), and recognizing "ghost" shapes Penpot/Figma export with no
  visible fill or stroke.
- Footprints: the 2D bounding box of a node in document space, used by
  build.structure's z-stacking (a shape only rises above what it actually
  overlaps).
"""

from __future__ import annotations

from ..names import is_generic_name as _is_generic_name
from ..svg_parser import GroupNode, ImageNode, PathNode, Style, TextNode

# Semantic naming: Figma frames aren't groups — an icon is usually a
# Vector inside a Frame inside a component named "Tap Bar Icon", where only
# the OUTER name means anything. We merge the hierarchy (a 1:1 layer tree
# makes no sense in Blender), so a shape that arrives anonymous is named
# after the nearest ancestor somebody actually named, plus what it is:
# "icon/export - Fill", ".table-cell - Text". What counts as anonymous is
# `core/names.py`, which payload.py shares to decide the same question.


# Figma auto-names a text layer with its own content, so a paragraph reaches
# Blender as a 90-character object name. The outliner cuts on the right, so a
# column of those reads as one repeated blur, and Blender's own ".001" lands at
# the end of it.
_NAME_LIMIT = 25
# How far back a space may be to be worth cutting at instead of mid-word.
_NAME_WORD_TAIL = 8


def short_name(name: str) -> str:
    """The name a TEXT object shows in the outliner: a dry cut at 25
    characters, moved back to a space when one falls near the end (no
    ellipsis).

    Only text, and that is the whole reason it is safe: a text layer's name is
    its own content, which is prose and can be any length, while every other
    name was typed by whoever made the design and is already short. Cutting
    those instead loses the part that tells them apart, measured on
    role-templates: `table / audit-log / row_10 - Fill` came out as
    `table / audit-log / - Fill`, eleven rows collapsed into one name.

    This runs at BUILD time and never in `payload.py`, on purpose: matching a
    shape to its text layer (`_same_layer_name`) compares against the name
    Figma wrote, so the full name has to survive until the marking is done.
    """
    name = (name or "").strip()
    if len(name) <= _NAME_LIMIT:
        return name
    cut = name[:_NAME_LIMIT]
    space = cut.rfind(" ")
    if space >= _NAME_LIMIT - _NAME_WORD_TAIL:
        cut = cut[:space]
    return cut.rstrip()


def _semantic_of(group):
    """The name a container lends to the nameless shapes under it, or None
    if the container has no name of its own worth lending."""
    name = getattr(group, "name", None)
    return None if _is_generic_name(name) else name


def _node_role(node) -> str:
    """What a nameless shape IS, for the second half of its name."""
    if isinstance(node, TextNode):
        return "Text"
    if isinstance(node, ImageNode):
        return "Image"
    if isinstance(node, PathNode):
        return "Stroke" if _is_border_node(node) else "Fill"
    return "Item"


def _visible_children(group: GroupNode) -> list:
    return [c for c in group.children
            if not (isinstance(c, PathNode) and _is_invisible(c.style))]


def _is_collection_container(group) -> bool:
    """True when this group deserves its own collection in the outliner.

    Three conditions, and the third is the one that matters (measured on
    three real screens: it takes 126 candidates down to 57, and the depth
    from 10 levels to 6). A pass-through is a group whose only child is
    another group, which is what Figma's auto-layout wrappers look like:
    they carry a name worth borrowing but grouping nothing, so they lend
    their name to what's inside and never spend a level on themselves."""
    if not isinstance(group, GroupNode) or _is_generic_name(group.name):
        return False
    if len(_visible_leaves(group)) < 2:
        return False
    kids = _visible_children(group)
    return not (len(kids) == 1 and isinstance(kids[0], GroupNode))


def _is_invisible(style: Style) -> bool:
    """No fill, no gradient, no stroke: invisible by design. Penpot exports
    one of these per board (it splits every shape into a 'fills' copy and a
    'strokes' copy; a board with no fill still emits the fills copy without
    attributes, which inherits fill="none" from the root). Importing them
    made a ghost 1px border tube around every board."""
    return (
        style.fill is None
        and not style.fill_gradient
        and (style.stroke is None or style.stroke_width <= 0)
    )


def _visible_leaves(group: GroupNode) -> list:
    out = []
    for c in group.children:
        if isinstance(c, GroupNode):
            out.extend(_visible_leaves(c))
        elif isinstance(c, PathNode):
            if not _is_invisible(c.style):
                out.append(c)
        else:
            out.append(c)
    return out


def _subpath_bbox(sp):
    """The 2D box of ONE subpath, cached on the subpath itself.

    Caching is safe because nothing moves an anchor during the build: what gets
    written are the points of Blender's datablock, not these. What DOES change
    shape before reaching here (`payload._inset_paths`, `offset_subpaths`,
    `clip_rounded_rects`) REPLACES the list with new subpaths, which arrive with
    no cache.

    Why it is needed: on a 279-object screen this was asked 2,987 times from
    seven different places (`build_path`, `cull_overflow`,
    `_is_frame_own_paint`, `_generated_box`, `_border_inset`, `_node_footprint`
    and `surface_of`), nearly always about the same shape. The box is wrapped in
    a tuple so that None can be cached too.
    """
    box = getattr(sp, "_ai2b_bbox", None)
    if box is not None:
        return box[0]
    x0 = y0 = float("inf")
    x1 = y1 = float("-inf")
    for a in sp.anchors:
        for p in (a.co, a.handle_l, a.handle_r):
            px, py = p[0], p[1]
            if px < x0:
                x0 = px
            if px > x1:
                x1 = px
            if py < y0:
                y0 = py
            if py > y1:
                y1 = py
    box = None if x0 > x1 else (x0, y0, x1, y1)
    try:
        sp._ai2b_bbox = (box,)
    except (AttributeError, TypeError):
        pass
    return box


def _subpaths_bbox(subpaths, pad: float = 0.0):
    """2D bbox in document space. Handles included: a bezier segment lives
    inside the convex hull of its control points, so this is a true bound."""
    boxes = [b for b in (_subpath_bbox(sp) for sp in subpaths or []) if b]
    if not boxes:
        return None
    return (min(b[0] for b in boxes) - pad, min(b[1] for b in boxes) - pad,
            max(b[2] for b in boxes) + pad, max(b[3] for b in boxes) + pad)


def _is_border_node(node) -> bool:
    """True for a path that paints a border and nothing else: a line, a
    divider, a frame's border. It's the same piece whether it ends up swept
    as a curve or drawn as a filled ring, and both are borders for the
    purposes of stacking and height.

    Two shapes reach here. A live stroke, which is a path with a stroke and
    no fill. And one Figma outlined on its way out, which arrives as an
    ordinary FILLED path — the parser recognises those by their mask or
    their seam and marks them is_border_band, and that mark is the only
    thing left saying this was a stroke."""
    if not isinstance(node, PathNode):
        return False
    if getattr(node, "is_border_band", False):
        return True
    style = node.style
    return (style.fill is None and not style.fill_gradient
            and style.stroke is not None and style.stroke_width > 0)


def _node_footprint(node):
    """Approximate 2D footprint of a node in document space, for z stacking.
    Exact for paths/images; rough for live text (font metrics are unknown
    before Blender lays it out — a generous estimate only risks one extra
    stacking level, never a missed overlap in practice)."""
    if isinstance(node, PathNode):
        pad = 0.0
        if node.style.stroke is not None and node.style.stroke_width:
            pad = node.style.stroke_width / 2.0
        return _subpaths_bbox(node.subpaths, pad)
    if isinstance(node, ImageNode):
        xs = [c[0] for c in node.corners]
        ys = [c[1] for c in node.corners]
        return (min(xs), min(ys), max(xs), max(ys))
    if isinstance(node, TextNode):
        # An ALIGNED text carries the layer box the sender measured, and its
        # anchor is no longer the left edge, so the estimate below would place
        # the block half a box to the right. The box is exact; the estimate
        # stays for everything else on purpose, because swapping it in for
        # every live text moves the null of every port that has one and that
        # is not this fix's business (ficha 036).
        if getattr(node, "box", None) is not None and getattr(
                node, "align", "left") != "left":
            return node.box
        n_chars = max((len(line) for line in node.lines), default=0)
        w = 0.62 * node.font_size * n_chars          # average glyph advance
        h = 1.2 * node.font_size * max(len(node.lines), 1)
        x, y = node.pos                               # baseline, first line
        return (x, y - node.font_size, x + w, y - node.font_size + h)
    if isinstance(node, GroupNode):
        boxes = [b for b in (_node_footprint(c) for c in node.children) if b]
        if not boxes:
            return None
        return (
            min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes),
        )
    return None


def _isect_bbox(a, b):
    """Intersection of two bboxes, or None if they don't overlap."""
    if a is None:
        return b
    if b is None:
        return a
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1, y1)


def _subtree_footprint(node):
    """Union of the 2D footprints under this node, document space — the design
    bounds a null should centre on. Content under a clip is clamped to the clip
    bounds: a shape that overflows its frame (the mask hides the overflow) must
    not drag the frame's centre off — a fill taller than the
    track once pulled the null down."""
    boxes = []

    def clip_bbox(g):
        subs = getattr(g, "clip_subpaths", None)
        return _subpaths_bbox(subs) if subs else None

    def walk(n, clip):
        kids = getattr(n, "children", None)
        if kids is not None:
            here = _isect_bbox(clip, clip_bbox(n)) if clip_bbox(n) else clip
            for k in kids:
                walk(k, here)
            return
        box = _node_footprint(n)
        if clip is not None:
            box = _isect_bbox(box, clip)
        if box is not None:
            boxes.append(box)

    walk(node, None)
    if not boxes:
        return None
    return (min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes))
