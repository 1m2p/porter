"""The entry point: parse_svg() and the recursive tree walk that ties
every other module in this package together — style resolution, shapes,
text, image fills, local <use> resolution, clip capture — into the
Document model build.py consumes."""

from __future__ import annotations

from typing import Dict
from xml.etree import ElementTree as ET

from .model import Document, GroupNode, ImageNode, PathNode
from .xmlutil import _floats, _local, _node_name
from .geometry import (
    dash_subpaths, mat_apply, mat_mul, parse_path_d, parse_transform,
    _segments_to_subpath, _shape_to_subpaths,
)
from .style import _element_style_dict, _resolve_style, parse_css
from .gradients import _collect_gradients
from .images import _collect_image_defs, _el_href, _image_fill_id, _image_node_from_fill
from .text import _parse_text
from .clipping import (
    _apply_inside_mask, _apply_outside_mask, _clip_subpaths_for, has_stroke_seam,
    mask_band,
)

_SKIP_TAGS = {"defs", "style", "metadata", "title", "desc", "clipPath", "mask", "symbol", "pattern", "filter"}


def _walk(el, ctm, style_dict, css, gradients, imgdefs, doc, counter):
    images, patterns = imgdefs
    nodes = []
    for child in el:
        tag = _local(child.tag)
        if tag in _SKIP_TAGS:
            continue

        child_style = _element_style_dict(child, css, style_dict)
        if child_style.get("display", "").strip() == "none":
            continue
        m = mat_mul(ctm, parse_transform(child.get("transform") or ""))

        if tag == "g":
            counter["group"] += 1
            group = GroupNode(name=_node_name(child, f"Group {counter['group']}"))
            group.clip_subpaths = _clip_subpaths_for(child, m, doc)
            if group.clip_subpaths is not None:
                cp = (child.get("clip-path") or "").strip().replace("'", "").replace('"', "")
                group.clip_id = cp[5:-1] if cp.startswith("url(#") else None
            group.children = _walk(child, m, child_style, css, gradients, imgdefs, doc, counter)
            if group.children:
                nodes.append(group)
        elif tag in ("path", "rect", "circle", "ellipse", "line", "polyline", "polygon"):
            counter["shape"] += 1
            style = _resolve_style(child_style, gradients)
            if tag == "path":
                # Zero-width spurs go only from an outline nobody strokes: on a
                # stroked one the out-and-back is a visible tick. Figma writes
                # fill and stroke as separate elements (no path in the test
                # corpus carries both), so its fills are always cleaned.
                fill_only = not (style.stroke is not None or style.stroke_gradient)
                subpaths = [
                    _segments_to_subpath(s, closed, m, drop_spurs=fill_only)
                    for s, closed in parse_path_d(
                        child.get("d") or "", doc.warnings,
                        child.get("id") or f"Shape {counter['shape']}")
                ]
                subpaths = [sp for sp in subpaths if sp.anchors]
                default = f"Shape {counter['shape']}"
            else:
                subpaths = _shape_to_subpaths(child, tag, m)
                default = f"{tag.capitalize()} {counter['shape']}"
            if not subpaths:
                continue
            # Figma inside-stroke border: band at 2x width + '-inside-'
            # mask. Clip to the mask bbox so borders measure what the
            # design says (2px border = 2px band, not 4).
            mask = mask_band(child, m, doc)
            is_border_band = mask is not None
            if mask is not None:
                mask_rect, mask_mode = mask
                clipped = (_apply_inside_mask(subpaths, mask_rect)
                           if mask_mode == "inside"
                           else _apply_outside_mask(subpaths, mask_rect))
                if clipped is not None:
                    subpaths = clipped
                else:
                    doc.warnings.append(
                        "A masked border shape wasn't the usual straight "
                        "band — imported unclipped (may look thicker)."
                    )
            if not is_border_band:
                # A centred stroke needs no mask, so the only thing left of
                # it is the seam in its own outline (see has_stroke_seam).
                is_border_band = has_stroke_seam(subpaths)
            name = _node_name(child, default)
            # stroke-dasharray: only for stroke-only paths (no fill). A
            # filled shape's border is a companion object built later from
            # this same style/subpaths (build.py) — dashing that combo is
            # unscoped for v1 (aparcado, ver BACKLOG.md), real cases are
            # plain dividers/borders with no fill at all.
            if (style.stroke is not None and style.stroke_width > 0
                    and style.fill is None and not style.fill_gradient
                    and style.stroke_dasharray):
                subpaths = dash_subpaths(
                    subpaths, style.stroke_dasharray, style.stroke_dashoffset
                )
                if not subpaths:
                    continue
            pattern_id = _image_fill_id(child_style, patterns)
            if pattern_id:
                # Image fill (Figma): the shape becomes an image plane.
                # v1: bounding box; rounded corners aren't cut yet.
                node = _image_node_from_fill(
                    name, subpaths, pattern_id, images, patterns, style,
                    doc.warnings,
                )
                if node:
                    nodes.append(node)
                    continue
            nodes.append(PathNode(name=name, subpaths=subpaths, style=style,
                                  is_border_band=is_border_band))
        elif tag == "text":
            counter["text"] += 1
            tn = _parse_text(
                child, ctm, style_dict, css, gradients,
                _node_name(child, f"Text {counter['text']}"),
            )
            if tn:
                nodes.append(tn)
        elif tag == "use":
            # Local <use> referencing a plain shape resolves in place — Penpot
            # exports every board border this way (a rect with stroke lives in
            # <defs>, a <use> paints it). Symbols and nested svg stay skipped.
            ref = _el_href(child).lstrip("#")
            target = getattr(doc, "refs", {}).get(ref)
            depth = counter.get("use_depth", 0)
            if target is not None and _local(target.tag) not in ("symbol", "svg") and depth < 4:
                # <use> x/y attrs translate the target; its transform composes
                ux = _floats(child.get("x") or "")
                uy = _floats(child.get("y") or "")
                um = mat_mul(m, (1, 0, 0, 1, ux[0] if ux else 0.0, uy[0] if uy else 0.0))
                holder = ET.Element("g")
                holder.append(target)
                counter["use_depth"] = depth + 1
                try:
                    nodes.extend(_walk(holder, um, child_style, css, gradients,
                                       imgdefs, doc, counter))
                finally:
                    counter["use_depth"] = depth
            else:
                doc.warnings.append(
                    "<use> (symbol instance) skipped — expand symbols before export."
                )
        elif tag == "image":
            # Direct <image> element: the whole image, no crop
            counter["shape"] += 1
            href = _el_href(child)
            if not href.startswith("data:"):
                doc.warnings.append("External (non-embedded) <image> skipped.")
                continue

            def f(attr):
                v = _floats(child.get(attr) or "")
                return v[0] if v else 0.0

            x, y, w, h = f("x"), f("y"), f("width"), f("height")
            if w <= 0 or h <= 0:
                doc.warnings.append("<image> without size skipped.")
                continue
            corners = [mat_apply(m, p) for p in
                       ((x, y), (x + w, y), (x + w, y + h), (x, y + h))]
            nodes.append(ImageNode(
                name=_node_name(child, f"Image {counter['shape']}"),
                corners=corners, href=href, img_width=w, img_height=h,
                opacity=float(child_style.get("_opacity", 1.0)),
            ))
        elif tag in ("svg", "switch", "a", "foreignObject"):
            # `switch`, `a` and `foreignObject` are transparent wrappers, so
            # descending into them is right. A nested `<svg>` is NOT: it carries
            # its own x/y, its viewBox and an implicit clip, and here it is
            # walked as if it were a `<g>`, so its contents come in shifted and
            # at the wrong scale. Measured on a minimal case (viewBox 0..25
            # mapped to 50, at x=20 y=20): the rect lands at 0..10 instead of
            # 20..40. Neither Figma nor Penpot emits a nested svg, so this only
            # shows up hand-importing a file from Sketch, Inkscape or written by
            # hand. It warns instead of skipping: half a shape placed is more
            # use than none, but staying quiet about it is not.
            if tag == "svg":
                doc.warnings.append(
                    "Nested <svg> imported as a plain group: its own position, "
                    "viewBox scaling and clipping are ignored, so what's "
                    "inside may land in the wrong place or size."
                )
            nodes.extend(_walk(child, m, child_style, css, gradients, imgdefs, doc, counter))
    return nodes


def _is_benign_clip(el, doc_width: float, doc_height: float) -> bool:
    """A clipPath that carries no design intent, so warning about it would
    be noise on every single push. Two shapes of the same thing:
    - Penpot labels every board's "clip content" wrapper (class frame-clip)
      and its inner-border trick (id inner-stroke-*) explicitly.
    - Figma wraps every exported frame in a plain rect the size of the
      document: that's the frame boundary we already honor.
    """
    cid = el.get("id")
    if not cid:
        return False
    if "frame-clip" in (el.get("class") or "") or cid.startswith("inner-stroke"):
        return True
    kids = list(el)
    if len(kids) != 1 or _local(kids[0].tag) != "rect":
        return False
    rect = kids[0]

    def attr(name, default=0.0):
        values = _floats(rect.get(name) or "")
        return values[0] if values else default

    return (abs(attr("x")) < 0.5 and abs(attr("y")) < 0.5
            and abs(attr("width") - doc_width) < max(1.0, doc_width * 0.01)
            and abs(attr("height") - doc_height) < max(1.0, doc_height * 0.01)
            and not rect.get("rx"))


def _has_unhandled_mask(root, doc_width: float, doc_height: float, baked_ids) -> bool:
    """True when something in the file is masked in a way we did NOT
    resolve, so the shapes come in whole and the user deserves to know.
    Already resolved, and therefore silent: the clips baked into geometry
    (baked_ids), the benign frame wrappers, and Figma's border masks, both
    '-inside-' and '-outside-', whose band the walk already clipped to the
    half the mask keeps.
    """
    silent = {f"url(#{i})" for i in baked_ids}
    silent.update(
        f"url(#{el.get('id')})" for el in root.iter()
        if _local(el.tag) == "clipPath" and _is_benign_clip(el, doc_width, doc_height)
    )
    for el in root.iter():
        if _local(el.tag) == "mask":
            mid = el.get("id") or ""
            if "-inside-" not in mid and "-outside-" not in mid:
                return True
            continue
        clip = (el.get("clip-path") or "").strip().replace("'", "").replace('"', "")
        if clip and clip not in silent:
            return True
        mask_ref = el.get("mask") or ""
        if mask_ref and "-inside-" not in mask_ref and "-outside-" not in mask_ref:
            return True
    return False


def _collect_clip_ids(nodes, out):
    """Clip ids of every group we captured a clip shape for. Those are handled
    now (the build applies them as a Boolean mask), so they must not count as
    unhandled masks."""
    for n in nodes:
        if isinstance(n, GroupNode):
            if n.clip_subpaths is not None and n.clip_id:
                out.add(n.clip_id)
            _collect_clip_ids(n.children, out)


def parse_svg(svg_text: str, name: str = "SVG") -> Document:
    root = ET.fromstring(svg_text)
    if _local(root.tag) != "svg":
        raise ValueError("Not an SVG file")

    # Document size: viewBox wins; width/height attrs as fallback
    vb = _floats(root.get("viewBox") or "")
    if len(vb) == 4:
        min_x, min_y, width, height = vb
    else:
        min_x = min_y = 0.0
        w = _floats(root.get("width") or "")
        h = _floats(root.get("height") or "")
        width = w[0] if w else 1000.0
        height = h[0] if h else 1000.0

    css: Dict[str, Dict[str, str]] = {}
    for el in root.iter():
        if _local(el.tag) == "style":
            css.update(parse_css("".join(el.itertext())))

    gradients = _collect_gradients(root)
    imgdefs = _collect_image_defs(root)

    doc = Document(
        name=name, width=width, height=height, children=[], gradients=gradients
    )
    base_ctm = (1, 0, 0, 1, -min_x, -min_y)
    counter = {"group": 0, "shape": 0, "text": 0}
    # The <svg> element's own presentation attributes are the top of the
    # inheritance chain. Figma exports <svg fill="none"> and omits fill on
    # stroke-only children — without this, they'd get SVG's black default.
    root_style = _element_style_dict(
        root, css, {"fill": "#000000", "_opacity": "1.0"}
    )
    # id -> element map so local <use> references resolve in place (Penpot
    # paints board borders through <defs> + <use>)
    doc.refs = {el.get("id"): el for el in root.iter() if el.get("id")}
    doc.children = _walk(root, base_ctm, root_style, css, gradients, imgdefs, doc, counter)

    # Clips are NOT baked into geometry here: they stay on the GroupNode as
    # clip_subpaths and the build decides what to do with each one (cut it into
    # the vectors when the shapes allow it, a Boolean mask otherwise). Collect
    # the ids we captured, so the warning below only fires for the ones we
    # genuinely could not take: a <mask> element, or a clip-path sitting on
    # something that is not a group.
    handled_ids: set = set()
    _collect_clip_ids(doc.children, handled_ids)

    if _has_unhandled_mask(root, width, height, handled_ids):
        doc.warnings.append(
            "A mask or clip in this file couldn't be resolved — the shapes "
            "under it came in whole, without it applied."
        )
    return doc
