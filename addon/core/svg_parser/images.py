"""Raster image fills: <pattern>+<use>+<image> (Figma's image fills) and
direct <image> elements. Resolves which image backs a shape
and the crop/UV window build.py needs to reproduce Figma's 'Fill' framing —
including a general affine crop for reframes with rotation, verified against
real exports (tests/img - *.svg)."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from .model import ImageNode, Style, SubPath, Vec
from .style import _URL_RE
from .xmlutil import _floats, _local
from .geometry import IDENTITY, mat_inverse, parse_transform

_XLINK_HREF = "{http://www.w3.org/1999/xlink}href"


def _el_href(el) -> str:
    return el.get(_XLINK_HREF) or el.get("href") or ""


def _collect_image_defs(root) -> Tuple[Dict[str, dict], Dict[str, dict]]:
    """Returns (images, patterns).
    images: image element id -> {width, height, href}
    patterns: pattern id -> {image_id, transform, content_units}"""
    images: Dict[str, dict] = {}
    patterns: Dict[str, dict] = {}
    for el in root.iter():
        tag = _local(el.tag)
        if tag == "image" and el.get("id"):
            images[el.get("id")] = {
                "width": float(_floats(el.get("width") or "0")[0]) if el.get("width") else 0.0,
                "height": float(_floats(el.get("height") or "0")[0]) if el.get("height") else 0.0,
                "href": _el_href(el),
            }
        elif tag == "pattern" and el.get("id"):
            image_id = None
            transform = IDENTITY
            for child in el:
                ctag = _local(child.tag)
                if ctag == "use":
                    ref = _el_href(child).lstrip("#")
                    if ref:
                        image_id = ref
                        transform = parse_transform(child.get("transform") or "")
                        break
                elif ctag == "image":
                    # image directly inside the pattern, no <use>
                    image_id = child.get("id") or f"__inline_{el.get('id')}"
                    images.setdefault(image_id, {
                        "width": float(_floats(child.get("width") or "0")[0]) if child.get("width") else 0.0,
                        "height": float(_floats(child.get("height") or "0")[0]) if child.get("height") else 0.0,
                        "href": _el_href(child),
                    })
                    transform = parse_transform(child.get("transform") or "")
                    break
            patterns[el.get("id")] = {
                "image_id": image_id,
                "transform": transform,
                "content_units": el.get("patternContentUnits") or "objectBoundingBox",
            }
    return images, patterns


def _pattern_uv_rect(transform, content_units: str, img_w: float, img_h: float,
                     warnings: List[str], name: str):
    """The pattern's <use> transform maps image pixels -> objectBoundingBox
    (0..1 across the shape). Inverting it tells us which window of the image
    is visible — Figma's 'Fill'/'Crop' framing. Returns (uv_rect, uv_transform):
    axis-aligned crops resolve to a UV rect in Blender space (v up) with
    uv_transform None; a rotated crop (Figma's manual reframe with rotation)
    can't be a rect, so it returns the full rect plus the inverted matrix and
    build.py maps every vertex through it. Verified against real
    exports (tests/img - *.svg)."""
    full = (0.0, 1.0, 1.0, 0.0)
    if content_units != "objectBoundingBox" or img_w <= 0 or img_h <= 0:
        if content_units != "objectBoundingBox":
            warnings.append(
                f"Image '{name}': pattern uses '{content_units}' units — "
                "imported without crop."
            )
        return full, None
    a, b, c, d, e, f = transform
    if abs(b) > 1e-9 or abs(c) > 1e-9 or abs(a) < 1e-12 or abs(d) < 1e-12:
        inv = mat_inverse(transform)
        if inv is None:
            warnings.append(
                f"Image '{name}': degenerate pattern transform — imported without crop."
            )
            return full, None
        return full, inv
    # bbox coord = a*px + e  ->  px = (bbox - e) / a  (same for y with d, f)
    px_left, px_right = (0.0 - e) / a, (1.0 - e) / a
    py_top, py_bottom = (0.0 - f) / d, (1.0 - f) / d
    return (
        px_left / img_w,
        px_right / img_w,
        1.0 - py_top / img_h,     # SVG y-down -> UV v-up
        1.0 - py_bottom / img_h,
    ), None


def _image_fill_id(style_dict: Dict[str, str], patterns: Dict[str, dict]) -> Optional[str]:
    """If the element's fill references a pattern that wraps an image,
    return that pattern id."""
    m = _URL_RE.match((style_dict.get("fill") or "").strip())
    if not m:
        return None
    pat = patterns.get(m.group(1))
    return m.group(1) if pat and pat.get("image_id") else None


def _bbox_corners(subpaths: List[SubPath]) -> Optional[List[Vec]]:
    xs = [a.co[0] for sp in subpaths for a in sp.anchors]
    ys = [a.co[1] for sp in subpaths for a in sp.anchors]
    if not xs:
        return None
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]  # TL, TR, BR, BL


def _image_node_from_fill(name: str, subpaths, pattern_id: str,
                          images, patterns, style: Style,
                          warnings: List[str]) -> Optional[ImageNode]:
    corners = _bbox_corners(subpaths)
    if corners is None:
        return None
    pat = patterns[pattern_id]
    img = images.get(pat["image_id"]) or {}
    href = img.get("href") or ""
    if not href.startswith("data:"):
        warnings.append(f"Image '{name}': external image reference — skipped.")
        return None
    uv, uv_t = _pattern_uv_rect(
        pat["transform"], pat["content_units"],
        img.get("width", 0.0), img.get("height", 0.0), warnings, name,
    )
    return ImageNode(
        name=name,
        corners=corners,
        href=href,
        img_width=img.get("width", 0.0),
        img_height=img.get("height", 0.0),
        uv_rect=uv,
        uv_transform=uv_t,
        opacity=style.fill_opacity * style.opacity,
        subpaths=subpaths,
    )
