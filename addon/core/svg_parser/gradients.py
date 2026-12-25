"""Linear/radial gradient defs -> Gradient objects (stops, coords,
transform). Consumed by build.py to build the real node-based gradient
material; style.py only needs the first stop as a flat-color fallback.

A gradient may inherit its stops from another one through xlink:href instead
of carrying them, and `stops_of` follows that chain. This is plain SVG 1.1,
not one tool's habit: **Inkscape writes every gradient that way** — a base
one holding the colours and a second one holding only the placement — and
Illustrator did too. Neither Figma nor Penpot needs it (both repeat the stops
in full in every <defs>), so NO fixture in the corpus reaches this; it is
pinned by a hand-written SVG in test_parser.py, which is the only thing
standing between it and a well-meant deletion. It was deleted once, in
0.79.12, on the grounds that it was Illustrator support, and put back the
same day: without it an Inkscape gradient arrives with no stops and falls
back to flat grey.

The `seen` set is what keeps a circular href (a -> b -> a) from recursing
forever, and the chain only kicks in when the gradient has no stops of its
own — a gradient that carries them never looks at its href."""

from __future__ import annotations

from typing import Dict
from xml.etree import ElementTree as ET

from .model import Gradient, GradientStop
from .style import parse_color
from .xmlutil import _NUM_RE, _local
from .geometry import parse_transform


def _collect_gradients(root) -> Dict[str, Gradient]:
    raw: Dict[str, ET.Element] = {}
    for el in root.iter():
        if _local(el.tag) in ("linearGradient", "radialGradient") and el.get("id"):
            raw[el.get("id")] = el

    def stops_of(el, seen=None):
        seen = seen or set()
        stops = []
        for child in el:
            if _local(child.tag) != "stop":
                continue
            decls = {}
            for d in (child.get("style") or "").split(";"):
                if ":" in d:
                    p, _, v = d.partition(":")
                    decls[p.strip()] = v.strip()
            color_raw = child.get("stop-color") or decls.get("stop-color") or "#000"
            op_raw = child.get("stop-opacity") or decls.get("stop-opacity") or "1"
            try:
                off = float(_NUM_RE.search(child.get("offset") or "0").group(0))
            except (AttributeError, ValueError):
                off = 0.0
            if "%" in (child.get("offset") or ""):
                off /= 100.0
            stops.append(
                GradientStop(
                    offset=off,
                    color=parse_color(color_raw) or (0, 0, 0),
                    opacity=float(op_raw) if _NUM_RE.match(op_raw) else 1.0,
                )
            )
        if not stops:  # a gradient can inherit its stops from another one
            href = (
                el.get("{http://www.w3.org/1999/xlink}href") or el.get("href") or ""
            ).lstrip("#")
            if href and href in raw and href not in seen:
                seen.add(href)
                stops = stops_of(raw[href], seen)
        return stops

    gradients: Dict[str, Gradient] = {}
    for gid, el in raw.items():
        kind = "linear" if _local(el.tag) == "linearGradient" else "radial"
        coords = {}
        keys = ("x1", "y1", "x2", "y2") if kind == "linear" else ("cx", "cy", "r", "fx", "fy")
        for k in keys:
            if el.get(k) is not None:
                try:
                    coords[k] = float(_NUM_RE.search(el.get(k)).group(0))
                except (AttributeError, ValueError):
                    pass
        gt = el.get("gradientTransform")
        gradients[gid] = Gradient(
            id=gid,
            kind=kind,
            stops=sorted(stops_of(el), key=lambda s: s.offset),
            coords=coords,
            transform=parse_transform(gt) if gt else None,
        )
    return gradients
