"""Color parsing, internal CSS (`<style>` + class selectors), and style
resolution: turning an element's inherited/class/presentation/inline
attributes into one resolved Style for the document model."""

from __future__ import annotations

import re
from typing import Dict, Optional

from .model import Color, Gradient, Style
from .xmlutil import _NUM_RE, _floats

# ---------------------------------------------------------------------------
# Colors
# ---------------------------------------------------------------------------

_NAMED_COLORS = {
    "black": (0.0, 0.0, 0.0),
    "white": (1.0, 1.0, 1.0),
    "red": (1.0, 0.0, 0.0),
    "green": (0.0, 0.5, 0.0),
    "lime": (0.0, 1.0, 0.0),
    "blue": (0.0, 0.0, 1.0),
    "yellow": (1.0, 1.0, 0.0),
    "cyan": (0.0, 1.0, 1.0),
    "aqua": (0.0, 1.0, 1.0),
    "magenta": (1.0, 0.0, 1.0),
    "fuchsia": (1.0, 0.0, 1.0),
    "orange": (1.0, 0.647, 0.0),
    "gray": (0.5, 0.5, 0.5),
    "grey": (0.5, 0.5, 0.5),
    "silver": (0.753, 0.753, 0.753),
    "maroon": (0.5, 0.0, 0.0),
    "navy": (0.0, 0.0, 0.5),
    "purple": (0.5, 0.0, 0.5),
    "teal": (0.0, 0.5, 0.5),
    "olive": (0.5, 0.5, 0.0),
}


def parse_color(s: str) -> Optional[Color]:
    """Returns an sRGB color 0..1, or None for 'none'."""
    s = (s or "").strip()
    if not s or s.lower() == "none":
        return None
    if s.startswith("#"):
        h = s[1:]
        if len(h) == 3:
            h = "".join(ch * 2 for ch in h)
        if len(h) >= 6:
            try:
                return tuple(int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4))
            except ValueError:
                return None
        return None
    if s.lower().startswith("rgb"):
        v = _floats(s)
        if len(v) >= 3:
            if "%" in s:
                return tuple(min(x, 100.0) / 100.0 for x in v[:3])
            return tuple(min(x, 255.0) / 255.0 for x in v[:3])
        return None
    if s.lower() == "currentcolor":
        return (0.0, 0.0, 0.0)
    return _NAMED_COLORS.get(s.lower())


# ---------------------------------------------------------------------------
# Internal CSS: <style>.cls { fill: #FF0000; }</style> + class="cls".
#
# This is plain SVG 1.1 styling, not one tool's dialect, and the manual
# import accepts an SVG from anywhere — so it stays even though NO sender we
# ship for writes it: Figma puts everything in presentation attributes, and
# Penpot emits an EMPTY <style/> plus semantic classes ("fills", "strokes")
# that no rule ever defines. Checked 15 ago across the whole corpus: the only
# file with real class rules was the Illustrator sampler, now retired. What
# keeps this path honest is a hand-written SVG inlined in `test_parser.py`
# ("CSS interno"), which is legitimate here precisely because no design tool
# we support emits one to copy from.
# ---------------------------------------------------------------------------

_CSS_RULE_RE = re.compile(r"([^{}]+)\{([^}]*)\}")


def parse_css(css_text: str) -> Dict[str, Dict[str, str]]:
    """Class name -> {property: value}. Only class selectors are supported;
    element and id selectors are ignored."""
    classes: Dict[str, Dict[str, str]] = {}
    text = re.sub(r"/\*.*?\*/", "", css_text or "", flags=re.S)
    for selectors, decls_text in _CSS_RULE_RE.findall(text):
        decls: Dict[str, str] = {}
        for decl in decls_text.split(";"):
            if ":" in decl:
                prop, _, val = decl.partition(":")
                decls[prop.strip().lower()] = val.strip()
        for sel in selectors.split(","):
            sel = sel.strip()
            if sel.startswith("."):
                classes.setdefault(sel[1:], {}).update(decls)
    return classes


# ---------------------------------------------------------------------------
# Style resolution
# ---------------------------------------------------------------------------

_STYLE_PROPS = (
    "fill",
    "stroke",
    "stroke-width",
    "stroke-linecap",
    "stroke-dasharray",
    "stroke-dashoffset",
    "fill-rule",
    "opacity",
    "fill-opacity",
    "stroke-opacity",
    "font-family",
    "font-size",
    "letter-spacing",
    "display",
    "visibility",
)


def _element_style_dict(el, css, parent: Dict[str, str]) -> Dict[str, str]:
    """Merge order: inherited < class rules < presentation attrs < style attr.
    Group opacity accumulates multiplicatively."""
    d = dict(parent)
    parent_opacity = float(parent.get("_opacity", 1.0))
    d.pop("opacity", None)

    merged: Dict[str, str] = {}
    for cls in (el.get("class") or "").split():
        merged.update(css.get(cls, {}))
    for prop in _STYLE_PROPS:
        val = el.get(prop)
        if val is not None:
            merged[prop] = val
    for decl in (el.get("style") or "").split(";"):
        if ":" in decl:
            prop, _, val = decl.partition(":")
            merged[prop.strip().lower()] = val.strip()

    own_opacity = 1.0
    if "opacity" in merged:
        try:
            own_opacity = float(merged.pop("opacity"))
        except ValueError:
            own_opacity = 1.0
    d.update(merged)
    d["_opacity"] = str(parent_opacity * own_opacity)
    return d


_URL_RE = re.compile(r"url\(\s*['\"]?#([^)'\"]+)['\"]?\s*\)")


def _resolve_style(d: Dict[str, str], gradients: Dict[str, Gradient]) -> Style:
    fill_raw = d.get("fill", "#000000")  # SVG default fill is black
    gradient_id = None
    m = _URL_RE.match(fill_raw.strip()) if fill_raw else None
    if m:
        gradient_id = m.group(1)
        grad = gradients.get(gradient_id)
        fill = grad.stops[0].color if grad and grad.stops else (0.5, 0.5, 0.5)
    else:
        fill = parse_color(fill_raw)

    stroke_raw = d.get("stroke", "none")
    stroke_gradient = None
    ms = _URL_RE.match(stroke_raw.strip() or "")
    if ms:
        # Same treatment the fill gets: keep the reference AND a flat
        # fallback colour. Until 0.54.0 this branch returned stroke=None,
        # which made the whole stroke invisible without a single warning.
        stroke_gradient = ms.group(1)
        grad = gradients.get(stroke_gradient)
        stroke = grad.stops[0].color if grad and grad.stops else (0.5, 0.5, 0.5)
    else:
        stroke = parse_color(stroke_raw)

    def _f(key, default):
        try:
            return float(_NUM_RE.search(d.get(key, "")).group(0))
        except (AttributeError, ValueError):
            return default

    # "none" (the default) has no digits, so _floats gives [] — same result
    # as an explicit "none" or an absent attribute. A single 0 (or several
    # zeros) is a degenerate array; dash_subpaths treats it as solid too.
    dasharray = tuple(v for v in _floats(d.get("stroke-dasharray", "")))

    return Style(
        fill=fill,
        fill_opacity=_f("fill-opacity", 1.0),
        stroke=stroke,
        stroke_width=_f("stroke-width", 1.0),
        stroke_opacity=_f("stroke-opacity", 1.0),
        opacity=float(d.get("_opacity", 1.0)),
        fill_gradient=gradient_id,
        stroke_gradient=stroke_gradient,
        stroke_linecap=(d.get("stroke-linecap") or "butt").strip().lower(),
        fill_rule=(d.get("fill-rule") or "nonzero").strip().lower(),
        stroke_dasharray=dasharray,
        stroke_dashoffset=_f("stroke-dashoffset", 0.0),
    )
