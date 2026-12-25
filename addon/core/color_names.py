# Human-recognizable Spanish names for solid colors that don't come from a
# Figma Color Style ("amarillo claro", "rojo pastel", "azul eléctrico"...).
#
# ARCHITECTURE RULE: no bpy here (same as svg_parser.py) — testable anywhere.
#
# This is a bucketed approximation, not a perceptual color-name match: hue,
# lightness and saturation each fall into a handful of ranges, and the name
# is assembled from those. Two visually distinct colors can land on the same
# name (build.py disambiguates with "(2)", "(3)"... when that happens); the
# point is a name a person recognizes at a glance in the outliner, not a
# precise color-science label.

from __future__ import annotations

import colorsys
from typing import Tuple

Color = Tuple[float, float, float]

# (upper hue bound in degrees, name). Checked in order; first match wins.
# 0/360 wraps around red, so "Rojo" appears both at the start and the end.
_HUE_NAMES = (
    (15.0, "Rojo"),
    (45.0, "Naranja"),
    (70.0, "Amarillo"),
    (100.0, "Verde lima"),
    (155.0, "Verde"),
    (175.0, "Verde azulado"),
    (205.0, "Cian"),
    (250.0, "Azul"),
    (280.0, "Azul violeta"),
    (320.0, "Violeta"),
    (345.0, "Magenta"),
    (361.0, "Rojo"),
)


def _hue_name(h360: float) -> str:
    for limit, name in _HUE_NAMES:
        if h360 < limit:
            return name
    return "Rojo"  # unreachable: last bucket covers up to 361


def semantic_name(color: Color) -> str:
    """sRGB 0..1 -> a Spanish color name with a light/dark/pastel/electric
    qualifier where it fits. Achromatic colors (grays, black, white) skip
    the hue name entirely."""
    r, g, b = color
    h, l, s = colorsys.rgb_to_hls(
        min(max(r, 0.0), 1.0), min(max(g, 0.0), 1.0), min(max(b, 0.0), 1.0)
    )
    h360 = h * 360.0

    if s < 0.08:  # achromatic: hue is meaningless noise at this saturation
        if l > 0.94:
            return "Blanco"
        if l < 0.06:
            return "Negro"
        if l > 0.7:
            return "Gris claro"
        if l < 0.3:
            return "Gris oscuro"
        return "Gris"

    base = _hue_name(h360)
    if l > 0.8 and s < 0.55:
        return f"{base} pastel"
    if s > 0.75 and 0.35 <= l <= 0.65:
        return f"{base} eléctrico"
    if l > 0.75:
        return f"{base} claro"
    if l < 0.3:
        return f"{base} oscuro"
    return base
