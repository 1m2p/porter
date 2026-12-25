# What a layer name means, with no bpy in sight so both sides can use it:
# `payload.py` reads names to work out what used to be text, and
# `build/naming.py` reads them to decide whether a shape arrived anonymous.
#
# ARCHITECTURE RULE: no bpy here (same as svg_parser.py) — testable anywhere.

from __future__ import annotations

import re

# Figma's own auto-names, and the list has to include the decorated ones:
# outlining a stroke produces "Vector (Stroke)_9", which is as meaningless as
# "Vector 9" but used to pass as a real name and bury the component's name
# underneath it (measured on real screens).
_GENERIC_NAME_RE = re.compile(
    r"^(vector|frame|group|rect(angle)?|ellipse|circle|line|polygon|star|"
    r"shape|path|board|text|image|boolean( operation)?|union|subtract|"
    r"intersect|exclude|component|instance)"
    r"(\s*\((stroke|outline)[^)]*\))?"
    r"([ _.-]?\d+)*$",
    re.IGNORECASE,
)

# Figma disambiguates two layers of the same name by adding "_2", "_3" when it
# writes them into the SVG id, so that suffix is not part of the name.
_NAME_SUFFIX = re.compile(r"_\d+$")


def is_generic_name(name: str) -> bool:
    """True when nobody named this: it is whatever Figma called it."""
    return bool(_GENERIC_NAME_RE.match((name or "").strip()))


def name_key(name: str) -> str:
    """The name as it compares: trimmed and without Figma's "_2" suffix."""
    return _NAME_SUFFIX.sub("", (name or "").strip())


def same_layer_name(a: str, b: str) -> bool:
    """The SVG id against a layer name in Figma."""
    if not a or not b:
        return False
    return name_key(a) == name_key(b)
