"""Small, dependency-free helpers shared by every other module in this
package: pulling numbers out of attribute strings, stripping XML
namespaces, and reading a node's name."""

from __future__ import annotations

import re
from typing import List

_NUM_RE = re.compile(r"[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?")


def _floats(s: str) -> List[float]:
    return [float(m) for m in _NUM_RE.findall(s or "")]


def _local(tag: str) -> str:
    """Strip XML namespace: '{http://...}path' -> 'path'."""
    return tag.rsplit("}", 1)[-1]


def _repair_double_encoding(s: str) -> str:
    """Undo UTF-8 text that was encoded a second time as UTF-8.

    Figma's SVG export does this to the layer name it writes into the id:
    Multi-line text layers come through with the U+2028 line separator
    turned into its three UTF-8 bytes read as separate latin-1 characters.
    Any name with accents lands the same way, so the outliner
    shows 'Botón' as 'BotÃ³n'.

    The repair is the exact inverse, and the two decodes are their own
    guard: a name that is already correct either has no character above
    ASCII, or fails to fit in latin-1, or produces invalid UTF-8. In all
    three cases it comes back untouched — including a name that was already
    repaired, so running this twice is harmless."""
    if not s or all(ord(c) < 0x80 for c in s):
        return s
    try:
        return s.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return s


def _node_name(el, default: str) -> str:
    # data-name wins when a tool writes both: it is the layer name as typed,
    # while id has to be a valid XML name. Neither Figma nor Penpot writes
    # data-name, so in practice the id is the name.
    name = el.get("data-name") or el.get("id") or ""
    return _repair_double_encoding(name.strip()) or default
