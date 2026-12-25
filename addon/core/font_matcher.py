# Font matching: find the actual font file for the font name an SVG declares.
#
# ARCHITECTURE RULE: no bpy here (same as svg_parser.py) — testable anywhere.
#
# This is what every live text goes through, whichever sender it came from,
# and it is what sits behind the panel's 'Fix Missing Fonts' button.
# `font-family` arrives either as a plain family ('Inter', what Figma
# writes) or as a PostScript-ish name like 'Futura-Bold' or
# 'HelveticaNeue-CondensedBlack'. Filenames rarely match either, so
# we read the OpenType 'name' table of every font on the system and index the
# real internal names: PostScript name, full name, and family + subfamily.
# Adobe Fonts activated through Creative Cloud live in a hidden CoreSync
# folder with numeric filenames and no extension — we sniff file magic instead
# of trusting extensions, so those match too.

from __future__ import annotations

import os
import re
import struct
import sys
from typing import Dict, List, Optional, Tuple

# Display name of the "ai2b.match_fonts" operator/button. Every message that
# tells the user to press it — operator_import.py, listener.py, and
# build/text.py — reads this one constant, so a rename can't leave any of
# them out of sync (it happened once, three files, three different names).
MATCH_FONTS_LABEL = "Fix Missing Fonts"

_SFNT_MAGICS = (b"\x00\x01\x00\x00", b"OTTO", b"true", b"ttcf")

# name table IDs we care about
_ID_FAMILY = 1
_ID_SUBFAMILY = 2
_ID_FULL = 4
_ID_POSTSCRIPT = 6
_ID_TYPO_FAMILY = 16
_ID_TYPO_SUBFAMILY = 17


def _normalize(name: str) -> str:
    """'Futura PT Bold' / 'FuturaPT-Bold' / 'futurapt_bold' -> 'futuraptbold'"""
    return re.sub(r"[^a-z0-9]", "", (name or "").lower())


# ---------------------------------------------------------------------------
# 'name' table parsing
# ---------------------------------------------------------------------------


def _read_names_at(f, base: int) -> Dict[int, str]:
    """Read the name table of the sfnt font starting at file offset `base`."""
    f.seek(base)
    header = f.read(12)
    if len(header) < 12:
        return {}
    num_tables = struct.unpack(">H", header[4:6])[0]
    f.seek(base + 12)
    directory = f.read(num_tables * 16)

    name_off = name_len = None
    for i in range(num_tables):
        tag, _, off, length = struct.unpack(">4sIII", directory[i * 16 : i * 16 + 16])
        if tag == b"name":
            name_off, name_len = off, length
            break
    if name_off is None:
        return {}

    f.seek(name_off)
    data = f.read(name_len)
    if len(data) < 6:
        return {}
    _, count, string_off = struct.unpack(">HHH", data[:6])

    names: Dict[int, Tuple[int, str]] = {}  # name_id -> (priority, value)
    for i in range(count):
        rec = data[6 + i * 12 : 6 + i * 12 + 12]
        if len(rec) < 12:
            break
        plat, enc, lang, name_id, length, off = struct.unpack(">HHHHHH", rec)
        if name_id not in (
            _ID_FAMILY, _ID_SUBFAMILY, _ID_FULL, _ID_POSTSCRIPT,
            _ID_TYPO_FAMILY, _ID_TYPO_SUBFAMILY,
        ):
            continue
        raw = data[string_off + off : string_off + off + length]
        if not raw:
            continue
        try:
            if plat == 3:  # Windows: UTF-16BE
                value = raw.decode("utf-16-be", "ignore")
                priority = 2 if lang == 0x409 else 1
            elif plat == 0:  # Unicode
                value = raw.decode("utf-16-be", "ignore")
                priority = 1
            else:  # Mac roman-ish
                value = raw.decode("mac_roman", "ignore")
                priority = 0
        except Exception:
            continue
        value = value.strip("\x00").strip()
        if value and (name_id not in names or names[name_id][0] < priority):
            names[name_id] = (priority, value)
    return {k: v[1] for k, v in names.items()}


def read_font_names(path: str) -> List[Dict[int, str]]:
    """All name tables in a font file (TTC files contain several fonts)."""
    try:
        with open(path, "rb") as f:
            magic = f.read(4)
            if magic not in _SFNT_MAGICS:
                return []
            if magic == b"ttcf":
                f.seek(8)
                (num_fonts,) = struct.unpack(">I", f.read(4))
                num_fonts = min(num_fonts, 64)  # sanity
                offsets = struct.unpack(f">{num_fonts}I", f.read(4 * num_fonts))
                return [n for off in offsets if (n := _read_names_at(f, off))]
            return [n for n in [_read_names_at(f, 0)] if n]
    except (OSError, struct.error):
        return []


# ---------------------------------------------------------------------------
# System font locations
# ---------------------------------------------------------------------------


def font_dirs() -> List[str]:
    home = os.path.expanduser("~")
    if sys.platform == "darwin":
        dirs = [
            "/System/Library/Fonts",
            "/System/Library/Fonts/Supplemental",
            "/Library/Fonts",
            os.path.join(home, "Library/Fonts"),
            # Adobe Fonts (Creative Cloud) — hidden, extension-less files
            os.path.join(home, "Library/Application Support/Adobe/CoreSync/plugins/livetype/.r"),
        ]
    elif sys.platform.startswith("win"):
        windir = os.environ.get("WINDIR", r"C:\Windows")
        dirs = [
            os.path.join(windir, "Fonts"),
            os.path.join(home, r"AppData\Local\Microsoft\Windows\Fonts"),
            os.path.join(home, r"AppData\Roaming\Adobe\CoreSync\plugins\livetype\r"),
        ]
    else:
        dirs = [
            "/usr/share/fonts",
            "/usr/local/share/fonts",
            os.path.join(home, ".fonts"),
            os.path.join(home, ".local/share/fonts"),
        ]
    return [d for d in dirs if os.path.isdir(d)]


# ---------------------------------------------------------------------------
# Index
# ---------------------------------------------------------------------------

_index: Optional[Dict[str, str]] = None


def _score(path: str) -> int:
    """Prefer standalone ttf/otf over collections (Blender loads face 0 of a
    ttc, which may be the wrong face)."""
    ext = os.path.splitext(path)[1].lower()
    return {".otf": 3, ".ttf": 3, "": 2, ".ttc": 1}.get(ext, 2)


def build_index(dirs: Optional[List[str]] = None) -> Dict[str, str]:
    index: Dict[str, str] = {}
    scores: Dict[str, int] = {}

    def add(key: str, path: str):
        key = _normalize(key)
        if not key:
            return
        s = _score(path)
        if key not in index or s > scores[key]:
            index[key] = path
            scores[key] = s

    for d in dirs if dirs is not None else font_dirs():
        for root, _dirs, files in os.walk(d):
            for fn in files:
                path = os.path.join(root, fn)
                for names in read_font_names(path):
                    ps = names.get(_ID_POSTSCRIPT)
                    full = names.get(_ID_FULL)
                    fam = names.get(_ID_TYPO_FAMILY) or names.get(_ID_FAMILY)
                    sub = names.get(_ID_TYPO_SUBFAMILY) or names.get(_ID_SUBFAMILY)
                    if ps:
                        add(ps, path)
                    if full:
                        add(full, path)
                    if fam:
                        add(f"{fam} {sub}" if sub else fam, path)
                        if sub and sub.lower() == "regular":
                            add(fam, path)
    return index


def get_index(refresh: bool = False) -> Dict[str, str]:
    global _index
    if _index is None or refresh:
        _index = build_index()
    return _index


_GENERIC = {"serif", "sansserif", "monospace", "cursive", "fantasy", "system"}

# Known renames. Penpot's bundled default font is "Source Sans Pro", which
# Adobe renamed to "Source Sans 3" years ago — whoever installs it today gets
# the new name, and the old one in the SVG would never match.
_ALIASES = {
    "sourcesanspro": ("sourcesans3", "sourcesansvariable", "sourcesans"),
    "sourcecodepro": ("sourcecode3", "sourcecodevariable"),
    "sourceserifpro": ("sourceserif4", "sourceserifvariable"),
}


def _lookup(key: str, index: Dict[str, str]) -> Optional[str]:
    if key in index:
        return index[key]
    # 'FuturaPT-Book' sometimes indexes as 'futuraptbook' vs 'futuraptbookregular'
    candidates = [k for k in index if k.startswith(key) or key.startswith(k)]
    if candidates:
        # shortest difference wins: closest name
        best = min(candidates, key=lambda k: abs(len(k) - len(key)))
        return index[best]
    return None


def match(family: str, refresh: bool = False) -> Optional[str]:
    """Font family string from SVG -> font file path, or None."""
    wanted = (family or "").split(",")[0].strip().strip("'\"")
    key = _normalize(wanted)
    if not key or key in _GENERIC:
        return None
    index = get_index(refresh)

    found = _lookup(key, index)
    if found:
        return found
    for alias in _ALIASES.get(key, ()):
        found = _lookup(alias, index)
        if found:
            return found
    return None
