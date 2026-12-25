"""Scene builders: parsed Document -> Blender objects.

ARCHITECTURE RULE: everything that touches bpy lives under this package
(see the architecture rule in svg_parser/__init__.py — the parser never
does). build_document() is the public entry point every sender calls.

The former single build.py (1600+ lines) is split by topic, each piece
composed as a mixin onto _Builder (see build.structure) because the
methods share a lot of state — the document, settings, scale, running
stats, object/collection bookkeeping — that doesn't cleanly separate by
topic the way the SVG parser's pure functions did:

    geometry  — apply_geometry(): the ONE place that decides how a curve
                gets its volume (native extrude/bevel or Geometry Nodes)
    gn        — the Geometry Nodes asset and modifier plumbing
    materials — solid + gradient node materials
    naming    — semantic naming and 2D footprints (for z-stacking)
    curves    — plain curve objects, stroke sweep profiles, per-object GN
    images    — raster image planes with real (cut) outlines
    text      — font matching/loading and live-text objects
    structure — the orchestrator: _Builder, coordinate mapping, z-stacking,
                collection/null bookkeeping, replace-on-reimport lifecycle

This re-exports the public surface so callers keep using the package
exactly as they used the flat module: `from .core import build` and
`build.build_document(...)` / `build.load_font(...)` / `build.font_matcher`
all still work unchanged.
"""

from .. import font_matcher
from .geometry import apply_geometry, granted_bevel
from .materials import _srgb_to_linear
from .structure import BuildStats, build_document, port_z_reach
from .text import load_font

__all__ = [
    "BuildStats",
    "_srgb_to_linear",  # kept accessible as build._srgb_to_linear: tests use it directly
    "apply_geometry",
    "build_document",
    "granted_bevel",
    "port_z_reach",
    "font_matcher",
    "load_font",
]
