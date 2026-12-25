"""SVG parser tuned for Figma and Penpot exports.

ARCHITECTURE RULE: nothing under this package imports bpy. It parses SVG
text into a plain-Python document model (svg_parser.model) and returns it
from parse_svg(). Everything Blender-specific lives in build.py. This keeps
the parser testable with any Python 3 (see tests/test_parser.py).

Handles the things Blender's native SVG importer gets wrong or ignores:
- Layer structure: top-level groups become collections, keeping their names
- Internal CSS classes (<style> + class="…"), which plain SVG allows
- Editable text (<text>/<tspan>) with font family, size and baseline
- Gradients (linear/radial), stored for node materials; solid fallback color
- Full path grammar including arcs, converted to cubic beziers
- Image fills (Figma's pattern+use+image) and direct <image> elements
- Container clips: the clip shape is captured (svg_parser.clipping) and
  applied downstream in build.py as a non-destructive Boolean modifier
  (0.39.0), not baked into the geometry here

This __init__ re-exports the module's public surface so callers keep using
it exactly as a flat module: `from .svg_parser import Document, parse_svg`
and `svg_parser.parse_svg(...)` both work unchanged — this split is an
internal reorganization (0.28.x refactor), not an API change. The
submodules are layered so each only depends on the ones before it:

    model -> xmlutil -> geometry -> style -> gradients / images / text /
    clipping -> walker (parse_svg, the entry point)
"""

from .model import (
    Anchor,
    Color,
    Document,
    Gradient,
    GradientStop,
    GroupNode,
    ImageNode,
    PathNode,
    Style,
    SubPath,
    TextNode,
    Vec,
)
from .geometry import (
    IDENTITY, as_rounded_rect, clip_rounded_rects, clip_subpaths_exact,
    dash_subpaths,
    extend_stroke_caps,
    glyph_groups,
    inset_subpaths, inset_subpaths_edges, mat_apply, mat_inverse, mat_mul,
    offset_subpaths,
    parse_path_d, parse_transform, rect_inside_subpaths, ring_subpaths,
    paints_nothing, subpath_outside_clip, subpaths_inside_clip,
    subpaths_signature,
    rounded_rect_subpaths, stroke_ribbon_bbox,
)
from .style import parse_color, parse_css
from .walker import parse_svg

__all__ = [
    "Anchor",
    "as_rounded_rect",
    "clip_rounded_rects",
    "clip_subpaths_exact",
    "Color",
    "dash_subpaths",
    "Document",
    "extend_stroke_caps",
    "Gradient",
    "GradientStop",
    "GroupNode",
    "IDENTITY",
    "ImageNode",
    "glyph_groups",
    "inset_subpaths",
    "inset_subpaths_edges",
    "PathNode",
    "Style",
    "SubPath",
    "TextNode",
    "Vec",
    "mat_apply",
    "mat_inverse",
    "mat_mul",
    "offset_subpaths",
    "rect_inside_subpaths",
    "ring_subpaths",
    "stroke_ribbon_bbox",
    "paints_nothing",
    "subpath_outside_clip",
    "subpaths_inside_clip",
    "subpaths_signature",
    "parse_color",
    "parse_css",
    "parse_path_d",
    "parse_svg",
    "parse_transform",
    "rounded_rect_subpaths",
]
