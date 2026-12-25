"""Document model: the plain-Python tree the parser produces.

Every other module in this package reads or writes these dataclasses.
Nothing here touches XML, bpy, or geometry math — it's just the shape of
the data. See svg_parser/__init__.py for the architecture rule (no bpy
anywhere in this package; build.py is where Blender objects get created).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

Vec = Tuple[float, float]
Color = Tuple[float, float, float]


@dataclass
class Style:
    fill: Optional[Color]          # None = no fill
    fill_opacity: float
    stroke: Optional[Color]        # None = no stroke
    stroke_width: float
    stroke_opacity: float
    opacity: float                 # cumulative group opacity
    fill_gradient: Optional[str]   # gradient id when fill references url(#id)
    # Same, for stroke="url(#id)". Figma writes one whenever a stroke is
    # painted with a gradient; `stroke` still holds the first stop as the
    # flat fallback, so a shape never disappears if the def is broken.
    stroke_gradient: Optional[str] = None
    stroke_linecap: str = "butt"   # SVG stroke-linecap: butt | round | square
    # SVG fill-rule: nonzero (the spec's default) | evenodd. Figma writes it
    # only where it means even-odd, so honouring the attribute reproduces
    # what the design shows instead of guessing per object type.
    fill_rule: str = "nonzero"
    # SVG stroke-dasharray/stroke-dashoffset. Empty tuple = solid (the
    # default). Only applied to stroke-only paths (no fill) — see
    # geometry.dash_subpaths and walker.py.
    stroke_dasharray: Tuple[float, ...] = ()
    stroke_dashoffset: float = 0.0


@dataclass
class Anchor:
    co: Vec
    handle_l: Vec
    handle_r: Vec


@dataclass
class SubPath:
    anchors: List[Anchor]
    closed: bool = False


@dataclass
class PathNode:
    name: str
    subpaths: List[SubPath]
    style: Style
    # True when this path was originally live text that the SENDER outlined
    # before export (Figma "Outline text", Penpot "Flatten Text") — so it
    # arrives here as ordinary vector geometry, indistinguishable from any
    # other shape by the SVG alone. payload.py sets this by matching the
    # path's name against the text-layer names the sender collected from
    # its own node tree before outlining. build.py uses it to give the
    # shape the text bevel/offset treatment even without a live TextNode.
    is_text: bool = False
    # A shape with a fill AND a stroke becomes two objects in Blender: the
    # body and the band of the border. When a container clip splits them
    # apart (payload._apply_container_clip), `subpaths` carries the body,
    # already shrunk by half a pen and clipped, and this carries the band's
    # path, deliberately NOT clipped: a container's clip is there to pass
    # its rounding on, not to eat a border's thickness.
    # None means no split happened and build.py derives both as usual.
    stroke_subpaths: Optional[List[SubPath]] = None
    # Figma outlines a border into a filled band and marks it with an
    # '-inside-' mask (the pattern the parser clips in walker.py). That mask
    # is the file SAYING this shape is a border, so the flag is read from the
    # document, not guessed: a filled band is otherwise indistinguishable
    # from any other shape. build.py uses it to pull the background out from
    # under a border that only covers one side, which is how Figma exports
    # per-side strokes (seen on a card divider).
    is_border_band: bool = False


@dataclass
class TextNode:
    name: str
    lines: List[str]
    pos: Vec                       # baseline of the first line, document space
    font_family: str               # may be a comma-separated fallback list
    font_size: float
    style: Style
    # Tracking in DOCUMENT units, whatever unit the file wrote it in: Figma
    # writes em and Penpot px, and svg_parser/text.py resolves that.
    letter_spacing: float = 0.0
    # Horizontal alignment and the layer box to hang it on. Both come from the
    # SENDER and never from the SVG: Figma does not write text-anchor, it
    # aligns by moving the x of each tspan, and from those x's alone centred
    # and right-aligned are indistinguishable without the font metrics. A
    # plain SVG import leaves these two as they are and lands where it always
    # landed. See ficha 035.
    align: str = "left"            # "left" | "center" | "right"
    box: Optional[Tuple[float, float, float, float]] = None  # x0,y0,x1,y1
    # Distance between the baselines the design wrote, in document units, or
    # None with a single line. Blender lays out at font_size x space_line and
    # that is independent of the font (measured over four faces), so this is
    # what makes a paragraph land at the leading it was set with.
    line_gap: Optional[float] = None


@dataclass
class ImageNode:
    """A raster image placed in the document. Two sources produce these:
    a direct <image> element, or a shape whose fill is
    url(#pattern) where the pattern wraps an <image> (Figma's image fills).
    href is kept as an opaque data-URI string; decoding happens in build.py."""
    name: str
    corners: List[Vec]             # TL, TR, BR, BL in document space (bbox)
    href: str                      # data:image/...;base64,...
    img_width: float               # embedded image pixel size
    img_height: float
    # Visible window of the image in Blender UV space (v up):
    # (u_left, u_right, v_top, v_bottom). Full image = (0, 1, 1, 0).
    # Figma's "Fill" crop lives in the pattern transform; this is it, solved.
    uv_rect: Tuple[float, float, float, float] = (0.0, 1.0, 1.0, 0.0)
    # General crop (Figma's manual reframe with zoom AND rotation): affine
    # matrix mapping objectBoundingBox coords (0..1 across the shape, y down)
    # -> image pixels. It's the INVERSE of the pattern's <use> transform.
    # None = axis-aligned crop, use uv_rect. When set, build.py computes the
    # UV of every vertex through this matrix — exact for any affine reframe.
    uv_transform: Optional[Tuple[float, float, float, float, float, float]] = None
    opacity: float = 1.0
    # Outline of the shape that carried the image fill (the rounded-corner
    # rect, usually). build.py samples it into the plane's real perimeter so
    # corners are actually cut. None/empty = plain rectangle from corners.
    subpaths: Optional[List[SubPath]] = None


@dataclass
class GroupNode:
    name: str
    children: list = field(default_factory=list)
    clip_id: Optional[str] = None  # clipPath id, to silence the warning once baked
    key: Optional[str] = None      # sender node id: identity of a top-level frame
    # Clip shape of this group (frame "clip content"), in document space.
    # Captured whenever the clip is MEANINGFUL (rounded corners, or smaller
    # than the document) — the full-document rect of every plain Figma/Penpot
    # frame is skipped as noise. Build imports it as a hidden contour curve
    # so the Geometry Nodes pipeline (the add-on's node group) can use it as the
    # Clip Object input. Shapes are NOT clipped at import yet.
    clip_subpaths: Optional[List[SubPath]] = None
    # The exported frame's own box (x, y, w, h) in document space, set by
    # payload._apply_container_clip. The build uses it to exempt the frame's
    # OWN paint (fill/stroke, whose outline lands on this box) from the clip:
    # a wrapper never clips its own border (R4), wherever that border sits in
    # the tree — including nested inside the SVG's own <g clip-path>, which is
    # where it leaked before.
    frame_box: Optional[tuple] = None


@dataclass
class GradientStop:
    offset: float
    color: Color
    opacity: float


@dataclass
class Gradient:
    id: str
    kind: str                      # 'linear' | 'radial'
    stops: List[GradientStop]
    coords: Dict[str, float]       # x1,y1,x2,y2 or cx,cy,r (userSpaceOnUse)
    transform: Optional[tuple]     # gradientTransform matrix, if any


@dataclass
class Document:
    name: str
    width: float
    height: float
    children: list
    gradients: Dict[str, Gradient]
    warnings: List[str] = field(default_factory=list)
    # Stable identity of the pushed/imported content (Figma node ids, file
    # path...). Replace-on-reimport matches on this, not on the visible name.
    key: Optional[str] = None
    # Figma color styles: hex "RRGGBB" -> style name. Materials take the
    # style's name (one material per style, forever) instead of the raw hex.
    styles: Dict[str, str] = field(default_factory=dict)
