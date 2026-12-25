"""Materials: solid colors (with semantic Spanish names or Figma style
names), and real gradient node materials. Everything that creates a
bpy.types.Material lives here.

_MaterialsMixin is composed into _Builder (see build.structure) — its two
methods need the builder's document, scale, tp() coordinate mapper, and
material/gradient caches, which is why they're methods rather than free
functions. The free functions below them (_srgb_to_linear onward) don't
need any of that and stay standalone.
"""

from __future__ import annotations

import math
from typing import Dict, NamedTuple, Optional, Tuple

import bpy

from ..svg_parser import Document, Style, mat_apply
from .. import color_names


def _srgb_to_linear(c: float) -> float:
    """SVG/Figma colors are sRGB; Blender node colors are linear. Without this
    conversion the hex shown in Blender's picker wouldn't match the design."""
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _set_transparency(mat):
    """Alpha-capable material setup that renders correctly in EVERY engine.
    Blended mode in EEVEE doesn't sort faces of solid geometry (you see
    through the front face into the interior); Hashed/Dithered resolves
    depth per-sample: opaque stays opaque, PNG holes stay holes."""
    try:
        mat.blend_method = 'HASHED'          # EEVEE legacy
    except (AttributeError, TypeError):
        pass
    try:
        mat.surface_render_method = 'DITHERED'  # EEVEE Next (4.2+)
    except (AttributeError, TypeError):
        pass
    try:
        mat.show_transparent_back = False
    except AttributeError:
        pass


def mark_ours(mat, identity: Optional[str] = None) -> None:
    """Tag a material this addon creates. Duplicating it in Blender copies the
    tags, so the name goes in one of them: a copy has another."""
    mat["ai2b"] = True
    mat["ai2b_name"] = mat.name
    if identity is not None:
        mat["ai2b_identity"] = identity


def _unique_named_material(name: str, identity: str):
    """Find-or-create a material named `name`, but never silently hand back
    one that represents a DIFFERENT color under the same name. Figma style
    names are unambiguous by construction, but two distinct colors can land
    on the same semantic bucket ("Azul eléctrico" twice); when that happens
    we disambiguate with "(2)", "(3)"... rather than falling back to the
    hex, which would defeat the point of naming by semantics. `identity` is an
    opaque string (hex+alpha) stashed in a custom prop to tell them apart."""
    candidate = name
    n = 2
    while True:
        existing = bpy.data.materials.get(candidate)
        if existing is None:
            return candidate, None
        if existing.get("ai2b_identity") == identity:
            return candidate, existing
        candidate = f"{name} ({n})"
        n += 1


def _material_for(color: Tuple[float, float, float], alpha: float,
                  cache: Dict, stats, label: Optional[str] = None):
    key = (label, round(color[0], 4), round(color[1], 4), round(color[2], 4),
           round(alpha, 3))
    if key in cache:
        return cache[key]

    # Figma style name when the color belongs to one (one material per style,
    # reused forever); otherwise a recognizable Spanish color name ("Azul
    # eléctrico") instead of a raw hex — approximate by design, see
    # color_names.py. Never used to look colors back up: identity for reuse
    # is the hex+alpha stashed below, so renaming/collisions stay correct.
    hexcode = "%02X%02X%02X" % tuple(round(c * 255) for c in color)
    name = label or color_names.semantic_name(color)
    if alpha < 1.0:
        name += " %d%%" % round(alpha * 100)
    identity = f"{hexcode}@{round(alpha, 3)}"

    linear = tuple(_srgb_to_linear(c) for c in color)
    final_name, mat = _unique_named_material(name, identity)
    if mat is None:
        mat = bpy.data.materials.new(final_name)
        mark_ours(mat, identity)
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        if bsdf:
            bsdf.inputs["Base Color"].default_value = (*linear, 1.0)
            if alpha < 1.0 and "Alpha" in bsdf.inputs:
                bsdf.inputs["Alpha"].default_value = alpha
        mat.diffuse_color = (*linear, alpha)
        if alpha < 1.0:
            _set_transparency(mat)
        stats.materials += 1
    cache[key] = mat
    return mat


def _ellipse_axes(a: float, b: float, c: float, d: float):
    """Axes of the ellipse the 2x2 matrix [[a,b],[c,d]] maps the unit circle
    onto: (angle of the major axis, major semi-axis, minor semi-axis).

    A radial gradient's circle stops being a circle once the box map scales
    X and Y differently, and if the gradient was rotated its two axes stop
    being perpendicular to each other as well. Blender's Mapping node can
    only say "rotate, then scale each axis", so the real axes have to be
    recovered first — which is the singular value decomposition, worked out
    here by hand for the 2x2 case."""
    e = a * a + c * c
    f = a * b + c * d
    g = b * b + d * d
    tr, det = e + g, e * g - f * f
    disc = math.sqrt(max(tr * tr / 4.0 - det, 0.0))
    l1, l2 = tr / 2.0 + disc, tr / 2.0 - disc
    s1, s2 = math.sqrt(max(l1, 0.0)), math.sqrt(max(l2, 0.0))
    if abs(f) > 1e-15:
        vx, vy = f, l1 - e
    elif e >= g:
        vx, vy = 1.0, 0.0
    else:
        vx, vy = 0.0, 1.0
    n = math.hypot(vx, vy) or 1.0
    vx, vy = vx / n, vy / n
    if s1 > 1e-15:
        ux, uy = (a * vx + b * vy) / s1, (c * vx + d * vy) / s1
    else:
        ux, uy = 1.0, 0.0
    return math.atan2(uy, ux), s1, s2


def _style_material(style: Style, doc: Document, cache, stats, warnings) -> Optional:
    if style.fill is not None or style.fill_gradient:
        color = style.fill or (0.5, 0.5, 0.5)
        alpha = style.fill_opacity * style.opacity
        if style.fill_gradient:
            # Only reached when the gradient material couldn't be built:
            # live text (no box to normalize against), or an empty/degenerate
            # <defs>. Outlined text arrives as curves and gets the real one.
            warnings.append(
                f"Gradient '{style.fill_gradient}' imported as a solid fallback "
                "color (live text, or an empty gradient definition)."
            )
    elif style.stroke is not None:
        color = style.stroke
        alpha = style.stroke_opacity * style.opacity
    else:
        return None
    hexcode = "%02X%02X%02X" % tuple(round(ch * 255) for ch in color)
    label = (getattr(doc, "styles", None) or {}).get(hexcode)
    return _material_for(color, alpha, cache, stats, label=label)


class _BoxMap:
    """The shape's own bounding box as a coordinate system: a gradient
    coordinate in document units goes in, 0..1 inside that box comes out.

    This is what makes ONE material serve every layer carrying the same
    gradient. The SVG id can never be the identity: Figma emits a separate
    <defs> per layer with the coordinates baked to that layer (measured
    directly — the same design-system gradient on an 80x78 and an 80x208 rect
    exports as y2=78 and y2=208). Normalized against each shape's box both
    read (0.5, 0) -> (0.5, 1), so they dedupe."""

    def __init__(self, grad, box):
        self.x0, self.y0, self.x1, self.y1 = box
        self.w = self.x1 - self.x0
        self.h = self.y1 - self.y0
        self.transform = grad.transform

    @property
    def degenerate(self) -> bool:
        return self.w <= 1e-12 or self.h <= 1e-12

    def placed(self, x: float, y: float):
        """A gradient coordinate in document space (gradientTransform
        applied, nothing else)."""
        return mat_apply(self.transform, (x, y)) if self.transform else (x, y)

    def to_box(self, p):
        """A document point as 0..1 inside the shape's box. Y flips because
        SVG grows downwards and Generated doesn't."""
        return ((p[0] - self.x0) / self.w, (self.y1 - p[1]) / self.h)

    def both(self, x: float, y: float):
        """placed() then to_box(), the pair the radial branch always wants."""
        return self.to_box(self.placed(x, y))


class _Placement(NamedTuple):
    """What the Mapping and Gradient texture nodes need, already expressed
    against the shape's box. `flip` says the ramp has to be mirrored: see
    _ramp_data."""

    location: Tuple[float, float, float]
    rotation: Tuple[float, float, float]
    scale: Tuple[float, float, float]
    gradient_type: str
    flip: bool


def _linear_placement(c, bmap: _BoxMap) -> Optional[_Placement]:
    """<linearGradient> -> placement, or None if it degenerates (no
    coordinates, or both stops on the same point)."""
    if not all(k in c for k in ("x1", "y1", "x2", "y2")):
        return None
    p1 = bmap.placed(c["x1"], c["y1"])
    p2 = bmap.placed(c["x2"], c["y2"])
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    dd = dx * dx + dy * dy
    if dd < 1e-18:
        return None
    # The box map scales X and Y by DIFFERENT factors, and a linear
    # gradient's level lines don't stay perpendicular to a direction
    # scaled that way: a direction transforms by the inverse
    # transpose, not by the map itself. Multiplying instead of
    # dividing turned the -8.8 degree gradient Figma exports on
    # a real line into a 57 degree one ("Trazo - Gradient - Lineal 1").
    # An axis-aligned gradient came out right either way, which is
    # why only the rotated ones looked wrong.
    gx, gy = dx * bmap.w, -dy * bmap.h
    glen = math.hypot(gx, gy)
    if glen < 1e-18:
        return None
    a = bmap.to_box(p1)
    step = dd / glen  # so the far stop lands exactly at 1
    return _Placement(
        location=(a[0], a[1], 0.0),
        rotation=(0.0, 0.0, math.atan2(gy, gx)),
        scale=(step, step, 1.0),
        gradient_type='LINEAR',
        flip=False,
    )


def _radial_placement(c, bmap: _BoxMap) -> Optional[_Placement]:
    """<radialGradient> -> placement, or None if the ellipse collapses.

    A Figma radial is an ELLIPSE fitted to the layer: it writes cx=0 cy=0 r=1
    and puts everything in gradientTransform, with a non-uniform scale
    (scale(104 40) on an 80x208 rect). Taking the centre and BOTH axis
    endpoints through the transform keeps that ellipse. A plain cx/cy/r
    radial with no transform lands here as a circle."""
    r = c.get("r", 1.0) or 1.0
    cx, cy = c.get("cx", 0.0), c.get("cy", 0.0)
    center = bmap.both(cx, cy)
    ax = bmap.both(cx + r, cy)
    ay = bmap.both(cx, cy + r)
    # Columns of the matrix that maps the unit circle onto the
    # gradient's level-1 ellipse, already inside the box. Its axes
    # are only perpendicular by luck, so they come out of the SVD.
    m11, m21 = ax[0] - center[0], ax[1] - center[1]
    m12, m22 = ay[0] - center[0], ay[1] - center[1]
    angle, r1, r2 = _ellipse_axes(m11, m12, m21, m22)
    if r1 < 1e-12 or r2 < 1e-12:
        return None
    return _Placement(
        location=(center[0], center[1], 0.0),
        rotation=(0.0, 0.0, angle),
        scale=(r1, r2, 1.0),
        # SPHERICAL is 1 at the center and 0 at the radius: stop
        # positions get mirrored instead of adding an invert node
        gradient_type='SPHERICAL',
        flip=True,
    )


def _gradient_placement(grad, box) -> Optional[_Placement]:
    """Where the gradient sits inside the shape's box, whatever its kind."""
    bmap = _BoxMap(grad, box)
    if bmap.degenerate:
        return None
    if grad.kind == "linear":
        return _linear_placement(grad.coords, bmap)
    return _radial_placement(grad.coords, bmap)


def _ramp_data(stops, flip: bool):
    """The stops as (position, linear RGBA), mirrored when the placement asked
    for it — which is how SPHERICAL avoids an extra invert node."""
    data = []
    for s in stops:
        pos = 1.0 - s.offset if flip else s.offset
        linear = tuple(_srgb_to_linear(ch) for ch in s.color)
        data.append((min(max(pos, 0.0), 1.0), (*linear, s.opacity)))
    if flip:
        data.reverse()
    return data


def _write_ramp(ramp_node, data):
    """A fresh ColorRamp starts with two elements: grow or shrink it to the
    number of stops before writing, never fewer than one."""
    elements = ramp_node.color_ramp.elements
    while len(elements) > len(data) and len(elements) > 1:
        elements.remove(elements[-1])
    while len(elements) < len(data):
        elements.new(0.0)
    for el, (pos, color) in zip(elements, data):
        el.position = pos
        el.color = color


def _gradient_signature(grad, place: _Placement, stops, alpha: float):
    """What makes two gradients the same material. Everything rounded, because
    two layers that agree to four decimals paint the same picture."""
    return (
        grad.kind,
        tuple(round(v, 4) for v in place.location[:2]),
        round(place.rotation[2], 4),
        tuple(round(v, 4) for v in place.scale[:2]),
        tuple((round(s.offset, 4), tuple(round(ch, 4) for ch in s.color),
               round(s.opacity, 4)) for s in stops),
        round(alpha, 3),
    )


def _gradient_name(stops, alpha: float) -> str:
    """Named like the solid materials — what it looks like, not the sender's
    "paint0_linear_11_41" — behind a "Gradient - " prefix so they group
    together in the material list. Same " - " separator the frame paints use."""
    name = "Gradient - %s a %s" % (color_names.semantic_name(stops[0].color),
                                   color_names.semantic_name(stops[-1].color))
    if alpha < 1.0:
        name += " %d%%" % round(alpha * 100)
    return name


def _build_gradient_nodes(mat, place: _Placement, data, stops, alpha: float):
    """The node graph: Generated coordinates flattened in Z, mapped into the
    shape's box, read by a Gradient texture and colored by the ramp.

    Reading Texture Coordinate -> Generated (0..1 across the object's own box)
    is what keeps the material reusable: it stores nothing per-object and
    follows the object wherever it's moved. Measured in Blender 5.2: identical
    through the GN group and on a native curve (the native one needs its
    texspace set, see curves.py)."""
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    bsdf = nodes.get("Principled BSDF")

    coord = nodes.new("ShaderNodeTexCoord")
    coord.location = (-1180, 260)
    # Generated runs 0..1 through the EXTRUSION as well, and SPHERICAL
    # measures a 3D distance, so without flattening Z the gradient would
    # drift through the thickness of the object.
    sep = nodes.new("ShaderNodeSeparateXYZ")
    sep.location = (-1000, 260)
    comb = nodes.new("ShaderNodeCombineXYZ")
    comb.location = (-840, 260)
    mapping = nodes.new("ShaderNodeMapping")
    mapping.location = (-660, 260)
    mapping.vector_type = 'TEXTURE'  # inverse map: box space -> 0..1
    mapping.inputs["Location"].default_value = place.location
    mapping.inputs["Rotation"].default_value = place.rotation
    mapping.inputs["Scale"].default_value = place.scale
    tex = nodes.new("ShaderNodeTexGradient")
    tex.location = (-460, 260)
    tex.gradient_type = place.gradient_type
    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.location = (-280, 260)
    translucent_stops = any(s.opacity < 1.0 for s in stops)
    if translucent_stops and alpha < 1.0:
        # The ramp drives the Alpha input below, so the layer's own opacity
        # has nowhere else to go: it multiplies each stop's.
        data = [(pos, (*rgba[:3], rgba[3] * alpha)) for pos, rgba in data]
    _write_ramp(ramp, data)

    links.new(coord.outputs["Generated"], sep.inputs["Vector"])
    links.new(sep.outputs["X"], comb.inputs["X"])
    links.new(sep.outputs["Y"], comb.inputs["Y"])
    links.new(comb.outputs["Vector"], mapping.inputs["Vector"])
    links.new(mapping.outputs["Vector"], tex.inputs["Vector"])
    links.new(tex.outputs["Fac"], ramp.inputs["Fac"])
    if bsdf:
        links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
        if translucent_stops:
            links.new(ramp.outputs["Alpha"], bsdf.inputs["Alpha"])
        elif alpha < 1.0 and "Alpha" in bsdf.inputs:
            bsdf.inputs["Alpha"].default_value = alpha
        if alpha < 1.0 or translucent_stops:
            _set_transparency(mat)


class _MaterialsMixin:
    """Composed into _Builder. Expects self.doc, self.scale, self.tp(),
    self.mat_cache, self.grad_cache and self.stats from the base class."""

    def _material_for_style(self, style: Style, box=None):
        """Gradient node material when the style references a real gradient;
        solid color otherwise (with solid fallback if the gradient is broken).

        `box` is the shape's own bounding box in DOCUMENT units, which is
        what the gradient gets expressed against. Without it there's nothing
        to normalize by, so the gradient falls back to a flat colour."""
        grad_id = style.fill_gradient
        if grad_id is None and style.fill is None:
            # A stroke painted with a gradient: the companion band object
            # carries no fill, so its gradient is the stroke's.
            grad_id = getattr(style, "stroke_gradient", None)
        if grad_id and box and grad_id in self.doc.gradients:
            mat = self._gradient_material(grad_id, style, box)
            if mat:
                return mat
        return _style_material(
            style, self.doc, self.mat_cache, self.stats, self.stats.warnings
        )

    def _gradient_material(self, grad_id: str, style: Style, box):
        """SVG gradient -> a material expressed against the shape's own box,
        so ONE material serves every layer carrying the same gradient.

        Three questions, one helper each: WHERE it sits (`_gradient_placement`,
        against `_BoxMap`), WHAT it is (`_gradient_signature`, which is also
        the reuse key) and HOW it is wired (`_build_gradient_nodes`). What is
        left here is the cache and the material datablock."""
        grad = self.doc.gradients.get(grad_id)
        if not grad or not grad.stops:
            return None
        place = _gradient_placement(grad, box)
        if place is None:
            return None
        stops = grad.stops  # sorted by offset in the parser

        # A gradient painted on a stroke reaches here through the companion
        # band object, which has no fill of its own.
        if style.fill is None and getattr(style, "stroke_gradient", None) == grad_id:
            alpha = style.stroke_opacity * style.opacity
        else:
            alpha = style.fill_opacity * style.opacity

        sig = _gradient_signature(grad, place, stops, alpha)
        if sig in self.grad_cache:
            return self.grad_cache[sig]

        identity = "grad:%r" % (sig,)
        final_name, existing = _unique_named_material(
            _gradient_name(stops, alpha), identity
        )
        if existing is not None:
            self.grad_cache[sig] = existing
            return existing

        mat = bpy.data.materials.new(final_name)
        mark_ours(mat, identity)
        mat.use_nodes = True
        _build_gradient_nodes(mat, place, _ramp_data(stops, place.flip),
                              stops, alpha)

        first = stops[0].color
        mat.diffuse_color = (*(_srgb_to_linear(ch) for ch in first), 1.0)
        self.stats.materials += 1
        self.grad_cache[sig] = mat
        return mat
