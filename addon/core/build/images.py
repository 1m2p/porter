"""Raster images: base64 data URI -> packed bpy.Image, a mesh plane whose
perimeter is the real (possibly rounded-corner) shape outline rather than
a plain rectangle, and the edge/extrude treatment (Solidify + Bevel
modifiers) that gives an image plane the same volume language as curves.
"""

from __future__ import annotations

import base64
import os
import re
import tempfile
from dataclasses import replace as dc_replace

import bpy

from ..svg_parser import (
    Anchor, SubPath, inset_subpaths_edges, mat_apply,
)
from .geometry import (  # images keep a proportional cap of their own
    _BEVEL_CAP_SHAPE, _DEPTH_SAFETY, note_granted_bevel,
)

# Samples per curved segment of an image's outline. Generous on purpose and no
# longer tied to the panel (0.60.0): unlike a curve, this perimeter is BAKED
# into an n-gon at import, so it can't be refined afterwards.
_IMAGE_OUTLINE_SAMPLES = 24
from .materials import _set_transparency, mark_ours


def _image_doc_bbox(node):
    """The image's outline in document space, before any shrink."""
    pts = [a.co for sp in (node.subpaths or []) for a in sp.anchors]
    pts = pts or list(node.corners or [])
    if not pts:
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return (min(xs), min(ys), max(xs), max(ys))


def _corner_subpaths(corners):
    """The image's four corners as a closed subpath, for when the shape came
    in as a plain rectangle and there's no outline to work from."""
    return [SubPath(
        anchors=[Anchor(co=p, handle_l=p, handle_r=p) for p in corners],
        closed=True,
    )]


def _inset_node(node, inset):
    """The node with its OUTLINE pulled in by `inset`, or the node untouched.

    A full-bleed image inside a bordered frame has to stop where the border
    starts, like any other background. Only the outline moves: `node.corners`
    stays put, and since that box is what maps the UVs, the picture keeps its
    scale and gets cropped by the border instead of squashed into the smaller
    plane."""
    if isinstance(inset, (int, float)):
        inset = (float(inset),) * 4
    if not any(e > 0.0 for e in inset):
        return node
    subs = node.subpaths or _corner_subpaths(node.corners)
    return dc_replace(node, subpaths=inset_subpaths_edges(subs, inset))


def _image_uvs(node, outline):
    """Where each vertex of the outline reads the picture — Figma's reframe,
    reproduced. Two routes, and the general one is exact for any affine crop."""
    tl, tr, bl = node.corners[0], node.corners[1], node.corners[3]
    x0, y0 = tl
    w = max(tr[0] - tl[0], 1e-9)
    h = max(bl[1] - tl[1], 1e-9)
    if node.uv_transform:
        # General crop (Figma reframe with zoom AND rotation): map each
        # vertex's bbox position through the inverted pattern transform
        # -> image pixels -> UV. Exact for any affine reframe; the
        # texture's EXTEND mode clamps the sub-pixel excess at the edges.
        iw = max(node.img_width, 1e-9)
        ih = max(node.img_height, 1e-9)
        uvs = []
        for p in outline:
            bx = (p[0] - x0) / w
            by = (p[1] - y0) / h
            px, py = mat_apply(node.uv_transform, (bx, by))
            uvs.append((px / iw, 1.0 - py / ih))  # SVG y-down -> UV v-up
        return uvs
    # Axis-aligned crop: doc-space position inside the bbox -> uv_rect
    u_left, u_right, v_top, v_bottom = node.uv_rect
    return [
        (
            u_left + (p[0] - x0) / w * (u_right - u_left),
            v_top + (p[1] - y0) / h * (v_bottom - v_top),
        )
        for p in outline
    ]


class _ImagesMixin:
    """Composed into _Builder. See build.curves/build.materials for the
    same pattern: methods here assume self.settings, self.scale, self.tp(),
    self.stats and self._link() from the base class."""

    _DATA_URI_RE = re.compile(r"data:image/(\w+)(?:\+xml)?;base64,(.*)", re.S)

    def _load_packed_image(self, node):
        """Base64 data URI -> bpy image PACKED into the .blend, so the file
        travels self-contained (same idea as 'Images as Planes', no addon
        dependency). Goes through a temp file because bpy has no load-from-
        memory API; the temp file is deleted right after packing."""
        m = self._DATA_URI_RE.match(node.href or "")
        if not m:
            self.stats.warnings.append(
                f"Image '{node.name}': unsupported image data — skipped."
            )
            return None
        ext, b64 = m.group(1), m.group(2)
        try:
            raw = base64.b64decode(b64)
        except Exception:
            self.stats.warnings.append(
                f"Image '{node.name}': broken base64 data — skipped."
            )
            return None
        tmp = tempfile.NamedTemporaryFile(suffix=f".{ext}", delete=False)
        try:
            tmp.write(raw)
            tmp.close()
            img = bpy.data.images.load(tmp.name)
            img.name = node.name
            img["ai2b"] = True
            img.pack()
        except (RuntimeError, OSError) as exc:
            self.stats.warnings.append(
                f"Image '{node.name}' could not be loaded: {exc}"
            )
            return None
        finally:
            try:
                os.unlink(tmp.name)
            except OSError:
                pass
        return img

    def _image_material(self, name: str, img, alpha: float):
        mat = bpy.data.materials.new(f"IMG {name}")
        mark_ours(mat)
        mat.use_nodes = True
        nodes = mat.node_tree.nodes
        links = mat.node_tree.links
        bsdf = nodes.get("Principled BSDF")
        tex = nodes.new("ShaderNodeTexImage")
        tex.image = img
        tex.location = (-320, 260)
        # Figma writes truncated decimals (scale(0.0333333) for 1/30); the
        # solved UVs can overshoot 0..1 by ~1e-6. EXTEND clamps the edge
        # pixels instead of wrapping a 1px line from the opposite side.
        try:
            tex.extension = 'EXTEND'
        except AttributeError:
            pass
        if bsdf:
            links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
            # PNG transparency + fill opacity from the design
            links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
            if alpha < 1.0 and "Alpha" in bsdf.inputs:
                bsdf.inputs["Alpha"].default_value = alpha
        _set_transparency(mat)
        self.stats.materials += 1
        return mat

    @staticmethod
    def _sample_outline(subpaths, per_segment: int):
        """Outer subpath (bezier anchors) -> polygon in document space.
        Straight segments contribute one point; curved ones (the rounded
        corners) get sampled. Returns None if there's nothing usable."""
        if not subpaths or not subpaths[0].anchors:
            return None
        anchors = subpaths[0].anchors
        n = len(anchors)
        if n < 3:
            return None
        pts = []
        for i in range(n):
            a, b = anchors[i], anchors[(i + 1) % n]
            p0, c1, c2, p1 = a.co, a.handle_r, b.handle_l, b.co
            linear = (
                abs(c1[0] - p0[0]) < 1e-9 and abs(c1[1] - p0[1]) < 1e-9
                and abs(c2[0] - p1[0]) < 1e-9 and abs(c2[1] - p1[1]) < 1e-9
            )
            pts.append(p0)
            if not linear:
                for k in range(1, per_segment):
                    t = k / per_segment
                    mt = 1.0 - t
                    pts.append((
                        mt**3 * p0[0] + 3 * mt**2 * t * c1[0]
                        + 3 * mt * t**2 * c2[0] + t**3 * p1[0],
                        mt**3 * p0[1] + 3 * mt**2 * t * c1[1]
                        + 3 * mt * t**2 * c2[1] + t**3 * p1[1],
                    ))
        # drop consecutive duplicates (closed-path weld points)
        clean = [pts[0]]
        for p in pts[1:]:
            q = clean[-1]
            if abs(p[0] - q[0]) > 1e-9 or abs(p[1] - q[1]) > 1e-9:
                clean.append(p)
        if len(clean) > 1 and abs(clean[0][0] - clean[-1][0]) < 1e-9 \
                and abs(clean[0][1] - clean[-1][1]) < 1e-9:
            clean.pop()
        return clean if len(clean) >= 3 else None

    @staticmethod
    def _average_image_color(img):
        """Mean RGB of the image (alpha-weighted, subsampled for speed).
        Blender pixels are already linear floats, ready for Base Color."""
        px = getattr(img, "pixels", None)
        if px is None:
            return None
        try:
            px = px[:]  # one bulk read; element access on bpy pixels is slow
        except TypeError:
            return None
        count = len(px) // 4
        if count == 0:
            return None
        step = max(1, count // 4096)
        r = g = b = wsum = 0.0
        for i in range(0, count, step):
            j = i * 4
            a = px[j + 3]
            r += px[j] * a
            g += px[j + 1] * a
            b += px[j + 2] * a
            wsum += a
        if wsum <= 0.0:
            return None
        return (r / wsum, g / wsum, b / wsum)

    def _image_edge_material(self, name: str, img):
        """Solid material for the rim and back of an extruded image plane,
        tinted with the image's average color — like a printed card with a
        painted edge (chosen over stretched pixels or fixed gray)."""
        avg = self._average_image_color(img) or (0.5, 0.5, 0.5)
        mat = bpy.data.materials.new(f"IMG {name} Edge")
        mark_ours(mat)
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        if bsdf:
            bsdf.inputs["Base Color"].default_value = (*avg, 1.0)
        mat.diffuse_color = (*avg, 1.0)
        self.stats.materials += 1
        return mat

    def _image_outline(self, node):
        """The polygon that becomes the plane: the shape's real outline when
        there is one — so a rounded corner is actually CUT, engine-independent
        with no shader mask — and the bbox rectangle when there isn't."""
        outline = self._sample_outline(node.subpaths, _IMAGE_OUTLINE_SAMPLES)
        if outline is None:
            tl, tr, br, bl = node.corners
            outline = [tl, tr, br, bl]
        if node.subpaths and len(node.subpaths) > 1:
            self.stats.warnings.append(
                f"Image '{node.name}': shape has holes — only the outer "
                "outline is used."
            )
        return outline

    def _image_plane(self, node, outline, uvs):
        """Outline + UVs -> the n-gon mesh, wound so its normal points +Z.

        tp() flips y, which reverses the winding, so the signed area is what
        decides whether both lists have to be reversed."""
        verts = [(*self.tp(p), 0.0) for p in outline]
        area2 = sum(
            verts[i][0] * verts[(i + 1) % len(verts)][1]
            - verts[(i + 1) % len(verts)][0] * verts[i][1]
            for i in range(len(verts))
        )
        if area2 < 0:
            verts.reverse()
            uvs.reverse()

        mesh = bpy.data.meshes.new(node.name)
        mesh.from_pydata(verts, [], [tuple(range(len(verts)))])
        uv_layer = mesh.uv_layers.new(name="UVMap")
        for loop_index, uv in enumerate(uvs):
            uv_layer.data[loop_index].uv = uv
        return mesh

    def _image_volume(self, obj, mesh, min_dim: float):
        """The edge treatment that gives a plane the same volume language as a
        curve: extrude and bevel, both as editable modifiers."""
        # Extrude parity with curves: curve extrude grows ±depth around the
        # profile, so the Solidify thickness is 2x, offset 0. A modifier
        # keeps it editable/animable, same philosophy as native curve extrude.
        mod = obj.modifiers.new("Extrude", 'SOLIDIFY')
        if mod is not None:
            mod.thickness = self.settings.extrude_depth * 2.0
            mod.offset = 0.0
            try:
                mod.use_even_offset = True
            except AttributeError:
                pass
            if len(mesh.materials) > 1:
                mod.material_offset = 1      # back face -> edge material
                mod.material_offset_rim = 1  # rim -> edge material

        # Bevel parity with curves' bevel_depth, also as an editable modifier.
        # ANGLE limit keeps the smooth sampled outline untouched: only the
        # 90-degree rim edges get rounded. Same adaptive cap as curves: a
        # small image never gets chewed by a bevel sized for a big frame.
        bev = obj.modifiers.new("Bevel", 'BEVEL')
        if bev is not None:
            bev.width = min(
                max(self.settings.bevel_depth, 0.0),
                _BEVEL_CAP_SHAPE * max(min_dim, 0.0),
                # And through the THICKNESS, the cap curves have had since
                # 0.62.2: the top and bottom rims are rounded by the same
                # amount, so past half the total height they meet inside the
                # solid. Clamp Overlap below was carrying this on its own.
                _DEPTH_SAFETY * max(self.settings.extrude_depth, 0.0),
            )
            bev.segments = 4
            try:
                bev.limit_method = 'ANGLE'
                bev.use_clamp_overlap = True
            except AttributeError:
                pass
        note_granted_bevel(obj, bev.width if bev is not None else 0.0)

    def build_image(self, node, collection, z: float,
                    inset=(0.0, 0.0, 0.0, 0.0)):
        """Image fill -> plane with the image packed into the .blend, UVs
        reproducing the crop (Figma's 'Fill' framing), and the REAL shape
        outline as perimeter — rounded corners are actually cut, engine-
        independent (no shader mask)."""
        img = self._load_packed_image(node)
        if img is None:
            return None
        # Measured where the image sat BEFORE any border shrank it.
        paint_bb = self._doc_bbox_blender(_image_doc_bbox(node))
        node = _inset_node(node, inset)

        outline = self._image_outline(node)
        mesh = self._image_plane(node, outline, _image_uvs(node, outline))

        obj = bpy.data.objects.new(node.name, mesh)
        obj.location.z = z
        if self.settings.create_materials:
            mesh.materials.append(self._image_material(node.name, img, node.opacity))
            # slot 1: rim + back in the image's average color
            mesh.materials.append(self._image_edge_material(node.name, img))

        tl, tr, bl = node.corners[0], node.corners[1], node.corners[3]
        self._image_volume(obj, mesh,
                           min(tr[0] - tl[0], bl[1] - tl[1]) * self.scale)

        # The plane's own outline in document units, which is exactly what the
        # finished object covers (Solidify grows in Z, the ANGLE-limited bevel
        # cuts inward), so the clip test can use it as-is.
        # An image is one outline and never text, so "Keep overflow" off can
        # only drop it whole or leave its Boolean alone.
        plane = [SubPath(anchors=[Anchor(co=p, handle_l=p, handle_r=p)
                                 for p in outline], closed=True)]
        _kept, needs_clip = self.cull_overflow(plane, is_text=False)
        self._link(obj, collection, needs_clip=needs_clip, shape=plane,
                   footprint=(
                       min(p[0] for p in outline), min(p[1] for p in outline),
                       max(p[0] for p in outline), max(p[1] for p in outline),
                   ))
        # A frame whose whole background IS an image: same rule as any other
        # fill, and the same first-come claim, so a photo behind the frame's
        # own paint keeps the name the designer gave it.
        self._frame_paint_name(obj, "fill", bbox=paint_bb)
        self.stats.images += 1
        return obj
