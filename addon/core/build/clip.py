"""Clip as a non-destructive MASK, not a geometry bake.

A clipping container cuts its contents with a Boolean in Geometry Nodes, so the
content keeps its WHOLE editable shape and the container only decides what is
visible. Two pieces:

- `_ensure_gn_clip_group`: the "GN Clip" group, trivial (Group Input +
  Object -> Object Info -> Mesh Boolean Intersect -> Output). Built by script
  because those are three nodes that hold up across versions, unlike
  "GN 2D-to-3D", which is an authored asset.

  VERSION FLOOR, since the add-on's dropped to 4.2: this group does NOT gate on
  `bpy.app.version` the way `gn.py` does, because nothing here is 5.2-only.
  Every piece it touches predates 4.2 by documentation — the three node types,
  `ObjectInfo.transform_space`, and the `ng.interface` socket API (the node
  tree interface rework, 4.0). `boolean.solver` is the one exception and it is
  already wrapped: the enum arrived later, so on an older build the try/except
  leaves the solver at its default. Clipping is also independent of the
  geometry mode — `_apply_clip_modifiers` runs with `use_geometry_nodes` off.

  Ported by hand on 4.2 and 5.0 on 22-12-2026 with nothing reported broken. The
  whole group is still covered by the try/except below, which drops the clip
  with a warning instead of failing the import.
- `_clip_solid_mesh`: the solid to intersect against, a closed mesh (filled
  rounded rect, extruded tall, normals recalculated). The addon builds it with
  bmesh instead of filling and extruding inside the group: there the normals
  came out flipped and the boolean failed.

It goes in as the SECOND modifier, after "GN 2D-to-3D"; that group is never
touched.
"""

from __future__ import annotations

import bpy

_GN_CLIP_GROUP_NAME = "GN Clip"
_GN_CLIP_MOD_NAME = "Clip"
_GN_CLIP_IN_CLIP = "Socket_2"  # the Object input (clip solid); set below
_CLIP_SOLID_HALF_HEIGHT = 0.5  # metres; the solid spans +/- this in Z, way
#                                more than any import's extrusion, so the
#                                intersect only ever cuts in XY (a through cut)
_ARC_SAMPLES = 12  # points per curved segment when sampling the clip outline

_CLIP_SOLID_MIN_HALF = 0.02   # metres: never thinner than this
_CLIP_SOLID_Z_MARGIN = 4.0    # times the content's own reach
_CLIP_SOLID_SPAN_SHARE = 0.5  # times the clip's own longer side


def clip_solid_half_height(z_reach: float, span: float = 0.0) -> float:
    """How tall the clip solid has to be. Two floors, and the wider one wins.

    A clip is a 2D idea: the Boolean must only ever cut in XY, which means the
    solid has to swallow the content whole in Z. Sizing it from the EXTRUDE
    alone (what 0.39.0 did: extrude x 3) is what broke it — content doesn't sit
    at one height. The z-stacking lifts every nesting level by offset + bevel,
    and a screen with enough nesting reaches far past three extrudes: measured
    on a role-templates port, the content topped out at 36.1 mm against a
    30 mm lid, so the objects on the highest levels stuck through the top and
    the intersect mangled them instead of cutting their sides (some went to
    zero area).

    Covering the content as it arrives is not enough, though: the point of
    a non-destructive clip is that you go on to MOVE things, and pulling a layer
    forward in Z must not make it vanish. So the real floor is the clip's own
    longer side — pull a card half a screen-width out and it still clips. That
    keeps the allowance proportional to whatever you're working on: a 1600 mm
    screen gets 800 mm each way, a 40 mm icon clip gets its content reach.

    Why not simply a metre, which is what 0.39.0 started with: a slab that tall
    is impossible to see past the moment you unhide the Masks collection to grab
    a clip, and on a small port it dwarfs everything."""
    return max(_CLIP_SOLID_MIN_HALF,
               abs(z_reach) * _CLIP_SOLID_Z_MARGIN,
               abs(span) * _CLIP_SOLID_SPAN_SHARE)


def set_solid_half_height(obj, half: float) -> bool:
    """Re-seat a clip solid's top and bottom faces at +/- half, in place. The
    object transform is left alone (a mask with a scaled Z is a nasty thing to
    hand a user who wants to grab and move it), so this rewrites the mesh."""
    me = getattr(obj, "data", None)
    verts = getattr(me, "vertices", None)
    if not verts:
        return False
    try:
        for v in verts:
            v.co[2] = half if v.co[2] > 0.0 else -half
    except (AttributeError, TypeError, IndexError):
        return False
    return True


def _ensure_gn_clip_group(stats=None):
    """The trivial 'GN Clip' node group, built once per file and cached.
    Marked ai2b so the replace-purge removes it with the rest."""
    groups = getattr(bpy.data, "node_groups", None)
    if groups is None:
        return None
    ng = groups.get(_GN_CLIP_GROUP_NAME)
    if ng is not None:
        return ng
    try:
        ng = groups.new(_GN_CLIP_GROUP_NAME, "GeometryNodeTree")
        iface = ng.interface
        iface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        iface.new_socket("Clip", in_out="INPUT", socket_type="NodeSocketObject")
        iface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
        nodes, links = ng.nodes, ng.links
        gin = nodes.new("NodeGroupInput")
        gout = nodes.new("NodeGroupOutput")
        oinfo = nodes.new("GeometryNodeObjectInfo")
        oinfo.transform_space = "RELATIVE"
        boolean = nodes.new("GeometryNodeMeshBoolean")
        boolean.operation = "INTERSECT"
        # Exact solver: robust for the near-parallel edges a UI clip creates
        # (content 1 mm inside the frame). The float solver left the original
        # square corner behind next to the rounded cut.
        try:
            boolean.solver = "EXACT"
        except (AttributeError, TypeError):
            pass
        gin.location = (-400, 0)
        oinfo.location = (-200, -150)
        boolean.location = (100, 0)
        gout.location = (350, 0)
        links.new(gin.outputs["Clip"], oinfo.inputs["Object"])
        # INTERSECT: both meshes go into the multi-input "Mesh" socket
        mesh_in = boolean.inputs["Mesh"]
        links.new(gin.outputs["Geometry"], mesh_in)
        links.new(oinfo.outputs["Geometry"], mesh_in)
        links.new(boolean.outputs["Mesh"], gout.inputs["Geometry"])
        ng["ai2b"] = True
    except Exception as exc:  # pragma: no cover - Blender API drift
        if stats is not None:
            stats.warnings.append(
                f"Couldn't build the clip node group ({exc}) — clipped "
                "content imported unclipped."
            )
        return None
    return ng


def _clip_input_identifier(ng):
    """The socket identifier of the group's Object input, addressed the same
    way the 2D-to-3D modifier inputs are (mod.properties.inputs[id])."""
    try:
        for s in ng.interface.items_tree:
            if getattr(s, "name", "") == "Clip" and getattr(s, "in_out", "") == "INPUT":
                return s.identifier
    except AttributeError:
        pass  # API drift, or a stand-in group without an interface
    return _GN_CLIP_IN_CLIP


def _sample_subpath_xy(subpath, tp, per_seg=_ARC_SAMPLES):
    """A subpath (beziers in document space) -> [(x, y), ...] in Blender XY.
    Straight segments contribute their anchor only; curved ones are sampled."""
    anchors = subpath.anchors
    n = len(anchors)
    if n == 0:
        return []
    segs = n if subpath.closed else n - 1
    eps = 1e-9
    pts = []
    for i in range(segs):
        a = anchors[i]
        b = anchors[(i + 1) % n]
        p0, p1, p2, p3 = a.co, a.handle_r, b.handle_l, b.co
        straight = (abs(p1[0] - p0[0]) < eps and abs(p1[1] - p0[1]) < eps
                    and abs(p2[0] - p3[0]) < eps and abs(p2[1] - p3[1]) < eps)
        if straight:
            pts.append(tp(p0))
        else:
            for k in range(per_seg):
                t = k / per_seg
                mt = 1.0 - t
                w0, w1, w2, w3 = mt*mt*mt, 3*mt*mt*t, 3*mt*t*t, t*t*t
                pts.append(tp((w0*p0[0] + w1*p1[0] + w2*p2[0] + w3*p3[0],
                               w0*p0[1] + w1*p1[1] + w2*p2[1] + w3*p3[1])))
    if not subpath.closed:
        pts.append(tp(anchors[-1].co))
    # drop consecutive duplicates
    out = []
    for p in pts:
        if not out or abs(p[0]-out[-1][0]) > 1e-9 or abs(p[1]-out[-1][1]) > 1e-9:
            out.append(p)
    return out


def clip_solid_mesh(name, subpaths, tp, half_height=_CLIP_SOLID_HALF_HEIGHT):
    """A closed solid mesh of the clip shape: each subpath filled and extruded
    to +/- half_height in Z, normals recalculated outward. Returns a mesh
    datablock (the caller wraps it in an object). Falls back to None if bmesh
    can't build a face (degenerate clip) or isn't available (offline tests)."""
    try:
        import bmesh
    except ImportError:
        return None
    polys = [_sample_subpath_xy(sp, tp) for sp in subpaths]
    polys = [p for p in polys if len(p) >= 3]
    if not polys:
        return None
    bm = bmesh.new()
    made = False
    for poly in polys:
        vs = [bm.verts.new((x, y, half_height)) for (x, y) in poly]
        try:
            bm.faces.new(vs)
            made = True
        except ValueError:
            pass  # duplicate/overlapping face
    if not made:
        bm.free()
        return None
    # Weld the sampled outline (arc samples can land within rounding error)
    # so the face is a clean manifold before extruding — the Boolean needs it.
    bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=1e-6)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    ret = bmesh.ops.extrude_face_region(bm, geom=list(bm.faces))
    ext_verts = [e for e in ret["geom"] if isinstance(e, bmesh.types.BMVert)]
    bmesh.ops.translate(bm, vec=(0.0, 0.0, -2.0 * half_height), verts=ext_verts)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    me = bpy.data.meshes.new(name)
    me["ai2b"] = True
    bm.to_mesh(me)
    bm.free()
    return me
