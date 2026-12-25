"""Geometry Nodes mode (0.20.0): a node group, shipped as an AUTHORED
asset (never built by script — the node API and menu sockets are fragile
across Blender versions). Appended on first use; inputs addressed by socket
identifier (see assets/gn_interface.json).

This module only knows how to load the asset and poke its modifier inputs.
The decision of WHEN to use it lives in build.geometry.apply_geometry();
the per-object wiring (which inputs to write, the adaptive bevel cap) lives
in build.curves._CurvesMixin._apply_gn_modifier.
"""

from __future__ import annotations

import math
import os

import bpy

_GN_GROUP_NAME = "GN 2D-to-3D"
_GN_ASSET_FILE = "Node-clean.blend"
_GN_MOD_NAME = "2D to 3D"
# The asset's floor, and the only reason the add-on ever needed more than 4.2:
# the group uses the Geometry Nodes Mesh Bevel node, new in 5.2. Everything
# else in the add-on is far older API.
#
# This is checked BEFORE the append, on purpose, and NOT left to the try/except
# below: a Blender older than this does not usually FAIL to read a 5.2 .blend,
# it reads what it understands and drops what it does not. The likely outcome
# is an appended group with the Bevel node as *Undefined* and geometry quietly
# coming out wrong — no exception to catch. Same family as the installed copy
# of the add-on and as the suite running against a symlink: two artefacts, and
# the one that runs is not the one you think.
_GN_MIN_BLENDER = (5, 2)
# MEASURED LIVE: the group's inputs are
# in METERS (no mm conversion inside), and Extrude is the TOTAL height —
# input 0.02 produced a 20mm-tall mesh from a 100mm square, bbox unchanged.
# Native curve extrude spans +/- extrude_depth, so the input gets
# 2 x extrude_depth to make both modes match the design exactly.
_GN_INPUT_SCALE = 1.0
# Both sockets read metres now that the internal x0.001 conversion was
# removed from the bevel branch (verified live: input 0.002 gives a 2 mm
# bevel). Kept as a
# named constant because this contract lives in someone else's file.
_GN_BEVEL_INPUT_SCALE = 1.0
# The group centres its extrusion on the curve plane (-e..+e), same as
# native curves, stroke profiles and image planes, now that a translate
# step centers the extrusion (verified live: input 0.02 gives -10..+10 mm). No
# per-object compensation needed; kept as a named flag because this
# contract lives in someone else's file.
_GN_CENTERED = True
_GN_IN_EXTRUDE = "Socket_2"
_GN_IN_BEVEL = "Socket_3"
_GN_IN_MATERIAL = "Socket_6"
# Solid / stroke branch. Up to 0.42.x the switch was the Stroke width value;
# it is now a menu input ("Type"), so the branch is explicit and the width
# only says how wide the sweep is.
#
# A MENU socket is written with the enum item's INTERNAL IDENTIFIER, not its
# position in the dropdown. For Type both coincide (Solid=0, Stroke=1), which
# is why writing "the index" used to work here; for Caps Type they do NOT,
# which is why writing 0..3 picked the wrong cap in 0.42.1.
_GN_IN_TYPE = "Socket_46"
_GN_TYPE_SOLID = 0
_GN_TYPE_STROKE = 1
_GN_IN_STROKE_WIDTH = "Socket_28"
# Section of the swept stroke: Square or Round (MEASURED LIVE:
# identifiers Square=0, Round=1). The addon always asks for Square, the only
# section whose height can match the extrusion of the fills around it. Round
# is a tube as wide as the pen, kept for whoever wants it by hand.
_GN_IN_STROKE_PROFILE = "Socket_56"
_GN_PROFILE_SQUARE = 0
_GN_PROFILE_ROUND = 1   # the addon never writes it: kept as a record of the
                        # identifier of the menu's other item
# Height of that section: absolute metres and TOTAL height, the same
# convention as Extrude (measured live: 0.02 gives a stroke from -10 to
# +10 mm). Wiring Extrude to it INSIDE the group would keep the whole Solid
# panel alive under Type = Stroke, so the addon writes the same number into
# both inputs instead.
_GN_IN_STROKE_DEPTH = "Socket_58"
# Fillet on the section's corners (the group's Fillet Curve, labelled "Stroke
# Bevel"), so a stroke's edge is rounded like everything else. Capped in
# Python, like the solid bevel: past half the section's shorter side the
# fillet stops saturating and GROWS the section (measured: a
# 10x20 mm section with a 20 mm value comes out 30 mm wide, and 2x20 with
# 10 comes out 18).
_GN_IN_STROKE_BEVEL = "Socket_59"
# Open-stroke cap. The socket drives the group's "Caps -> index" Menu Switch,
# whose items are None=6 / Flat=2 / Round=3 / Square=4 / Custom=5 (read from
# the asset's enum definition). Square is a real item since the
# square-cap fix was integrated, so butt/round/square each map to their own
# cap and nothing is approximated. None is never written: SVG's
# stroke-linecap always has a cap, and butt (flat end) is not none (open
# tube) — that was the Penpot check bug in 0.16.1.
_GN_IN_CAPS_TYPE = "Socket_32"
_GN_CAPS_TYPE_ID = {"butt": 2, "round": 3, "square": 4}
# The exception to that rule: a CLOSED stroke has no ends to cap, so it asks
# for None. It isn't cosmetic — the group's Square branch
# moves the curve's first and last points outwards along the tangent, and on
# a cyclic curve those points are the seam of the loop, so capping it would
# deform the ring itself.
_GN_CAPS_NONE = 6
# Fill rule of the group's Fill Curve node. MEASURED LIVE with a
# ring whose two contours wind the same way: writing 1 filled it solid (area
# = pi r^2) and 0 kept the hole (pi (r^2 - ri^2)), so 1 = Non-Zero and
# 0 = Even-Odd. An out-of-range value falls back to Even-Odd.
_GN_IN_FILL_RULE = "Socket_53"
_GN_FILL_RULE_ID = {"NONZERO": 1, "EVEN_ODD": 0}
# Subdivision is a menu now (On=0 / Off=1) and the asset ships it ON with
# Sub-levels 1. Subdividing imported artwork rounds every corner of the
# design, so the addon writes Off explicitly on every object instead of
# trusting the asset's default.
_GN_IN_SUBDIVISION = "Socket_49"
_GN_SUBDIVISION_OFF = 1
# `Miter` on the Mesh Bevel. On, a sharp concave valley comes out clean instead
# of with the permanent local defect it gets when off; in exchange the bevel
# ceiling drops a good deal, and turning it on for a shape WITHOUT sharp valleys
# wrecks it (measured: a rounded badge goes from holding 4 mm to bursting at 1).
# Hence the per-object decision, via clearance.needs_miter, and hence the cap
# being computed for the mode that is about to be written. The asset ships it
# off.
_GN_IN_MITER = "Socket_62"

# How many segments the bevel's round has. The add-on used NOT to write this, so
# the bevel resolution of every port came from a default stored inside the asset
# that nothing in the code knew about: changing it while authoring the group
# would have moved every port in silence. Same family as the socket findings of
# audit phase 1, which is why it is now always written, with the asset's own
# value as the normal case.
#
# What it moves, measured object by object on a real scene (a shape with a 2 mm
# bevel): 952 vertices at 6 segments, 544 at 3, 408 at 2, 272 at 1.
_GN_IN_BEVEL_SEGMENTS = "Socket_4"
_GN_BEVEL_SEGMENTS = 6
_GN_BEVEL_SEGMENTS_LOW = 3

# The live limit (tools/build_clean_outline.py). The group cleans the outline
# before bevelling it and never bevels past what the shape can hold, measured
# in the nodes every time it evaluates, so it follows an edit to the curve or a
# Bevel raised by hand. The Bevel written here is still the one Python measured
# (`_capped_bevel`): the stacking needs that number, and this is the safety net
# for whatever happens afterwards.
_GN_IN_LIMIT_BEVEL = "Socket_64"

# The angle below which the group shades smooth. Its own 30 degrees is exactly
# what each segment turns when the bevel has 3 (90 / 3), so on small text some
# edges came out smooth and others sharp: teeth all along the rim.
_GN_IN_SMOOTH_ANGLE = "Socket_27"
_GN_SMOOTH_ANGLE = math.radians(30)
_GN_SMOOTH_ANGLE_LOW = math.radians(40)

# Metres in one Blender unit (tools/build_unit_scale.py). The group turns what
# comes in into metres, does its work and hands the result back in scene units.
# 1 in a normal scene, and then nobody writes it; see rescale.py for the rest.
_GN_IN_UNIT_SCALE = "Socket_66"
# The inputs that are a length, so the ones the group multiplies by it: Extrude,
# Bevel, Merge by distance, Stroke width, Resample Length, Stroke depth, Stroke
# Bevel, Spread. The same list as LENGTHS in that script.
_GN_LENGTHS = ("Socket_2", "Socket_3", "Socket_5", "Socket_28", "Socket_45",
               "Socket_58", "Socket_59", "Socket_63")


def _mod_input_set(mod, key, value):
    """Write a NODES modifier input across API generations. Blender 5.2
    moved the inputs off the modifier's IDProperties (mod[key] raises
    TypeError) into mod.properties.inputs[key]["value"] — that's the path
    that exists today; the item-assignment fallback covers older builds."""
    props = getattr(mod, "properties", None)
    if props is not None:
        try:
            props.inputs[key]["value"] = value
            return True
        except (AttributeError, KeyError, TypeError):
            pass
    try:
        mod[key] = value
        return True
    except TypeError:
        return False


def _mod_input_get(mod, key):
    """Read one back, or None if this Blender or this group has no such input."""
    props = getattr(mod, "properties", None)
    if props is not None:
        try:
            return props.inputs[key]["value"]
        except (AttributeError, KeyError, TypeError):
            pass
    try:
        return mod[key]
    except (KeyError, TypeError):
        return None


def _gn_asset_path():
    """<addon>/assets/Node-clean.blend — this file lives three levels down,
    at <addon>/core/build/gn.py."""
    addon_dir = os.path.abspath(__file__)
    for _ in range(3):
        addon_dir = os.path.dirname(addon_dir)
    return os.path.join(addon_dir, "assets", _GN_ASSET_FILE)


def geometry_nodes_supported() -> bool:
    """Whether this Blender can run GN mode at all.

    THE one place that decides it. The builder gates the append with this and
    the panel greys its toggle with this, so the two can never drift apart —
    the day the floor moves, it moves here and both follow. Absent version
    means a stand-in bpy: assume new enough rather than lock the mode out for
    a reason nobody can see (same call as listener's online_access_allowed)."""
    version = tuple(getattr(bpy.app, "version", _GN_MIN_BLENDER))
    return version[:2] >= _GN_MIN_BLENDER


def _version_pair():
    """(what GN mode needs, what is running), both as printable strings."""
    version = tuple(getattr(bpy.app, "version", _GN_MIN_BLENDER))
    return (".".join(str(n) for n in _GN_MIN_BLENDER),
            ".".join(str(n) for n in version))


def geometry_nodes_requirement() -> str:
    """One short line for the panel, under the greyed-out toggle. Derived
    from _GN_MIN_BLENDER, never a second hardcoded 5.2."""
    needed, running = _version_pair()
    return f"Needs Blender {needed}+ — this is {running}"


def _current_group(groups):
    """The group in this file that matches the bundled asset, or None.

    A .blend ported with an earlier version keeps that version's group, and its
    objects go on using it. Picking it by name for a new port would leave the
    newest inputs unwritten, so it has to have the last socket the asset added."""
    for ng in list(groups.values()):
        if ng.name.split(".")[0] != _GN_GROUP_NAME:
            continue
        items = getattr(getattr(ng, "interface", None), "items_tree", None)
        if items is None:  # a stand-in group without an interface
            return ng
        if any(getattr(s, "identifier", "") == _GN_IN_UNIT_SCALE for s in items):
            return ng
    return None


def _ensure_gn_group(stats=None):
    """Append the node group from the bundled asset (once per file).

    Returns None when the mode is not available — too old a Blender, or an
    asset that will not load. Both leave a warning in `stats` and both are
    handled the same way upstream: native curve geometry instead."""
    groups = getattr(bpy.data, "node_groups", None)
    if groups is None:
        return None
    ng = _current_group(groups)
    if ng is not None:
        return ng
    if not geometry_nodes_supported():
        if stats is not None:
            needed, running = _version_pair()
            stats.warnings.append(
                f"Geometry Nodes mode needs Blender {needed}+ and this is "
                f"{running} — imported with native curve geometry instead."
            )
        return None
    path = _gn_asset_path()
    try:
        with bpy.data.libraries.load(path, link=False) as (src, dst):
            if _GN_GROUP_NAME in src.node_groups:
                dst.node_groups = [_GN_GROUP_NAME]
            else:
                raise RuntimeError(
                    f"node group '{_GN_GROUP_NAME}' not found in the asset"
                )
        # Not by name: with an older version of the group in the file, Blender
        # names this one "GN 2D-to-3D.001".
        ng = _current_group(groups)
        if ng is None:
            # Never a silent fall to native geometry: say what is wrong.
            raise RuntimeError("the bundled node group is older than the add-on")
        ng["ai2b"] = True
    except Exception as exc:
        if stats is not None:
            stats.warnings.append(
                f"Geometry Nodes asset unavailable ({exc}) — "
                "imported with native curve geometry instead."
            )
        return None
    return ng
