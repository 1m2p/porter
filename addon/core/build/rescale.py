"""Metres to scene units, once, on the finished port.

The build is in metres from end to end: its tolerances are, and so are the fixed
distances inside the Geometry Nodes group. Where the scene's Unit Scale is not 1,
this turns the result into scene units: points, locations, and every length left
in a modifier or in the curve. The group gets the scale too (`Unit Scale`), works
in metres inside and hands its result back in scene units.

Converting on the way IN instead was measured (23-12-2026, Unit Scale 0.001): the
tolerances stopped meaning what they mean, the outlines were no longer cleaned and
25 of 177 objects of a real screen changed by more than 1 %. Scaling the null was
the other way, and it left the modifier's numbers in a unit nobody could guess.
"""

from __future__ import annotations

from .geometry import curve_point_slots
from .gn import (
    _GN_IN_UNIT_SCALE, _GN_LENGTHS, _GN_MOD_NAME, _mod_input_get, _mod_input_set,
)

try:
    from mathutils import Matrix
except ImportError:  # the tests run on a mock without it
    Matrix = tuple

# Lengths kept as a plain number, by where they live.
_CURVE_LENGTHS = ("extrude", "bevel_depth", "offset")
_TEXT_LENGTHS = _CURVE_LENGTHS + ("size", "offset_x", "offset_y")
_MODIFIER_LENGTHS = {'SOLIDIFY': ("thickness",), 'BEVEL': ("width",)}


def rescale_port(objects, k: float, kept=()) -> None:
    """`k` is how many scene units a metre takes. `kept` are the names of the
    nulls a replace reused: they are where the user put them, in scene units
    already, so only their drawn size changes."""
    done = set()
    for obj in objects:
        if obj.name not in kept:
            obj.location = [c * k for c in obj.location]
        inverse = getattr(obj, "matrix_parent_inverse", None)
        if inverse is not None:
            rows = [list(r) for r in inverse]
            for r in rows[:3]:
                r[3] *= k
            obj.matrix_parent_inverse = Matrix(rows)
        if obj.type == 'EMPTY':
            _scale_attrs(obj, ("empty_display_size",), k)
            continue
        # With the type: a mesh and a curve may share a name.
        if obj.data is not None and (obj.type, obj.data.name) not in done:
            done.add((obj.type, obj.data.name))
            _rescale_data(obj, k)
        for mod in obj.modifiers:
            _rescale_modifier(mod, k)


def _scale_attrs(owner, names, k):
    for name in names:
        value = getattr(owner, name, None)
        if value:
            setattr(owner, name, value * k)


def _rescale_data(obj, k):
    data = obj.data
    if obj.type == 'FONT':
        _scale_attrs(data, _TEXT_LENGTHS, k)
        for box in getattr(data, "text_boxes", None) or []:
            _scale_attrs(box, ("x", "y", "width", "height"), k)
        return
    if obj.type == 'CURVE':
        _scale_attrs(data, _CURVE_LENGTHS, k)
        # Point by point and not with Curve.transform, which scales the radius
        # of the points as well: a swept stroke would grow twice.
        slots = curve_point_slots(data)
    else:
        slots = [(v, "co") for v in getattr(data, "vertices", None) or []]
    # Read them all before writing any: moving a point can move its handles.
    moved = [[c * k for c in getattr(owner, name)] for owner, name in slots]
    for (owner, name), co in zip(slots, moved):
        setattr(owner, name, co)
    # The box gradients are mapped on (structure._set_curve_texspace).
    if getattr(data, "use_auto_texspace", True) is False:
        for name in ("texspace_location", "texspace_size"):
            setattr(data, name, [c * k for c in getattr(data, name)])


def _rescale_modifier(mod, k):
    _scale_attrs(mod, _MODIFIER_LENGTHS.get(mod.type, ()), k)
    if mod.type != 'NODES' or mod.name != _GN_MOD_NAME:
        return
    # All of them, also the ones the add-on never writes: the group multiplies
    # every one by the scale, its defaults included.
    for ident in _GN_LENGTHS:
        value = _mod_input_get(mod, ident)
        if value is not None:
            _mod_input_set(mod, ident, value * k)
    _mod_input_set(mod, _GN_IN_UNIT_SCALE, 1.0 / k)
