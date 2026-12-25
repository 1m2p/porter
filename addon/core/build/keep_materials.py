"""The material the user put on an object, kept across an Update.

An Update builds every object again, with the material the design asks for. What
the user ADJUSTED in a material of ours was already safe (the new build finds it
by its colour); a DIFFERENT material on the object was not: the object came back
with the design's one (seen on 17-12-2026).

So each object of a port remembers the names of the materials Porter gave it
(`ai2b_mats`). Whatever it carries under another name is the user's: a copy, one
of their own, one of another layer, or ours renamed. It wins over the design,
also when the colour changes in Figma.

Objects are matched by layer: the names of the collections down to them, and
their own (`ai2b_layer`, so renaming or moving one in Blender does not lose it).
"""

from __future__ import annotations

import re
from typing import Dict, List, NamedTuple, Tuple

from .gn import _GN_IN_MATERIAL, _GN_MOD_NAME, _mod_input_get, _mod_input_set

_SUFFIX = re.compile(r"\.\d{3,}$")  # the .001 Blender adds


class _Worn(NamedTuple):
    """What one object of the old port wore. `sure` is False in ports built
    before 23-12-2026, which don't say what Porter gave them."""
    slots: Tuple      # (index, material) of the ones that may be the user's
    gn: object        # the Material input of the modifier, same rule, or None
    sure: bool


def _by_layer(col) -> Dict[str, List]:
    """The port's objects by layer, in the order they were built."""
    found: Dict[str, List] = {}

    def walk(c, path):
        for obj in c.objects:
            if obj.get("ai2b_port"):
                key = obj.get("ai2b_layer") or "/".join(
                    path + [_SUFFIX.sub("", obj.name)])
                found.setdefault(key, []).append(obj)
        for child in c.children:
            walk(child, path + [_SUFFIX.sub("", child.name)])

    walk(col, [])
    return found


def _slots_of(obj):
    return getattr(obj.data, "materials", None) if obj.data is not None else None


def remember_given(col) -> None:
    """Write on each object of a port just built its layer and the names of the
    materials it was given."""
    for key, objs in _by_layer(col).items():
        for obj in objs:
            obj["ai2b_layer"] = key
            obj["ai2b_mats"] = "\n".join(
                m.name if m is not None else "" for m in _slots_of(obj) or [])


def _worn_by(obj) -> _Worn:
    given = obj.get("ai2b_mats")
    names = given.split("\n") if given is not None else []

    def candidate(i, mat):
        if mat is None:
            return False
        return given is None or mat.name != (names[i] if i < len(names) else "")

    slots = tuple((i, m) for i, m in enumerate(_slots_of(obj) or [])
                  if candidate(i, m))
    mod = obj.modifiers.get(_GN_MOD_NAME)
    gn = _mod_input_get(mod, _GN_IN_MATERIAL) if mod is not None else None
    return _Worn(slots, gn if candidate(0, gn) else None, given is not None)


def worn_materials(col) -> Dict[str, List[_Worn]]:
    """What every object of a port wears, before the port is removed."""
    return {key: [_worn_by(o) for o in objs]
            for key, objs in _by_layer(col).items()}


def _is_users(mat, new, sure: bool) -> bool:
    """In an older port, one without our mark is the user's, and so is one of
    the same colour that is not the one the new build found: a copy. Any other
    may just be a colour that changed in Figma."""
    if sure or not mat.get("ai2b"):
        return True
    identity = mat.get("ai2b_identity")
    return bool(new is not None and mat != new and identity
                and new.get("ai2b_identity") == identity)


def _dress(obj, worn: _Worn) -> None:
    slots = _slots_of(obj)
    if slots is None:
        return
    given = slots[0] if len(slots) else None
    mod = obj.modifiers.get(_GN_MOD_NAME)
    if worn.gn is not None and mod is not None \
            and _is_users(worn.gn, given, worn.sure):
        _mod_input_set(mod, _GN_IN_MATERIAL, worn.gn)
    for i, mat in worn.slots:
        if not _is_users(mat, slots[i] if i < len(slots) else None, worn.sure):
            continue
        if i < len(slots):
            slots[i] = mat
        else:
            slots.append(mat)
    if hasattr(obj, "update_tag"):
        obj.update_tag()


def put_back(worn: Dict[str, List[_Worn]], col) -> List[str]:
    """Give the new objects what the user had put on the old ones. Returns the
    names of the materials that found no object to go back to."""
    new = _by_layer(col)
    lost: List[str] = []
    for key, olds in worn.items():
        if not any(o.slots or o.gn is not None for o in olds):
            continue
        objs = new.get(key, [])
        if len(objs) == len(olds):
            pairs = list(zip(olds, objs))
        elif objs and all(o == olds[0] for o in olds):
            # Layers with one name, and now there are more or fewer: which is
            # which can't be told, but they all wore the same.
            pairs = [(olds[0], obj) for obj in objs]
        else:
            pairs = []
            lost += [m.name for o in olds if o.sure
                     for m in [m for _i, m in o.slots]
                     + ([o.gn] if o.gn is not None else [])]
        for old, obj in pairs:
            _dress(obj, old)
    return list(dict.fromkeys(lost))
