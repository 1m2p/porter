"""The copies the user makes of a port's objects, kept across an Update.

An Update removes what Porter built and leaves what the user put in the port's
collection. It tells them apart by Porter's marks, and Duplicate copies custom
properties: a duplicate looked like one of ours and was removed (24-12-2026).

So each object also notes a number and the name it was built with. Two objects
with the same pair are one original and its copies.
"""

from __future__ import annotations

import re
from typing import Dict, List, Set, Tuple

from .clip import _GN_CLIP_MOD_NAME, _clip_input_identifier
from .gn import _mod_input_get

_SUFFIX = re.compile(r"\.\d{3,}$")  # the .001 Blender adds

# What makes an object ours. A copy loses them all when it is recognised, so
# from then on it is one more object of the user's.
_MARKS = ("ai2b_port", "ai2b_null", "ai2b_id", "ai2b_name", "ai2b_layer",
          "ai2b_mats")


def note_identity(objs) -> None:
    """Number the objects of a build, once their names are final."""
    for i, obj in enumerate(objs):
        obj["ai2b_id"] = i + 1
        obj["ai2b_name"] = obj.name


def duplicates(tree) -> List:
    """The copies the user made among a port's objects.

    The original is the one that still has the name it was built with; if it
    was renamed, the one without a .001; if neither tells, the first one, which
    is the one that was in the collection before. A lone object is always the
    port's: a renamed one can't be told from a copy whose original is gone."""
    same: Dict[Tuple, List] = {}
    for obj in tree:
        if obj.get("ai2b_id"):
            same.setdefault((obj["ai2b_id"], obj.get("ai2b_name")), []).append(obj)
    copies: List = []
    for (_n, name), objs in same.items():
        if len(objs) > 1:
            original = min(objs, key=lambda o: (o.name != name,
                                                bool(_SUFFIX.search(o.name))))
            copies += [o for o in objs if o is not original]
    return copies


def disown(obj) -> None:
    for mark in _MARKS:
        if obj.get(mark) is not None:
            del obj[mark]


def helpers_in_use(objs) -> Set:
    """The clip solids and stroke profiles these objects read. Without its
    solid a clipped object comes out empty, not whole."""
    found = set()
    for obj in objs:
        read = [getattr(obj.data, "bevel_object", None)]
        for mod in getattr(obj, "modifiers", None) or []:
            ng = getattr(mod, "node_group", None)
            if ng is not None and _GN_CLIP_MOD_NAME in getattr(ng, "name", ""):
                read.append(_mod_input_get(mod, _clip_input_identifier(ng)))
        found.update(o for o in read
                     if o is not None and hasattr(o, "get") and o.get("ai2b"))
    return found
