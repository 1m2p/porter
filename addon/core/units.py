"""Metres to the scene's own units.

Everything in Porter is in metres: the settings, the payload, the tolerances of
the build and the distances inside the Geometry Nodes group. One Blender unit is
one metre only while the scene's Unit Scale is 1. This is the one place that
knows the difference; who uses it: the panel, to show its lengths
(properties.py), and the build, once, at the end (build/rescale.py).
"""


def units_per_metre(scene) -> float:
    """How many Blender units one metre takes in this scene. With the unit
    system set to None the Unit Scale is ignored, by Blender and here."""
    us = getattr(scene, "unit_settings", None)
    if us is None or getattr(us, "system", 'METRIC') == 'NONE':
        return 1.0
    scale = getattr(us, "scale_length", 1.0) or 1.0
    # scale_length is a float32: 0.001 reads back as 0.0010000000475.
    return float(f"{1.0 / scale:.6g}")
