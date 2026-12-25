import bpy
from bpy.props import (
    BoolProperty,
    EnumProperty,
    FloatProperty,
    PointerProperty,
)

from .core.units import units_per_metre


# The factor the panel shows for Scale: 1 px = 1 mm reads as 1, while `scale`
# itself stays in Blender units per px (0.001), which is what the payload, the
# build and the tests use.
_SCALE_UNIT = 0.001


def _get_scale_factor(self):
    return self.scale / _SCALE_UNIT


def _set_scale_factor(self, value):
    self.scale = value * _SCALE_UNIT


def _shown_length(stored, name, description, times=1.0, **kw):
    """What the panel draws for a length. `stored` is in metres whatever the
    scene's Unit Scale is, like the payload and the build; a Blender length
    field works in scene units, so this one converts both ways. `times` is for
    Extrude, stored as half of what it shows."""
    def get(self):
        return getattr(self, stored) * times * units_per_metre(self.id_data)

    def set_(self, value):
        setattr(self, stored, value / times / units_per_metre(self.id_data))

    return FloatProperty(name=name, description=description, min=0.0,
                         unit='LENGTH', get=get, set=set_, **kw)


def _get_replace_mode(self):
    return 0 if self.replace_existing else 1


def _set_replace_mode(self, value):
    self.replace_existing = value == 0


class AI2B_ImportSettings(bpy.types.PropertyGroup):
    """The settings of one tab of the sidebar panel.

    The scene holds two of these: `ai2b_settings` (Rebuild, where a push also
    writes the settings it came with) and `ai2b_import` (Import, the SVG from
    disk). Apart, so that a push never changes how the next SVG comes in.

    The names and the tooltips are the Figma panel's
    (docs/referencia/panel-copy-figma.md). Three settings are drawn the other
    way round, with `invert_checkbox` (see `_INVERTED` in panel.py): their
    property keeps the meaning the payload and the build give it, and only
    the label and the tooltip speak of the opposite.

    Blender adds the final period to a description: they are written without.
    """

    # --- Geometry, in metres; the panel shows the `_shown` ones --------
    # Defaults mirror the Figma panel at scale 1 (1 px = 1 mm):
    # extrude 25, bevel 2, raise layers 2, raise text 0.
    # `extrude_depth` is HALF the thickness, because a curve extrudes that much
    # to each side. The panels and the modifier show the total: 25 mm here.
    extrude_depth: FloatProperty(name="Extrude", default=0.0125, min=0.0)
    extrude_depth_shown: _shown_length(
        "extrude_depth", "Extrude",
        "Depth of every shape. 0 keeps them flat",
        times=2.0,
    )
    bevel_depth: FloatProperty(name="Bevel (max)", default=0.002, min=0.0)  # 2 mm, same as Figma default
    bevel_depth_shown: _shown_length(
        "bevel_depth", "Bevel (max)",
        "Each shape gets a safe value, so it doesn't break",
    )
    # Text gets its own bevel: glyph outlines are dirty
    # geometry that misbehaves under bevel, and UI text is usually at a very
    # different scale than the shapes around it. 0 = no bevel on type, which
    # is the right call most of the time.
    bevel_text: FloatProperty(name="Text Bevel (max)", default=0.0, min=0.0)
    bevel_text_shown: _shown_length(
        "bevel_text", "Text Bevel (max)",
        (
            "Bevel for text only. Small text gets close to 0. "
            "Use 0 if Blender feels slow"
        ),
    )
    use_geometry_nodes: BoolProperty(
        name="Use Geometry Nodes",
        description=(
            "• On (recommended): cleaner bevels that keep each shape's size. "
            "Needs Blender 5.2+\n"
            "• Off: native curves, where bevels grow outwards"
        ),
        default=True,
    )
    keep_overflow: BoolProperty(
        name="Skip Clipped Content",
        description=(
            "• On: leaves out what Clip content hides\n"
            "• Off: it stays under a mask, so you can animate a scroll"
        ),
        default=False,
    )
    optimize_small_text: BoolProperty(
        name="Simplify Small Text",
        description="Faster viewport. Turn it off for close-ups",
        default=True,
    )
    outline_strokes: BoolProperty(
        name="Outline Strokes",
        description=(
            "• On: strokes extrude and bevel like shapes\n"
            "• Off: strokes stay as editable curves"
        ),
        default=True,
    )
    keep_text_block: BoolProperty(
        name="Keep Text Block as One Object",
        description=(
            "• On: one object per text layer\n"
            "• Off: one object per character"
        ),
        default=True,
    )
    adaptive_resolution: BoolProperty(
        name="Adaptive Resolution",
        description=(
            "• On: adds points only where curves need them\n"
            "• Off: points arrive as drawn, and tight curves may bevel badly"
        ),
        default=True,
    )
    layer_collections: BoolProperty(
        name="Layers as Collections",
        description=(
            "• On: objects grouped in collections. We do our best to match "
            "your Figma structure\n"
            "• Off: one collection for each frame"
        ),
        default=True,  # the design's structure is the default
    )
    # (curve_resolution removed in 0.60.0 — see build.geometry: every spline
    # gets the density its own outline needs, so a number for the whole port
    # had nothing left to decide.)

    # --- Depth stacking (like Pushr's offsets) ------------------------
    text_offset: FloatProperty(name="Raise Text", default=0.0)
    text_offset_shown: _shown_length(
        "text_offset", "Raise Text",
        (
            "Gives text a height of its own. No need to use it against "
            "z-fighting: Porter already takes care of that"
        ),
        precision=5,
    )
    shape_offset: FloatProperty(name="Raise Layers", default=0.002)  # 2 mm, same as the Figma panel
    shape_offset_shown: _shown_length(
        "shape_offset", "Raise Layers",
        (
            "How far each layer rises above the one below. "
            "Shapes that don't overlap stay level"
        ),
        precision=5,
    )

    # --- Scale & placement --------------------------------------------
    scale: FloatProperty(  # Blender units per px; the panel shows scale_factor
        name="Scale",
        default=0.001,
        min=0.000001,
        precision=4,
    )
    scale_factor: FloatProperty(
        name="Scale",
        description=(
            "At 1, 1 px is 1 mm in Blender. "
            "It doesn't change the Geometry values"
        ),
        min=0.001,
        precision=3,
        get=_get_scale_factor,
        set=_set_scale_factor,
    )
    center_artboard: BoolProperty(
        name="Center Artboard",
        description="Places the center of the design at the world origin",
        default=True,
    )

    # --- Structure & materials ----------------------------------------
    # (retain_layers removed in 0.22.0 — collections per frame/layer are
    # automatic now: only multi-frame pushes get subcollections.)
    groups_as_one: BoolProperty(
        name="Separate Objects",
        description=(
            "• On: each shape is an object with its own material\n"
            "• Off: the whole frame as one object with one material. "
            "Useful for logos"
        ),
        default=False,
    )
    create_materials: BoolProperty(
        name="Create Materials",
        description="Made from your fills and strokes, with your style and variable names",
        default=True,
    )
    # (listen_port moved to AddonPreferences in 0.16.0 — it's machine
    # configuration, not document configuration. Old scenes may still carry
    # the stored value; it's ignored.)
    replace_existing: BoolProperty(  # the panel shows replace_mode
        name="Update",
        default=False,
    )
    # Two options with a name and a tooltip each, over the same boolean.
    replace_mode: EnumProperty(
        name="For files already in Blender",
        items=(
            ('UPDATE', "Update",
             "Rebuilds the design from the same SVG file\n"
             "• Kept: the empty and its animation, material tweaks, "
             "objects you added\n"
             "• Lost: changes to individual objects"),
            ('COPY', "Add a Copy", "Leaves the previous one untouched"),
        ),
        get=_get_replace_mode,
        set=_set_replace_mode,
    )
    parent_empty: BoolProperty(
        name="Create Empty Parent",
        description="One empty for each frame, to move, scale or animate it as a whole",
        default=True,
    )
    # `import_text` is "bring it as live text", so Outline Text is its opposite.
    import_text: BoolProperty(
        name="Outline Text",
        description=(
            "• On: text becomes shapes\n"
            "• Off: editable text\n"
            "Text that is still text in the SVG needs its font installed"
        ),
        default=False,
    )

    # --- UI state (not import settings, not touched by Reset All) -----
    # Which sections are open, one state per tab. Saved with the scene.
    ui_geometry_expanded: BoolProperty(name="Geometry Expanded", default=True)
    ui_options_expanded: BoolProperty(name="Additional Settings Expanded", default=False)


def register():
    bpy.utils.register_class(AI2B_ImportSettings)
    bpy.types.Scene.ai2b_settings = PointerProperty(type=AI2B_ImportSettings)
    bpy.types.Scene.ai2b_import = PointerProperty(type=AI2B_ImportSettings)
    bpy.types.Scene.ai2b_tab = EnumProperty(
        name="Porter",
        items=(
            ('REBUILD', "Rebuild",
             "Try other settings on the last design you sent from Figma"),
            ('IMPORT', "Import", "Bring in an SVG file from disk"),
        ),
        default='REBUILD',
    )


def unregister():
    del bpy.types.Scene.ai2b_tab
    del bpy.types.Scene.ai2b_import
    del bpy.types.Scene.ai2b_settings
    bpy.utils.unregister_class(AI2B_ImportSettings)
