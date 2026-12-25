import bpy

from . import listener

try:  # same dual import listener.py uses: installed as an extension, or run flat
    from .core.build.gn import geometry_nodes_requirement, geometry_nodes_supported
except ImportError:  # pragma: no cover
    from core.build.gn import geometry_nodes_requirement, geometry_nodes_supported

# use_property_split lets Blender auto-size the label column to fit the
# longest label in the panel, right-aligned. A fixed manual split takes
# that decision away from Blender: same ratio everywhere, tunable in one
# place, one number for every label column in the addon. 0.45 since
# "Text Bevel (max)" became the longest label (22-12-2026).
_LABEL_SPLIT = 0.45

# Drawn the other way round: every checkbox says what it does when ticked, and
# these three properties mean the opposite of their label. The property keeps
# its meaning because the payload, the build and the tests rely on it.
_INVERTED = frozenset({"keep_overflow", "groups_as_one", "import_text"})


def _prop_row(col, s, prop):
    """A single property, right-aligned label at _LABEL_SPLIT, replacing
    Blender's auto-sized use_property_split column for that row. For
    numeric fields (Scale, Extrude, Bevel...) where the label and the
    value read better apart. The label is the property's own name."""
    row = col.row()
    split = row.split(factor=_LABEL_SPLIT)
    left = split.column()
    left.alignment = 'RIGHT'
    left.label(text=s.bl_rna.properties[prop].name)
    right = split.column()
    right.prop(s, prop, text="")


def _bool_row(col, s, prop):
    """A checkbox with its name, from the left edge and the full width.
    Aligned to the value column of _prop_row it had half the panel, and half
    of the names were cut at the default sidebar width (seen in 5.3)."""
    col.prop(s, prop, invert_checkbox=prop in _INVERTED)


def _gn_row(col, s):
    """The Geometry Nodes toggle, greyed out with its reason on a Blender too
    old to run the mode.

    A ticked checkbox that does nothing is a lie the user pays for: without
    this, an import on 4.2 silently builds native geometry while the panel
    still claims Geometry Nodes, and the only hint is one line in the console.
    The value stays ticked on purpose — the setting is saved and works again
    on a newer Blender — but the row is disabled so it stops promising, and
    the reason sits under it instead of only in the import report.

    The version condition is NOT repeated here. It comes from gn.py, the same
    call the builder gates the append with, so the panel can never say one
    thing while the build does another."""
    supported = geometry_nodes_supported()
    row = col.row()
    row.enabled = supported
    row.prop(s, "use_geometry_nodes")
    if not supported:
        note = col.row()
        note.enabled = False
        note.label(text=geometry_nodes_requirement(), icon='INFO')


def _section_header(layout, s, expanded_prop, title):
    """A collapsible header — title with a disclosure arrow that toggles a
    BoolProperty — drawn via UILayout.panel_prop() so it uses Blender's
    own native disclosure widget, returning the body layout to draw into
    (or None when collapsed).

    Why not a hand-drawn row.prop(..., icon='DISCLOSURE_TRI_DOWN', ...)
    like earlier versions of this file did? Because that icon is the bold
    FILLED triangle (▼/►) — visually nothing like the thin outline chevron
    (⌵/›) a real panel header draws next to "Porter" itself at the top of
    this same sidebar. There is no icon name for that chevron: it's a
    vector widget baked into Blender's native panel-header drawing code,
    not a raster icon `icon=` can select.

    Why not native subpanels (bl_parent_id) either, like even earlier
    versions did? Because a nested subpanel's BODY always renders with
    Blender's "sub_back" theme color (a shade darker than its top-level
    parent) and always carries an extra indent tied to nesting depth —
    neither exposed to Python to change.

    panel_prop() sidesteps both problems: it's an inline call (not a
    registered child Panel, so no sub_back/indent), and it draws the exact
    same native chevron as every real panel header, "Porter" included."""
    header, body = layout.panel_prop(s, expanded_prop)
    header.label(text=title)
    return body


def _connection_status_row(layout):
    """One line at the top of the Rebuild tab: ready, or what to turn on. Any
    other detail (a busy port...) belongs in the add-on preferences, where
    the on/off switch itself lives too, not in a one-line status read at a
    glance. "Ready" is a plain label: nothing to click, nothing wrong. "Turn
    on..." is the one that's actionable, so it's the one that's a link,
    opening whichever preferences page can actually do something about it.

    The check goes after the text: in front, it sat a few pixels to the left
    of the section arrows below and lined up with nothing."""
    row = layout.row()
    row.alignment = 'LEFT'
    if listener.is_running():
        row.label(text="Connection with Figma ready")
        row.label(text="", icon='CHECKMARK')
    else:
        # Names what the page it opens has to change: without online access
        # that's Blender's own setting, and the connection may well be on.
        row.operator("ai2b.show_connection_prefs",
                      text=("Turn on connection with Figma"
                            if listener.online_access_allowed()
                            else "Turn on Allow Online Access"),
                      icon='PLAY', emboss=False)


def _tabs(layout, scene):
    """Rebuild | Import: the open one in a dark box, the other one dimmed.

    Neither of Blender's own ways works here (seen in 5.3, 23-12-2026):
    `prop_tabs_enum` is made for a vertical navigation bar, so in a row the
    tabs land on top of each other at the left edge, and `expand=True` (or
    `expand_as='ROW'`) draws two joined buttons, too close to the real ones
    below."""
    row = layout.row()
    for item in ('REBUILD', 'IMPORT'):
        is_open = scene.ai2b_tab == item
        if is_open:
            cell = row.box()
        else:
            cell = row.column()
            cell.separator(factor=0.6)  # the box's own padding, to line up
        cell = cell.row()
        cell.emboss = 'NONE'
        cell.active = is_open
        cell.prop_enum(scene, "ai2b_tab", item)


def _block_line(layout):
    """The line between two blocks of a tab. Only there: inside a block there
    are none, so a line always means "another thing starts here"."""
    layout.separator(type='LINE')


def _active_settings(scene):
    """The settings the open tab shows and edits."""
    return scene.ai2b_import if scene.ai2b_tab == 'IMPORT' else scene.ai2b_settings


class AI2B_OT_reset_settings(bpy.types.Operator):
    """Reset the settings of this tab to their default values"""
    bl_idname = "ai2b.reset_settings"
    bl_label = "Reset All Settings"

    def execute(self, context):
        s = _active_settings(context.scene)

        # Geometry
        s.extrude_depth = 0.0125  # half the thickness: the panel shows 25 mm
        s.bevel_depth = 0.002
        s.bevel_text = 0.0
        s.shape_offset = 0.002
        s.text_offset = 0.0

        # Import action
        s.replace_existing = False

        # Additional Settings — Method
        s.use_geometry_nodes = True

        # Additional Settings — Scene
        s.scale = 0.001
        s.create_materials = True
        s.parent_empty = True
        s.center_artboard = True
        s.keep_overflow = False  # Skip Clipped Content on

        # Additional Settings — Conversion
        s.import_text = False  # Outline Text on
        s.outline_strokes = True

        # Additional Settings — Structure
        s.layer_collections = True
        s.keep_text_block = True
        s.groups_as_one = False  # Separate Objects on

        # Additional Settings — Resolution
        s.adaptive_resolution = True
        s.optimize_small_text = True

        # Note: ui_*_expanded (section collapse state) is UI state, not an
        # import setting — Reset intentionally leaves it alone.

        self.report({'INFO'}, "Settings reset to defaults")
        return {'FINISHED'}


class AI2B_PT_main(bpy.types.Panel):
    """The whole sidebar, as ONE panel — see _section_header for why it's
    not native subpanels. Two tabs, each with its own settings (see
    properties.py): Rebuild repeats the last design sent from Figma, Import
    brings in an SVG from disk. Same blocks in the same order as the Figma
    panel, with a line between them: Geometry > main action > Additional
    Settings > secondary actions."""

    bl_label = "Porter"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Porter"

    def draw(self, context):
        layout = self.layout
        scene = context.scene
        s = _active_settings(scene)
        importing = scene.ai2b_tab == 'IMPORT'

        _tabs(layout, scene)
        _block_line(layout)

        if not importing:
            _connection_status_row(layout)
            _block_line(layout)

        self._geometry(layout, s)
        _block_line(layout)

        if importing:
            self._import_action(layout, s)
        else:
            self._rebuild_action(layout)
        _block_line(layout)

        self._additional_settings(layout, s, importing)
        _block_line(layout)

        col = layout.column()
        col.operator("ai2b.match_fonts", icon='FILE_FONT')
        col.separator(factor=0.5)
        col.operator("ai2b.reset_settings", icon='LOOP_BACK')

    @staticmethod
    def _geometry(layout, s):
        body = _section_header(layout, s, "ui_geometry_expanded", "Geometry")
        if not body:
            return
        col = body.column()
        for prop in ("extrude_depth", "bevel_depth", "bevel_text",
                     "shape_offset", "text_offset"):
            _prop_row(col, s, f"{prop}_shown")

    @staticmethod
    def _rebuild_action(layout):
        btn = layout.column()
        btn.scale_y = 2.0
        btn.operator("ai2b.rebuild_last_push", icon='FILE_REFRESH')
        # The push is kept in memory, so this is how every session starts,
        # also with ports already in the file.
        if not listener.last_push_available():
            note = layout.row()
            note.enabled = False
            note.label(text="Nothing sent from Figma yet", icon='INFO')

    @staticmethod
    def _import_action(layout, s):
        col = layout.column()
        col.label(text=s.bl_rna.properties["replace_mode"].name)
        col.row(align=True).prop(s, "replace_mode", expand=True)
        col.separator()
        btn = col.column()
        btn.scale_y = 2.0
        op = btn.operator("ai2b.import_svg", text="Import SVG from Disk",
                          icon='IMPORT')
        op.replace = s.replace_existing

    @classmethod
    def _additional_settings(cls, layout, s, importing):
        # Collapsed by default: its defaults are the ones most people keep.
        body = _section_header(layout, s, "ui_options_expanded", "Additional Settings")
        if not body:
            return
        col = body.column()
        _gn_row(col, s)

        cls._group_header(col, "Scene")
        _prop_row(col, s, "scale_factor")
        _bool_row(col, s, "create_materials")
        _bool_row(col, s, "parent_empty")
        _bool_row(col, s, "center_artboard")
        _bool_row(col, s, "keep_overflow")

        # Not in Rebuild: Figma has already outlined the text and the strokes
        # by the time they get here, and turning these off can't undo it.
        if importing:
            cls._group_header(col, "Conversion")
            _bool_row(col, s, "import_text")
            _bool_row(col, s, "outline_strokes")

        cls._group_header(col, "Structure")
        _bool_row(col, s, "layer_collections")
        # Not in Import: only the sender marks which outlines are text, so on an
        # SVG from disk it would do nothing.
        if not importing:
            _bool_row(col, s, "keep_text_block")
        _bool_row(col, s, "groups_as_one")

        cls._group_header(col, "Resolution")
        _bool_row(col, s, "adaptive_resolution")
        _bool_row(col, s, "optimize_small_text")

    @staticmethod
    def _group_header(col, text):
        """A title with air above. No line: those separate the blocks of the
        panel (see _block_line)."""
        col.separator()
        col.label(text=text)


_CLASSES = (
    AI2B_OT_reset_settings,
    AI2B_PT_main,
)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
