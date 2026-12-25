# Add-on preferences: the technical side of the Live Link lives here, out of
# the artist-facing sidebar ("listening on port 8787" is too technical
# for the main panel; Preferences is where people expect that kind of thing).

import bpy
from bpy.props import EnumProperty

from . import listener


def _on_connection_toggle(self, _context):
    """Off/On is a real, persisted preference now — not the
    old session-only pause that came back on every Blender restart. Which
    port it uses is no longer anyone's choice: start_first_available()
    silently picks the first free one in listener.PORT_RANGE, so there's
    nothing left here to configure beyond on or off."""
    if self.connection_enabled == 'ON':
        listener.start_first_available()
    else:
        listener.stop()


class AI2B_Preferences(bpy.types.AddonPreferences):
    # Must match the addon package name (works both as Extension and legacy)
    bl_idname = __package__

    connection_enabled: EnumProperty(
        name="Connection with Figma",
        description="Lets the Figma plugin send designs to Blender",
        items=(
            ('OFF', "Off", "Figma can't find Blender"),
            ('ON', "On", "Needs Allow Online Access, in Preferences > System"),
        ),
        default='ON',
        update=_on_connection_toggle,
    )

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        row = layout.row()
        row.prop(self, "connection_enabled", expand=True)

        col = layout.column()
        col.scale_y = 0.8
        if listener.is_running():
            col.label(text=listener.tech_status(), icon='CHECKMARK')
        elif self.connection_enabled == 'OFF':
            col.label(text="Connection off.", icon='PAUSE')
        elif listener.error_text():
            lines = listener.error_lines(
                context.region.width, context.preferences.system.ui_scale)
            for i, line in enumerate(lines):
                col.label(text=line, icon='BLANK1' if i else 'ERROR')
        else:
            col.label(text="Starting…", icon='PAUSE')


def is_connection_enabled() -> bool:
    """Whether the user wants the connection on (default: on, same as a
    fresh install) — read with a fallback for early startup or the test
    harness, where preferences may not be reachable yet."""
    try:
        prefs = bpy.context.preferences.addons[__package__].preferences
        return prefs.connection_enabled == 'ON'
    except Exception:
        return True


_classes = (AI2B_Preferences,)


def register():
    for cls in _classes:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(_classes):
        bpy.utils.unregister_class(cls)
