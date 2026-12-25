# Porter — push Figma designs
# (or import SVG) into Blender, structured and ready to animate.
# See CLAUDE.md at project root for context.

# Legacy bl_info so the addon also works when installed the old way
# (Preferences > Add-ons > Install). As an Extension, the manifest wins.
bl_info = {
    "name": "Porter",
    "author": "Pit",
    "version": (1, 0, 0),
    "blender": (4, 2, 0),
    "location": "3D View > Sidebar (N) > Porter",
    "description": "Push Figma/Penpot designs into Blender as structured, animatable geometry",
    "category": "Import-Export",
}

from . import properties, preferences, operator_import, listener, panel

_modules = (properties, preferences, operator_import, listener, panel)


def register():
    for mod in _modules:
        mod.register()


def unregister():
    for mod in reversed(_modules):
        mod.unregister()
