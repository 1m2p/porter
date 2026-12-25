import traceback

import bpy
from bpy.props import BoolProperty, StringProperty
from bpy_extras.io_utils import ImportHelper

from .core import svg_parser, build, font_matcher
from .core.payload import SettingsOverlay


def _popup_missing_fonts(context, fonts):
    def draw(menu, _context):
        col = menu.layout.column()
        col.label(text="These fonts are not installed on this system:")
        for f in fonts:
            col.label(text=f"    {f}", icon='FILE_FONT')
        col.separator()
        col.label(text="Affected texts use the default font for now.")
        col.label(text="Add the missing font(s) to Blender, then press")
        col.label(text=f"'{font_matcher.MATCH_FONTS_LABEL}' in the Porter panel.")

    context.window_manager.popup_menu(draw, title="Missing Fonts", icon='ERROR')


class AI2B_OT_import_svg(bpy.types.Operator, ImportHelper):
    """Import an SVG file, structured and ready to animate"""

    bl_idname = "ai2b.import_svg"
    bl_label = "Import SVG"
    bl_options = {'REGISTER', 'UNDO'}

    filename_ext = ".svg"
    filter_glob: StringProperty(default="*.svg", options={'HIDDEN'})

    # Update / Add a Copy in the panel: Update replaces the previous import of
    # the same file.
    replace: BoolProperty(default=False, options={'HIDDEN'})

    def execute(self, context):
        settings = SettingsOverlay(
            context.scene.ai2b_import, {"replace_existing": self.replace}
        )
        try:
            with open(self.filepath, "r", encoding="utf-8") as f:
                svg_text = f.read()
            doc = svg_parser.parse_svg(svg_text, name=bpy.path.basename(self.filepath))
            doc.key = self.filepath  # re-importing the same file replaces it
            stats = build.build_document(doc, settings, context)
        except Exception:
            traceback.print_exc()
            self.report(
                {'ERROR'},
                "Import failed — see the system console for details.",
            )
            return {'CANCELLED'}

        # Report by NAME, not by count: people recognize their frames,
        # not how many shapes Blender counted inside them.
        msg = f"Imported: {', '.join(stats.parents) if stats.parents else doc.name}"
        if stats.texts == 0 and settings.import_text:
            print(
                "[Porter] No live text found in this SVG. If you expected "
                "editable text, re-export it with the text left as text "
                "(in Figma, with \'Outline text\' off). Note that fonts "
                "served by the design tool rather than installed on this "
                "system are usually outlined on export, for licensing."
            )
        if stats.warnings:
            msg += stats.warning_summary()
            for w in stats.warnings:
                print(f"[Porter] {w}")
        if stats.missing_fonts:
            _popup_missing_fonts(context, stats.missing_fonts)
            self.report(
                {'WARNING'},
                msg + f" — missing fonts: {', '.join(stats.missing_fonts)}. "
                f"Add them to Blender, then use '{font_matcher.MATCH_FONTS_LABEL}'.",
            )
        else:
            self.report({'INFO'}, msg)
        return {'FINISHED'}


class AI2B_OT_match_fonts(bpy.types.Operator):
    """Rescan available fonts in Blender and replace all default texts
    automatically (you need to add the missing fonts to Blender first)"""

    bl_idname = "ai2b.match_fonts"
    bl_label = font_matcher.MATCH_FONTS_LABEL
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        font_matcher.get_index(refresh=True)  # fonts may have just been installed
        fixed, still_missing = 0, []
        for obj in context.scene.objects:
            family = obj.get("ai2b_font_family")
            if not family or obj.type != 'FONT':
                continue
            if not obj.get("ai2b_font_missing"):
                continue
            # font-family can be a fallback list; try every entry (generic
            # families never match, the matcher skips them)
            families = [f.strip().strip("'\"") for f in family.split(",") if f.strip()]
            font = None
            for fam in families:
                font = build.load_font(fam)
                if font:
                    break
            if font:
                obj.data.font = font
                del obj["ai2b_font_missing"]
                fixed += 1
            else:
                generic = {"serif", "sans-serif", "monospace", "cursive",
                           "fantasy", "system-ui"}
                non_gen = [f for f in families if f.lower() not in generic]
                name = non_gen[0] if non_gen else (families[0] if families else "?")
                if name not in still_missing:
                    still_missing.append(name)

        if fixed and not still_missing:
            self.report({'INFO'}, f"Fixed {fixed} text object(s). All fonts matched.")
        elif fixed:
            self.report(
                {'WARNING'},
                f"Fixed {fixed}, still missing: {', '.join(still_missing)}",
            )
        elif still_missing:
            _popup_missing_fonts(context, still_missing)
            self.report({'WARNING'}, f"Still missing: {', '.join(still_missing)}")
        else:
            self.report({'INFO'}, "No texts with missing fonts in this scene.")
        return {'FINISHED'}


_classes = (AI2B_OT_import_svg, AI2B_OT_match_fonts)


def register():
    for cls in _classes:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(_classes):
        bpy.utils.unregister_class(cls)
