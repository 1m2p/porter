"""Editable text objects: font matching/loading, and the two states a text
object can end its trip in — live FONT data, or baked to curve outlines
when "Editable Text" is off (with the missing-font safeguard: a text whose
font isn't installed stays editable so it can still be fixed later via
'Fix Missing Fonts', instead of permanently baking the wrong glyphs).
"""

from __future__ import annotations

import bpy

from .. import font_matcher
from .geometry import apply_geometry, note_granted_bevel


def load_font(family: str):
    """Family name from the SVG -> loaded Blender font, or None.
    Searches system font folders and Adobe Fonts (CoreSync) by the font's
    real internal names, and loads the file if it isn't loaded yet."""
    path = font_matcher.match(family)
    if not path:
        return None
    try:
        return bpy.data.fonts.load(path, check_existing=True)
    except RuntimeError:
        return None


class _TextMixin:
    """Composed into _Builder. Methods here assume self.settings,
    self.scale, self.tp(), self.stats, self._link(),
    self._material_for_style() and self._apply_object_geometry() from the
    base class and other mixins."""

    _GENERIC_FAMILIES = {
        "serif", "sans-serif", "monospace", "cursive", "fantasy", "system-ui",
    }

    def build_text(self, node, collection, z: float):
        tc = bpy.data.curves.new(node.name, 'FONT')
        tc.body = "\n".join(node.lines)
        tc.size = node.font_size * self.scale
        if node.letter_spacing:
            # SVG tracking in px -> Blender's advance multiplier (per em)
            tc.space_character = max(
                0.1, 1.0 + node.letter_spacing / max(node.font_size, 1e-6)
            )
        # The leading of the design, which the parser read off the baselines.
        # Blender's line height is font_size x space_line and does NOT depend on
        # the font: measured at size 100 with Bfont, Helvetica, Arial and Geneva,
        # the gap is 100 in all four. So the ratio lands the lines where they
        # were set — a subtitle at 56/70 used to come in at 56/56.
        if node.line_gap and node.font_size > 0.0:
            tc.space_line = node.line_gap / node.font_size
        em = node.font_size * self.scale
        bevel = apply_geometry(tc, self.settings, node.style, self.scale,
                               text_em=em)

        # font-family can be a fallback LIST ("sans-serif, sourcesanspro" in
        # Penpot exports): try every entry, first match wins. Generic families
        # never match by design (the matcher skips them).
        families = [f.strip().strip("'\"") for f in node.font_family.split(",")]
        families = [f for f in families if f]
        font = None
        matched = ""
        for fam in families:
            font = load_font(fam)
            if font:
                matched = fam
                break
        # For the "missing" report, name the REAL design font, not a generic
        non_generic = [f for f in families
                       if f.lower() not in self._GENERIC_FAMILIES]
        wanted = matched or (non_generic[0] if non_generic else
                             (families[0] if families else ""))
        font_missing = False
        if wanted:
            if font:
                tc.font = font
            else:
                font_missing = True
                if wanted not in self.stats.missing_fonts:
                    self.stats.missing_fonts.append(wanted)
                self.stats.warnings.append(
                    f"Font '{wanted}' not found on this system — text "
                    f"'{node.lines[0][:24]}' uses the default font. Add the "
                    f"font to Blender, then press '{font_matcher.MATCH_FONTS_LABEL}' "
                    "in the panel."
                )

        obj = bpy.data.objects.new(node.name, tc)
        # Alignment, when the sender told us (a plain SVG import never does).
        # Blender aligns each line about the object's ORIGIN, so the origin
        # has to move to the anchor the alignment implies: the centre of the
        # layer box, or its right edge. Without the box there is no anchor
        # and the text stays where the first line's pen put it.
        anchor = node.pos
        align = getattr(node, "align", "left")
        box = getattr(node, "box", None)
        if box is not None and align in ("center", "right"):
            tc.align_x = 'CENTER' if align == "center" else 'RIGHT'
            anchor = (((box[0] + box[2]) / 2.0) if align == "center" else box[2],
                      node.pos[1])
        x, y = self.tp(anchor)
        obj.location = (x, y, z)
        obj["ai2b_font_family"] = node.font_family  # keep the intent for later passes
        if font_missing:
            obj["ai2b_font_missing"] = True

        if self.settings.create_materials:
            mat = self._material_for_style(node.style)
            if mat:
                tc.materials.append(mat)
        # GN over live FONT: not yet validated against live text; if it
        # misbehaves, this is the per-type valve to pull.
        gn_bevel = self._apply_object_geometry(obj, node.style, text_em=em)
        note_granted_bevel(obj, bevel if gn_bevel is None else gn_bevel)
        # Same rule as outlined text: a text is never cut in
        # half, so with "Keep overflow" off it keeps its whole glyphs and loses
        # its Boolean. Live text used to be the exception, and not by decision:
        # the clip is skipped from a footprint, a FONT has no glyph geometry
        # until Blender lays it out, and with no footprint the safe answer was
        # to keep the mask. So the same screen came in with masked text through
        # "Outline text" off and clean through on. The overhang a
        # mask would remove is one glyph; what it costs is the solver eating the
        # counters of the ones it keeps (BACKLOG, ALTA).
        #
        # And with the toggle ON, where the mask is the point, only what really
        # reaches the edge should carry one. That is decided at the END of the
        # build and not here (structure._settle_late_clips): a FONT has no glyph
        # geometry until Blender lays it out, and the estimate is not good
        # enough to stand in for it — it assumes an average advance of 0.62 em
        # per character and comes out 1.1 to 1.75 times too wide on a real port,
        # so every headline that fills its frame looked like it overflowed. No
        # footprint is the signal for that: it means "ask me later".
        self._link(obj, collection,
                   needs_clip=bool(getattr(self.settings, "keep_overflow", True)))
        self.text_objects.append((obj, node.style, em))
        self.stats.texts += 1
        return obj

    def _convert_texts_to_outlines(self):
        """Editable Text disabled: bake text objects into curve outlines,
        like Figma's 'Outline text'. Texts whose font is missing stay
        editable so 'Fix Missing Fonts' can still fix them — converting
        them would bake the wrong glyphs permanently."""
        objs = [obj for obj, _, _ in self.text_objects
                if not obj.get("ai2b_font_missing")]
        skipped = len(self.text_objects) - len(objs)
        if skipped:
            self.stats.warnings.append(
                f"{skipped} text(s) kept editable despite 'Outline Text' being on: "
                "their font is missing, converting now would bake wrong outlines."
            )
        if not objs:
            return
        for obj in bpy.context.selected_objects:
            obj.select_set(False)
        for obj in objs:
            obj.select_set(True)
        self.context.view_layer.objects.active = objs[0]
        try:
            bpy.ops.object.convert(target='CURVE')
        except RuntimeError as exc:
            self.stats.warnings.append(f"Text-to-outlines conversion failed: {exc}")
            return
        # convert() replaces the curve data; re-apply geometry settings.
        # Still text geometrically (glyph outlines with counters), so it
        # keeps the text treatment: no offset, tight bevel cap by em.
        # In GN mode the modifier survives the convert (it lives on the
        # object); re-running refreshes its inputs for the new curve data.
        for obj, style, em in self.text_objects:
            if obj.type == 'CURVE':
                # The granted bevel changes here, and by a lot: a live FONT
                # has no splines to measure, so it was capped by a fraction
                # of the em, and now the real glyph outlines are there to
                # measure. The stacking runs after this for that reason.
                bevel = apply_geometry(obj.data, self.settings, style,
                                       self.scale, text_em=em)
                gn_bevel = self._apply_object_geometry(obj, style, text_em=em)
                note_granted_bevel(obj, bevel if gn_bevel is None else gn_bevel)
