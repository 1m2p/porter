"""Editable text: <text>/<tspan> -> TextNode, with the position/baseline
handling each sender needs (Figma puts the coordinates on the first <tspan>;
Penpot puts x/y on <text> and anchors at the ideographic baseline)."""

from __future__ import annotations

import math
from typing import List, Optional

from .model import TextNode
from .style import _element_style_dict, _resolve_style
from .xmlutil import _NUM_RE, _floats, _local
from .geometry import mat_apply, mat_mul, parse_transform


def _parse_text(el, ctm, style_dict, css, gradients, name) -> Optional[TextNode]:
    own = _element_style_dict(el, css, style_dict)
    tm = parse_transform(el.get("transform") or "")
    m = mat_mul(ctm, tm)

    # Position: Penpot puts x/y on <text>; Figma puts the
    # coordinates on the first <tspan>. The tspan y is the BASELINE of the
    # first line, which matches Blender's text-object origin.
    x = _floats(el.get("x") or "")
    y = _floats(el.get("y") or "")
    if not x or not y:
        for child in el:
            if _local(child.tag) != "tspan":
                continue
            # An EMPTY tspan doesn't anchor anything: Figma leaves one holding
            # the place of a line it exported in another <text> element (see
            # the line collection below), and taking its x would move the whole
            # block to wherever that placeholder sits.
            if not "".join(child.itertext()).strip():
                continue
            tx = _floats(child.get("x") or "")
            ty = _floats(child.get("y") or "")
            if tx and not x:
                x = tx
            if ty and not y:
                y = ty
            if x and y:
                break
    tx = x[0] if x else 0.0
    ty = y[0] if y else 0.0

    # Penpot anchors text at the IDEOGRAPHIC baseline (the descender line),
    # not the alphabetic one Blender uses as the text-object origin. Shift up
    # by a standard sans descent (~0.2 em) to land on the alphabetic baseline.
    baseline = (el.get("dominant-baseline") or own.get("dominant-baseline") or "").strip()
    try:
        raw_size = float(_NUM_RE.search(own.get("font-size", "12")).group(0))
    except (AttributeError, ValueError):
        raw_size = 12.0
    if baseline == "ideographic":
        ty -= 0.2 * raw_size

    pos = mat_apply(m, (tx, ty))

    # One line per BASELINE, not per tspan. A justified paragraph in Figma
    # comes out with one <tspan> per WORD, all of them sharing the y of their
    # line and each carrying its own x, so counting tspans turned a five-line
    # paragraph into thirty lines of one word each
    # (`tests/texto/texto_justified.svg`). Tspans that share a baseline are
    # ONE line, and their text is joined RAW: the word tspans carry their own
    # trailing space and stripping each one first glued the words together. A
    # tspan with no y of its own continues the line, which is what SVG says;
    # no export in the corpus writes one.
    #
    # And an EMPTY tspan is an empty line, not nothing. Figma splits a text
    # layer into several <text> elements (why, it doesn't say: same font, same
    # size, same colour) and leaves a placeholder tspan in the first one
    # holding the baseline of the line it moved to the second. Dropping those
    # placeholders closed the ladder up: a multi-line headline's last line
    # could be laid out as the third and land exactly on top of the line Figma
    # had exported apart. The empties at the ends are trimmed: only the ones
    # BETWEEN real lines mean a line.
    raw_lines: List[str] = []
    line_y: Optional[float] = None
    if (el.text or "").strip():
        raw_lines.append(el.text)
    for child in el:
        if _local(child.tag) == "tspan":
            cy = _floats(child.get("y") or "")
            cy = cy[0] if cy else None
            same = bool(raw_lines) and (
                cy is None or (line_y is not None and abs(cy - line_y) < 1e-6)
            )
            if same:
                raw_lines[-1] += "".join(child.itertext())
            else:
                raw_lines.append("".join(child.itertext()))
                line_y = cy
        tail = (child.tail or "").strip()
        if tail:
            raw_lines.append(tail)
            line_y = None
    lines: List[str] = [s.strip() for s in raw_lines]
    while lines and not lines[0]:
        lines.pop(0)
    while lines and not lines[-1]:
        lines.pop()
    if not lines:
        return None

    family = own.get("font-family", "").strip().strip("'\"")
    size = raw_size

    # Bake the transform's scale into the font size. The position already
    # went through the matrix, and nothing downstream scales the text object,
    # so without this a scaled text lands in the right place at the wrong
    # size. It is plain SVG semantics, not one tool's habit — a <g
    # transform="scale(2)"> around a text is enough to reach it (checked 15
    # ago, and pinned in test_parser.py). Uniform scale is the common case.
    a, b, c, d, _, _ = m
    scale_x = math.hypot(a, b)
    scale_y = math.hypot(c, d)
    size *= scale_x

    # Tracking, and the UNIT decides what the number means. Penpot writes
    # "letter-spacing: -0.4px" inside the style attribute: document units.
    # Figma writes letter-spacing="0.2em" as a presentation attribute: a
    # fraction of the BODY, so at font-size 32 it is 6.4 units per letter and
    # not 0.2. Unitless is user units (SVG), and so is any unit this does not
    # know. "normal" has no number and leaves the tracking at zero.
    spacing = 0.0
    ls = (own.get("letter-spacing", "") or "").strip()
    m_ls = _NUM_RE.search(ls) if ls else None
    if m_ls:
        value = float(m_ls.group(0))
        unit = ls[m_ls.end():].strip().lower()
        if unit == "em":
            value *= raw_size
        elif unit == "%":
            value *= raw_size / 100.0
        spacing = value * scale_x

    # The leading the design was set with, read off the baselines themselves.
    # Blender lays a paragraph out at font_size x space_line and that spacing
    # does not depend on the font (measured with four faces, including the
    # substitute one: the gap is the size, to the unit), so this number lands
    # the lines where Figma put them. Without it a subtitle set 56/70 came in
    # at 56/56, a fifth short per line.
    baselines = [_floats(c.get("y") or "")[0]
                 for c in el if _local(c.tag) == "tspan" and _floats(c.get("y") or "")]
    gaps = sorted(b - a for a, b in zip(baselines, baselines[1:]) if b > a)
    gap = gaps[len(gaps) // 2] * scale_y if gaps else None

    return TextNode(
        name=name,
        lines=lines,
        pos=pos,
        font_family=family,
        font_size=size,
        style=_resolve_style(own, gradients),
        letter_spacing=spacing,
        line_gap=gap,
    )
