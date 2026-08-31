"""One palette for annotation classes, with distinct colors guaranteed.

Class colors were assigned as ``palette[i % len(palette)]`` in two places that
each kept their own copy of the palette (the Classify tab's color picker and
the annotator launcher). Three ways that produced two classes with the same
color:

* the modulo wraps, so class 11 gets class 1's color;
* the old palette held ``#00FF00`` and ``#008000`` — two greens a fifth of the
  way apart in the list, so any set of 9+ classes showed a duplicate-looking
  pair (this is what made apoptotic and prophase both read as green);
* a color remembered for one class by name could equal the index-default of
  another, since the two are computed independently.

A duplicate color is not cosmetic here. Class color is the only thing
distinguishing one annotated cell from another in the napari canvas, so two
classes sharing one makes the overlay lie about what has been labeled.

:func:`assign_distinct_colors` is the single entry point. It never returns the
same color twice.
"""

from __future__ import annotations

import colorsys

# Twenty perceptually distinct colors (Sasha Trubetskoy's list, which is
# selected for exactly this). Ordered so the first handful are also distinct
# from each other in grayscale and to the common forms of color blindness.
DISTINCT_PALETTE: tuple[str, ...] = (
    "#E6194B",  # red
    "#3CB44B",  # green
    "#4363D8",  # blue
    "#F58231",  # orange
    "#911EB4",  # purple
    "#42D4F4",  # cyan
    "#F032E6",  # magenta
    "#BFEF45",  # lime
    "#FABED4",  # pink
    "#469990",  # teal
    "#9A6324",  # brown
    "#FFE119",  # yellow
    "#DCBEFF",  # lavender
    "#800000",  # maroon
    "#AAFFC3",  # mint
    "#808000",  # olive
    "#FFD8B1",  # apricot
    "#000075",  # navy
    "#A9A9A9",  # grey
    "#000000",  # black
)


def _normalize(color: str | None) -> str | None:
    """Upper-case ``#RRGGBB``, or None if it isn't a hex color.

    Normalising matters because comparison is what enforces uniqueness: a
    picker returning ``#00ff00`` and a saved file holding ``#00FF00`` are the
    same color and must collide.
    """
    if not color:
        return None
    text = str(color).strip()
    if not text.startswith("#"):
        text = f"#{text}"
    if len(text) == 4:  # #RGB shorthand
        text = "#" + "".join(ch * 2 for ch in text[1:])
    if len(text) != 7:
        return None
    try:
        int(text[1:], 16)
    except ValueError:
        return None
    return text.upper()


def generated_color(index: int) -> str:
    """A distinct color beyond the palette, for very large class sets.

    Walks hue by the golden angle so successive values land far apart instead
    of shading into each other, and alternates value/saturation so the cycle
    does not repeat once hue wraps.
    """
    hue = (index * 0.618033988749895) % 1.0
    saturation = 0.55 + 0.35 * ((index // 3) % 2)
    value = 0.95 - 0.30 * ((index // 2) % 2)
    r, g, b = colorsys.hsv_to_rgb(hue, saturation, value)
    return f"#{int(r * 255):02X}{int(g * 255):02X}{int(b * 255):02X}"


def assign_distinct_colors(class_names, existing: dict[str, str] | None = None) -> dict[str, str]:
    """Map every class to a color, with no color used twice.

    ``existing`` (saved annotation colors, or the user's picks in the Classify
    tab) is honored in order. The FIRST class claiming a color keeps it; a
    later class asking for the same one is moved to the next free color, since
    silently leaving two classes identical is what this function exists to
    prevent. Classes with no entry take the first unused palette color, then
    generated ones once the palette is exhausted.

    Order of ``class_names`` therefore decides who wins a contested color.
    That is stable for a given class list, which is what keeps colors from
    shuffling between sessions.
    """
    existing = existing or {}
    assigned: dict[str, str] = {}
    used: set[str] = set()

    def _claim(name: str, color: str) -> None:
        assigned[name] = color
        used.add(color)

    # Pass 1: honor requested colors that are still free.
    deferred: list[str] = []
    for name in class_names:
        if name in assigned:
            continue  # duplicate name in the input; first wins
        wanted = _normalize(existing.get(name))
        if wanted is not None and wanted not in used:
            _claim(name, wanted)
        else:
            deferred.append(name)

    # Pass 2: everything without a usable color takes the next free one.
    for name in deferred:
        if name in assigned:
            continue
        for color in DISTINCT_PALETTE:
            if color not in used:
                _claim(name, color)
                break
        else:
            index = len(used)
            color = generated_color(index)
            while color in used:
                index += 1
                color = generated_color(index)
            _claim(name, color)

    return assigned


def find_duplicate_colors(colors: dict[str, str]) -> dict[str, list[str]]:
    """Return ``{color: [class names]}`` for any color used more than once.

    Reported rather than silently corrected where the user chose the colors
    themselves — overriding a deliberate pick would be its own surprise.
    """
    by_color: dict[str, list[str]] = {}
    for name, color in colors.items():
        key = _normalize(color)
        if key is None:
            continue
        by_color.setdefault(key, []).append(name)
    return {color: names for color, names in by_color.items() if len(names) > 1}
