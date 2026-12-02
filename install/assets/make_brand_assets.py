"""Regenerate the installer's brand assets (icon, header logo, splash screen).

The outputs are committed, so the installer build never needs Pillow or fonts.
Run this only when changing the artwork:

    pip install pillow numpy
    python install/assets/make_brand_assets.py --font-dir <dir with Inter-*.ttf>

Inter (SIL OFL 1.1) is at https://github.com/rsms/inter/releases; the TTFs are
under ``extras/ttf/`` in the release zip. Only rendered pixels are committed,
never the font files -- the one exception is the app's Latin-subset Inter woff2 set in
``bfs2/ui/static/fonts/`` (with its OFL.txt), which the Streamlit UI serves itself.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

ASSETS = Path(__file__).resolve().parent
# The app's favicon, which is also the taskbar/window icon of its app window.
APP_ICON = ASSETS.parents[1] / "bfs2" / "ui" / "streamlit_app" / "assets" / "bfs2_icon.png"

# Fluorescence-on-dark palette: the look of a nuclear stain on a confocal image.
# Mirrored as tk colours in install/bfs2_installer.py (BRAND_* constants).
NAVY = (8, 20, 40)
INDIGO = (30, 41, 99)
CYAN = (34, 211, 238)
TEAL = (45, 212, 191)
MAGENTA = (232, 121, 249)
MUTED = (148, 163, 184)
WHITE = (241, 245, 249)

SS = 4  # supersampling factor for anti-aliased edges


def _vertical_gradient(size: tuple[int, int], top, bottom) -> Image.Image:
    w, h = size
    col = Image.new("RGB", (1, h))
    for y in range(h):
        t = y / max(h - 1, 1)
        col.putpixel((0, y), tuple(round(a + (b - a) * t) for a, b in zip(top, bottom, strict=True)))
    return col.resize((w, h))


def _tissue_labels(n: int, t: int, frame: int, rng: np.random.Generator) -> tuple[np.ndarray, int, int]:
    """A Voronoi tissue of ~n*n cells on a t*t grid, as one frame of a time series.

    Seeds sit on a jittered grid and drift a little per frame. The tracked cell
    is the one nearest the centre; on the last frame it divides into two
    daughters, which are returned as (tracked_label, daughter_label).
    """
    step = t / n
    base = [((i + 0.5) * step, (j + 0.5) * step) for j in range(n) for i in range(n)]
    jitter = rng.uniform(-0.28, 0.28, size=(len(base), 2)) * step
    drift = rng.uniform(-0.06, 0.06, size=(len(base), 2)) * step * frame
    seeds = np.array(base) + jitter + drift
    tracked = int(np.argmin(((seeds - t / 2) ** 2).sum(axis=1)))
    # The tracked cell moves diagonally over time, so its track leans in the stack.
    seeds[tracked] = (t * (0.40 + 0.06 * frame), t * (0.44 + 0.03 * frame))
    # Clear the neighbourhood so the tracked cell is the biggest in the tissue.
    near = ((seeds - seeds[tracked]) ** 2).sum(axis=1) < (0.95 * step) ** 2
    near[tracked] = False
    seeds[near] = -10 * t  # parked far off-grid: never the nearest seed
    daughter = -1
    if frame == 2:
        mother = seeds[tracked].copy()
        # Split along the screen's horizontal, (+u, -v), so the fork opens sideways.
        seeds[tracked] = mother - (0.32 * step, -0.32 * step)
        seeds = np.vstack([seeds, mother + (0.32 * step, -0.32 * step)])
        daughter = len(seeds) - 1
    yy, xx = np.mgrid[0:t, 0:t] + 0.5
    d2 = (xx[..., None] - seeds[:, 0]) ** 2 + (yy[..., None] - seeds[:, 1]) ** 2
    return np.argmin(d2, axis=2), tracked, daughter


# Muted label colours for the untracked cells, like a label overlay at low opacity.
TISSUE = [(52, 72, 150), (78, 58, 140), (40, 96, 132), (92, 72, 168), (58, 84, 120), (70, 50, 118)]


def _render_frame(labels: np.ndarray, tracked: int, daughter: int, line: int, shade: float) -> Image.Image:
    """Colour a label image and draw the segmentation boundaries in white.

    ``shade`` dims the tissue of older frames; the tracked cell stays at full
    brightness in every frame so the track reads through the whole stack.
    """
    rgb = (np.array(TISSUE, dtype=np.float64)[labels % len(TISSUE)] * shade).astype(np.uint8)
    rgb[labels == tracked] = CYAN
    if daughter >= 0:
        rgb[labels == daughter] = MAGENTA
    edge = np.zeros(labels.shape, dtype=bool)
    edge[:-1, :] |= labels[:-1, :] != labels[1:, :]
    edge[:, :-1] |= labels[:, :-1] != labels[:, 1:]
    img = Image.fromarray(rgb, "RGB").convert("RGBA")
    boundary = Image.fromarray((edge * 255).astype(np.uint8), "L").filter(ImageFilter.MaxFilter(line))
    rim = tuple(int(c * shade) for c in WHITE) + (255,)
    img.paste(rim, (0, 0), boundary)
    # Outer rim of the slice.
    ImageDraw.Draw(img).rectangle((0, 0, img.width - 1, img.height - 1), outline=rim, width=line)
    return img


def _centroid(labels: np.ndarray, label: int) -> tuple[float, float]:
    ys, xs = np.nonzero(labels == label)
    return float(xs.mean()), float(ys.mean())


def draw_mark(size: int, *, plate: bool = True) -> Image.Image:
    """The BFS2 mark: three segmented tissue frames stacked in time, one cell tracked
    through them and dividing in the last frame. ``plate=False`` omits the
    rounded-square background, for drawing the stack straight onto another image."""
    s = size * SS
    mark = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    mask = Image.new("L", (s, s), 0)
    if plate:
        ImageDraw.Draw(mask).rounded_rectangle((0, 0, s - 1, s - 1), radius=int(s * 0.23), fill=255)
        mark.paste(_vertical_gradient((s, s), INDIGO, NAVY).convert("RGBA"), (0, 0), mask)
    else:
        mask.paste(255, (0, 0, s, s))

    small = size <= 32
    n = 3 if small else 5  # fewer, larger cells so a 16px icon still reads as tissue
    u = s / 100
    t = int(s * 0.62)  # texture edge, before the isometric squash
    line = max(int(t / (40 if small else 90)) | 1, 3)
    # 2:1 isometric diamonds spaced further apart than they are tall, so each
    # frame's centre -- where the tracked cell is -- shows below the one above.
    half_w, half_h = 31 * u, 15.5 * u
    thick = 3 * u  # slab thickness
    top_y = [60 * u, 36 * u, 12 * u]  # frame 0 at the bottom, frame 2 on top
    cx = 50 * u

    # Same tissue in every frame: one seed for the jitter, only the drift differs.
    frames = [_tissue_labels(n, t, f, np.random.default_rng(11)) for f in range(3)]

    art = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    track: list[tuple[float, float]] = []
    daughters: tuple[float, float] | None = None
    for f, ((labels, tracked, daughter), y0) in enumerate(zip(frames, top_y, strict=True)):
        # Dim the older frames so time reads bottom-to-top.
        shade = (0.55, 0.78, 1.0)[f]
        tex = _render_frame(labels, tracked, daughter, line, shade)

        # Map texture (u, v) -> screen: (0,0) top corner, u to the right, v to the left.
        def to_screen(px: float, py: float, y0: float = y0) -> tuple[float, float]:
            a, b = px / t, py / t
            return cx + (a - b) * half_w, y0 + (a + b) * half_h

        # PIL's AFFINE maps OUTPUT pixels back to input pixels, so invert.
        # x - cx = (a - b) hw, y - y0 = (a + b) hh  =>  a = ((x-cx)/hw + (y-y0)/hh) / 2
        coeffs = (
            t / (2 * half_w),
            t / (2 * half_h),
            t * (-cx / (2 * half_w) - y0 / (2 * half_h)),
            -t / (2 * half_w),
            t / (2 * half_h),
            t * (cx / (2 * half_w) - y0 / (2 * half_h)),
        )
        face = tex.transform((s, s), Image.AFFINE, coeffs, resample=Image.BILINEAR, fillcolor=(0, 0, 0, 0))
        diamond = Image.new("L", (s, s), 0)
        corners = [to_screen(0, 0), to_screen(t, 0), to_screen(t, t), to_screen(0, t)]
        ImageDraw.Draw(diamond).polygon(corners, fill=255)
        face.putalpha(diamond)

        # Slab sides: two darker parallelograms under the front edges.
        side = ImageDraw.Draw(art)
        left, bottom, right = corners[3], corners[2], corners[1]
        side.polygon(
            [left, bottom, (bottom[0], bottom[1] + thick), (left[0], left[1] + thick)],
            fill=tuple(int(c * shade * 0.55) for c in INDIGO) + (255,),
        )
        side.polygon(
            [bottom, right, (right[0], right[1] + thick), (bottom[0], bottom[1] + thick)],
            fill=tuple(int(c * shade * 0.35) for c in INDIGO) + (255,),
        )
        art.alpha_composite(face)

        track.append(to_screen(*_centroid(labels, tracked)))
        if daughter >= 0:
            daughters = to_screen(*_centroid(labels, daughter))

    # The track: a glowing polyline through the tracked cell of every frame,
    # forking into the two daughters on the last one.
    glow = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    w = max(int((4.5 if small else 1.8) * u), 2)
    segments = [(track[0], track[1]), (track[1], track[2])]
    if daughters is not None:
        segments.append((track[1], daughters))
    for a, b in segments:
        gd.line((a, b), fill=(*TEAL, 200), width=w * 3)
    art.alpha_composite(glow.filter(ImageFilter.GaussianBlur(w)))
    d = ImageDraw.Draw(art)
    for a, b in segments:
        d.line((a, b), fill=(*TEAL, 255), width=w)
    r = (5.0 if small else 2.4) * u
    for x, y in track + ([daughters] if daughters else []):
        d.ellipse((x - r, y - r, x + r, y + r), fill=(*WHITE, 255))
        d.ellipse((x - r * 0.55, y - r * 0.55, x + r * 0.55, y + r * 0.55), fill=(*TEAL, 255))

    clipped = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    clipped.paste(art, (0, 0), ImageChops.multiply(mask, art.getchannel("A")))
    mark.alpha_composite(clipped)
    return mark.resize((size, size), Image.LANCZOS)


def _font(font_dir: Path | None, weight: str, size: int) -> ImageFont.FreeTypeFont:
    if font_dir is not None:
        return ImageFont.truetype(str(font_dir / f"Inter-{weight}.ttf"), size)
    return ImageFont.truetype("DejaVuSans-Bold.ttf" if weight in ("Bold", "SemiBold") else "DejaVuSans.ttf", size)


def draw_splash(font_dir: Path | None) -> Image.Image:
    """Shown by the PyInstaller bootloader while the one-file exe unpacks."""
    w, h = 600, 340
    img = _vertical_gradient((w, h), INDIGO, NAVY).convert("RGBA")
    # The stack again, large and faint, bleeding off the right edge.
    ghost = draw_mark(340, plate=False)
    ghost.putalpha(ghost.getchannel("A").point(lambda a: a * 30 // 100))
    img.alpha_composite(ghost, (395, 10))

    img.alpha_composite(draw_mark(112), (48, 70))
    d = ImageDraw.Draw(img)
    d.text((184, 78), "BFS2", font=_font(font_dir, "Bold", 64), fill=WHITE)
    d.text((188, 152), "Installer", font=_font(font_dir, "Medium", 22), fill=CYAN)
    d.multiline_text(
        (48, 212),
        "3D nuclei and cell segmentation, feature extraction,\nclassification, and tracking workflow app",
        font=_font(font_dir, "Regular", 16),
        fill=MUTED,
        spacing=6,
    )
    # The bootloader draws its status text at text_pos (see build_installer.py).
    d.line((48, 272, w - 48, 272), fill=(*INDIGO, 255), width=1)
    return img.convert("RGB")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--font-dir", type=Path, default=None, help="Directory holding Inter-*.ttf")
    args = parser.parse_args()

    # Each size is drawn on its own: the small ones use fewer, bigger cells and
    # thicker lines, which a downscale of the 256 px art cannot give them.
    sizes = (16, 24, 32, 48, 64, 128, 256)
    icons = [draw_mark(n) for n in sizes]
    icons[-1].save(ASSETS / "bfs2.ico", sizes=[(n, n) for n in sizes], append_images=icons[:-1])
    draw_mark(64).save(ASSETS / "bfs2_logo_64.png")
    draw_splash(args.font_dir).save(ASSETS / "splash.png")
    APP_ICON.parent.mkdir(parents=True, exist_ok=True)
    draw_mark(128).save(APP_ICON)
    print(f"Wrote bfs2.ico, bfs2_logo_64.png, splash.png to {ASSETS} and {APP_ICON}")


if __name__ == "__main__":
    main()
