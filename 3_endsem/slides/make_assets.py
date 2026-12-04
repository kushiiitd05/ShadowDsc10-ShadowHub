"""Deck assets: diagonal-bar motif, light IIIT-Delhi insignia, and a teal copy of the sensitivity histogram.

The histogram's source arrays (sens_*.npy) are not in the repository, so the slide copy only recolours the saved
figure (ultramarine bars -> IIIT-Delhi teal); its data are unchanged. Run: python make_assets.py (needs Pillow).
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
FIG = HERE.parent / "figures"
OUT = HERE / "assets"
TEAL = (31, 138, 132)          # #1F8A84
LOGO_TEAL = (63, 173, 168)     # #3FADA8


def motif(path: Path, color: tuple[int, int, int], alpha: int, size: tuple[int, int] = (1400, 1000)) -> None:
    """Parallel rounded bars at 55 degrees, staggered, clipped to the canvas (bottom-right corner motif)."""
    w, h = size
    layer = Image.new("RGBA", (w * 2, h * 2), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    bar_w, gap = 70, 64
    lengths = [520, 760, 980, 1180, 1300, 1260, 1120, 900, 680, 460]
    for i, length in enumerate(lengths):
        x0 = 520 + i * (bar_w + gap)
        y0 = h * 2 - length - (i % 3) * 40
        d.rounded_rectangle([x0, y0, x0 + bar_w, y0 + length + 400], radius=bar_w // 2, fill=(*color, alpha))
    layer = layer.rotate(-35, resample=Image.BICUBIC, center=(w, h))
    layer.crop((w // 2, h // 2, w // 2 + w, h // 2 + h)).save(path)


def recolour_histogram(src: Path, dst: Path) -> None:
    im = Image.open(src).convert("RGB")
    px = im.load()
    for y in range(im.height):
        for x in range(im.width):
            r, g, b = px[x, y]
            blueness = b - (r + g) / 2                                # the saved bars are ultramarine #1B36C4 (blueness 155.5)
            if blueness > 20 and b > r + 20 and b > g + 20:
                k = min(blueness / 155.5, 1.0)                        # keep antialiased edges as a blend towards white
                px[x, y] = tuple(int(255 * (1 - k) + c * k) for c in TEAL)
    im.save(dst)


def light_logo(src: Path, dst: Path) -> None:
    """White/light-grey bars with the teal D, for dark or teal backgrounds."""
    im = Image.open(src).convert("RGBA")
    px = im.load()
    for y in range(im.height):
        for x in range(im.width):
            r, g, b, a = px[x, y]
            if a and abs(r - g) < 12 and abs(g - b) < 12:            # a grey bar pixel
                shade = 255 - int((r / 255) * 60)                     # darker greys -> brighter white
                px[x, y] = (shade, shade, shade, a)
            elif a:                                                  # the teal D -> white on teal backgrounds
                px[x, y] = (255, 255, 255, a)
    im.save(dst)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    motif(OUT / "motif_white.png", (255, 255, 255), 255)
    motif(OUT / "motif_teal.png", LOGO_TEAL, 34)
    recolour_histogram(FIG / "fig_hist_sensitivity.png", OUT / "hist_sensitivity_teal.png")
    light_logo(FIG / "iiitd_insignia.png", OUT / "iiitd_insignia_white.png")
    print(sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
