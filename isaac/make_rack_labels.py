"""The printed row / column labels of the rack (v9): one PNG per label, A..E for the rows, 1..10
for the columns, black on white, in isaac/rack_labels/. grasp_mujoco.add_rack_labels lays them
flat around the rack, as printed on the tray the rack stands in. Committed, so that the
recorders need no font; rerun only to change them.

    uv run --no-project --with pillow python isaac/make_rack_labels.py
"""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).parent / "rack_labels"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
PX = 128


def main() -> None:
    OUT.mkdir(exist_ok=True)
    font = ImageFont.truetype(FONT, 100)
    for text in [*"ABCDE", *(str(c) for c in range(1, 11))]:
        im = Image.new("RGB", (PX, PX), (245, 245, 240))
        d = ImageDraw.Draw(im)
        left, top, right, bottom = d.textbbox((0, 0), text, font=font)
        scale = min(1.0, (PX - 12) / (right - left))  # "10" is narrower than the square
        if scale < 1.0:
            font_n = ImageFont.truetype(FONT, int(100 * scale))
            left, top, right, bottom = d.textbbox((0, 0), text, font=font_n)
        else:
            font_n = font
        d.text(((PX - (right - left)) / 2 - left, (PX - (bottom - top)) / 2 - top), text, font=font_n, fill=(15, 15, 15))
        im.save(OUT / f"{text}.png")
    print("labels in", OUT)


if __name__ == "__main__":
    main()
