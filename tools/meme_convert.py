"""
Meme converter for the 7.3" Spectra 6 e-paper frame (GDEP073E01, 800x480).

Turns ordinary images (jpg/png/webp/gif first frame) into the panel's native
4-bit format (2 pixels per byte, left pixel in the high nibble, row-major,
192000 bytes) and writes the hosted site + firmware fallback files.

Usage:
  python tools/meme_convert.py                     # uses the default folders below
  python tools/meme_convert.py --start 2026-12-25 --orientation landscape

Input folders:
  (in site/memes/ on the PC, memes/ in the GitHub repo)
  memes/daily/      one meme per day, in filename order (001_cat.jpg, 002_...)
  memes/focus.json  optional {"001.jpg": [0.4, 0.5]}: crop that meme to fill the screen around this point
  memes/special/    date-pinned memes, named MM-DD.ext (every year) or YYYY-MM-DD.ext (once),
                    or for a weekday: monday.ext, monday-2.ext, ... (several take turns, week by week)
                    Order of priority: exact date, yearly date, weekday, daily list.

Output:
  site/manifest.json, site/d/0000.bin ..., site/s/<date>.bin   -> upload to static hosting
  site/preview/*.png                                          -> how it will look on the panel
  firmware/data/fallback/*.bin                                -> offline backups baked into flash
  firmware/data/sys/setup.bin, nowifi.bin                     -> system screens
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from datetime import date
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageOps

W, H = 800, 480
FRAME_BYTES = W * H // 2

# Index order -> (ideal RGB for text screens, native panel code, approximate real panel RGB for photos and previews)
PALETTE = [
    ("black",  (0, 0, 0),       0x0, (30, 30, 35)),
    ("white",  (255, 255, 255), 0x1, (220, 220, 210)),
    ("yellow", (255, 255, 0),   0x2, (225, 200, 30)),
    ("red",    (255, 0, 0),     0x3, (170, 30, 30)),
    ("blue",   (0, 0, 255),     0x5, (40, 70, 160)),
    ("green",  (0, 255, 0),     0x6, (50, 120, 70)),
]

ROOT = Path(__file__).resolve().parent.parent
# The same script runs on the PC (project folder with site/ inside) and on GitHub (the repo IS the site folder).
SITE = ROOT / "site" if (ROOT / "site").is_dir() else ROOT
MEMES = SITE / "memes"
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp"}
SPECIAL_RE = re.compile(r"^(\d{4}-)?\d{2}-\d{2}$")
WEEKDAY_RE = re.compile(r"^(monday|tuesday|wednesday|thursday|friday|saturday|sunday)(-[\w-]+)?$")


def palette_image(column: int) -> Image.Image:
    flat = []
    for entry in PALETTE:
        flat += entry[column]
    flat += list(PALETTE[0][column]) * (256 - len(PALETTE))
    p = Image.new("P", (1, 1))
    p.putpalette(flat)
    return p


PAL_IMG = palette_image(1)    # ideal colours: text screens and the test pattern
REAL_IMG = palette_image(3)   # what the panel really shows: photos, with far less coloured grain


def prepare(img: Image.Image, orientation: str, fit: str, saturation: float, contrast: float,
            focus: tuple[float, float] = (0.5, 0.5)) -> Image.Image:
    """Resize/letterbox to the panel and boost colours (the panel is muted)."""
    img = ImageOps.exif_transpose(img)
    if getattr(img, "is_animated", False):
        img.seek(0)
    img = img.convert("RGBA")
    bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
    img = Image.alpha_composite(bg, img).convert("RGB")

    tw, th = (W, H) if orientation == "landscape" else (H, W)
    if fit == "fill":
        img = ImageOps.fit(img, (tw, th), Image.LANCZOS, centering=centering(img.size, (tw, th), focus))
    else:
        img = ImageOps.pad(img, (tw, th), Image.LANCZOS, color=(255, 255, 255))

    img = ImageEnhance.Color(img).enhance(saturation)
    img = ImageEnhance.Contrast(img).enhance(contrast)
    img = img.filter(ImageFilter.UnsharpMask(radius=1.2, percent=80, threshold=2))  # keeps meme text crisp

    if orientation == "portrait":
        # Panel turned on its side. If memes come out upside down on the frame, use the other --portrait-rot.
        img = img.rotate(PORTRAIT_ROT, expand=True)
    return shift(img)


def centering(size, target, focus) -> tuple[float, float]:
    """Turn "keep this point (0..1, 0..1) in the middle" into ImageOps.fit's centering value."""
    scale = max(target[0] / size[0], target[1] / size[1])
    out = []
    for s, t, f in zip(size, target, focus):
        crop = t / scale
        spare = s - crop
        out.append(min(1.0, max(0.0, (f * s - crop / 2) / spare)) if spare > 0.5 else 0.5)
    return tuple(out)


def shift(img: Image.Image) -> Image.Image:
    """Nudge the picture along the panel's long side so it sits centred in the printed window.
    SHIFT_PX > 0 moves it towards the green-bar end of the test pattern (native x+), 1 px = 0.2 mm."""
    if not SHIFT_PX:
        return img
    out = Image.new("RGB", img.size, "white")
    out.paste(img, (SHIFT_PX, 0))
    return out


def quantize(img: Image.Image) -> Image.Image:
    return img.quantize(palette=PAL_IMG, dither=Image.Dither.FLOYDSTEINBERG)


def quantize_photo(img: Image.Image) -> Image.Image:
    """Squeeze the picture into the panel's real black..white range, then mix it from the panel's real colours."""
    black, white = PALETTE[0][3], PALETTE[1][3]
    img = Image.merge("RGB", [ch.point([round(lo + (hi - lo) * v / 255) for v in range(256)])
                              for ch, lo, hi in zip(img.split(), black, white)])
    return img.quantize(palette=REAL_IMG, dither=Image.Dither.FLOYDSTEINBERG)


def pack(q: Image.Image) -> bytes:
    idx = q.tobytes()
    codes = [PALETTE[i if i < len(PALETTE) else 0][2] for i in range(256)]
    out = bytearray(FRAME_BYTES)
    for j in range(FRAME_BYTES):
        out[j] = (codes[idx[2 * j]] << 4) | codes[idx[2 * j + 1]]
    return bytes(out)


def preview(q: Image.Image) -> Image.Image:
    flat = []
    for _, _, _, real in PALETTE:
        flat += real
    flat += list(PALETTE[0][3]) * (256 - len(PALETTE))
    p = q.copy()
    p.putpalette(flat)
    return p.convert("RGB")


def convert(src: Path, args) -> tuple[bytes, Image.Image]:
    focus = FOCUS.get(src.name)
    fit = "fill" if focus else args.fit
    with Image.open(src) as im:
        q = quantize_photo(prepare(im, args.orientation, fit, args.saturation, args.contrast, focus or (0.5, 0.5)))
    return pack(q), preview(q)


def text_screen(lines: list[str], args) -> bytes:
    tw, th = (W, H) if args.orientation == "landscape" else (H, W)
    img = Image.new("RGB", (tw, th), "white")
    d = ImageDraw.Draw(img)
    def fit(line, size):   # shrink until the line fits with a margin
        while size > 12:
            f = ImageFont.load_default(size=size)
            b = d.textbbox((0, 0), line, font=f)
            if b[2] - b[0] <= tw - 40:
                return f
            size -= 1
        return ImageFont.load_default(size=size)
    small_size = min(26, *(fit(l, 26).size for l in lines[1:])) if len(lines) > 1 else 26
    fonts = [fit(lines[0], 40)] + [ImageFont.load_default(size=small_size)] * (len(lines) - 1)
    total = sum(d.textbbox((0, 0), l, font=f)[3] + 22 for l, f in zip(lines, fonts))
    y = (th - total) // 2
    for i, line in enumerate(lines):
        f = fonts[i]
        box = d.textbbox((0, 0), line, font=f)
        d.text(((tw - (box[2] - box[0])) // 2, y), line, font=f, fill=(255, 0, 0) if i == 0 else (0, 0, 0))
        y += (box[3] - box[1]) + 22
    if args.orientation == "portrait":
        img = img.rotate(PORTRAIT_ROT, expand=True)
    return pack(quantize(shift(img)))


def portal_setting(name: str) -> str:
    """Setup network name/password from the firmware config, so the screen always matches the firmware."""
    text = (ROOT / "firmware" / "src" / "config.h").read_text(encoding="utf-8")
    return re.search(rf'#define WIFI_PORTAL_{name}\s+"([^"]+)"', text).group(1)


def test_pattern() -> tuple[bytes, Image.Image]:
    """Panel bring-up image, always in native panel orientation (800x480, FPC at the bottom).

    - 6 labelled colour bars -> check the colour codes
    - "TOP LEFT" label        -> check orientation / mirroring
    - red 2 px border at the very edge of the active area, black border 10 px in
                              -> line up the mat: slide it until the red just disappears
    - 1 px line pairs         -> check pixel/nibble order (should look like fine even stripes)
    """
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    bar_w = W // len(PALETTE)
    for i, (name, rgb, _, _) in enumerate(PALETTE):
        d.rectangle([i * bar_w, 120, (i + 1) * bar_w - 1, 330], fill=rgb)
        f = ImageFont.load_default(size=22)
        txt_col = (0, 0, 0) if name in ("white", "yellow", "green") else (255, 255, 255)
        box = d.textbbox((0, 0), name, font=f)
        d.text((i * bar_w + (bar_w - box[2]) // 2, 215), name, font=f, fill=txt_col)
    d.text((24, 24), "TOP LEFT", font=ImageFont.load_default(size=36), fill=(0, 0, 0))
    d.text((W - 340, 30), "Meme frame test", font=ImageFont.load_default(size=30), fill=(0, 0, 255))
    # fine line pairs: 1 px black / 1 px white (vertical lines test the nibble order)
    for x in range(40, 380, 2):
        d.line([x, 350, x, 440], fill=(0, 0, 0))
    for y in range(350, 440, 2):
        d.line([420, y, 760, y], fill=(0, 0, 0))
    d.rectangle([10, 10, W - 11, H - 11], outline=(0, 0, 0), width=2)
    d.rectangle([0, 0, W - 1, H - 1], outline=(255, 0, 0), width=2)
    q = img.quantize(palette=PAL_IMG, dither=Image.Dither.NONE)
    return pack(q), preview(q)


def images_in(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXT)


def reset_dir(p: Path):
    if p.exists():
        shutil.rmtree(p)
    p.mkdir(parents=True)


FOCUS: dict = {}     # memes/focus.json: file name -> [x, y] point to keep centred when filling the screen
SHIFT_PX = 0         # set with --shift; see shift()
PORTRAIT_ROT = 270   # panel turned so its ribbon cable is on the RIGHT seen from the front (left seen from the back)


def write_system_screens(args):
    sysdir = args.fw_data / "sys"
    sysdir.mkdir(parents=True, exist_ok=True)
    tp_bin, tp_prev = test_pattern()
    (sysdir / "test.bin").write_bytes(tp_bin)
    tp_prev.save(args.fw_data.parent / "test_pattern_preview.png")
    (sysdir / "setup.bin").write_bytes(text_screen(
        ["Wi-Fi setup", "1. On your phone, join the Wi-Fi", portal_setting("SSID"),
         "Password:", portal_setting("PASS"),
         "2. Pick your home Wi-Fi", "on the page that opens.",
         "No page? Open 192.168.4.1"], args))
    (sysdir / "nowifi.bin").write_bytes(text_screen(
        ["No Wi-Fi :(", "Showing a saved meme instead.", "Hold the button 3 s to set up Wi-Fi again."], args))
    (sysdir / "lowbat.bin").write_bytes(text_screen(
        ["Feed me!", "My battery is low.", "Plug me into USB-C for a few hours."], args))


def upright(img: Image.Image, args) -> Image.Image:
    """Previews are saved the way the frame hangs, not in the panel's native direction."""
    return img.rotate(-args.portrait_rot, expand=True) if args.orientation == "portrait" else img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--daily", type=Path, default=MEMES / "daily")
    ap.add_argument("--special", type=Path, default=MEMES / "special")
    ap.add_argument("--site", type=Path, default=SITE)
    ap.add_argument("--fw-data", type=Path, default=ROOT / "firmware" / "data")
    ap.add_argument("--start", default="2026-12-25", help="date that shows daily meme #0 (YYYY-MM-DD)")
    ap.add_argument("--orientation", choices=["landscape", "portrait"], default="portrait")
    ap.add_argument("--portrait-rot", type=int, choices=[90, 270], default=270,
                    help="which way the panel is turned in portrait; flip to 270 if images are upside down")
    ap.add_argument("--fit", choices=["pad", "fill"], default="pad",
                    help="pad = whole meme with white bars (safe for text); fill = crop to fill the screen")
    ap.add_argument("--saturation", type=float, default=1.3)
    ap.add_argument("--contrast", type=float, default=1.1)
    ap.add_argument("--fallback-count", type=int, default=20, help="memes baked into flash for offline days")
    ap.add_argument("--shift", type=int, default=0,
                    help="move every picture N px along the long side (+ = towards the green-bar end of the test "
                         "pattern, 1 px = 0.2 mm) to centre it in the frame window. "
                         "N = 2.5 x (green-end gap - black-end gap) in mm, gaps measured window edge -> black guide line")
    ap.add_argument("--site-only", action="store_true", help="only rebuild the online files (used on GitHub)")
    args = ap.parse_args()
    global PORTRAIT_ROT, SHIFT_PX
    focus_file = MEMES / "focus.json"
    if focus_file.exists():
        FOCUS.update(json.loads(focus_file.read_text(encoding="utf-8")))
    PORTRAIT_ROT = args.portrait_rot
    SHIFT_PX = args.shift
    date.fromisoformat(args.start)

    if not args.site_only:
        write_system_screens(args)

    daily = images_in(args.daily)
    special = [p for p in images_in(args.special) if SPECIAL_RE.match(p.stem)]
    weekly = [p for p in images_in(args.special) if WEEKDAY_RE.match(p.stem)]
    skipped = [p.name for p in images_in(args.special) if p not in special and p not in weekly]
    if not daily:
        sys.exit(f"No images in {args.daily} - add some memes first.")

    for sub in ("d", "s", "preview"):
        reset_dir(args.site / sub)
    if not args.site_only:
        reset_dir(args.fw_data / "fallback")
    gallery = []  # read by index.html

    manifest = {"version": 1, "start": args.start, "count": len(daily), "special": {}, "weekday": {}}

    for i, src in enumerate(daily):
        data, prev = convert(src, args)
        (args.site / "d" / f"{i:04d}.bin").write_bytes(data)
        upright(prev, args).save(args.site / "preview" / f"d{i:04d}.png")
        gallery.append({"img": f"preview/d{i:04d}.png", "name": src.name, "daily": i})
        if i < args.fallback_count and not args.site_only:
            (args.fw_data / "fallback" / f"{i:04d}.bin").write_bytes(data)
        print(f"daily  #{i:<4} {src.name}")

    for src in special:
        data, prev = convert(src, args)
        (args.site / "s" / f"{src.stem}.bin").write_bytes(data)
        upright(prev, args).save(args.site / "preview" / f"s{src.stem}.png")
        gallery.append({"img": f"preview/s{src.stem}.png", "name": src.name, "date": src.stem})
        manifest["special"][src.stem] = f"s/{src.stem}.bin"
        print(f"special {src.stem:<10} {src.name}")

    for src in weekly:
        weekday = WEEKDAY_RE.match(src.stem).group(1)
        data, prev = convert(src, args)
        (args.site / "s" / f"{src.stem}.bin").write_bytes(data)
        upright(prev, args).save(args.site / "preview" / f"s{src.stem}.png")
        gallery.append({"img": f"preview/s{src.stem}.png", "name": src.name, "weekday": weekday})
        manifest["weekday"].setdefault(weekday, []).append(f"s/{src.stem}.bin")
        print(f"weekly  {weekday:<10} {src.name}")

    (args.site / "manifest.json").write_text(json.dumps(manifest, indent=1))
    (args.site / "preview" / "index.json").write_text(json.dumps(gallery, indent=1))
    (args.site / ".nojekyll").write_text("")

    print(f"\n{len(daily)} daily, {len(special)} special -> {args.site}")
    if not args.site_only:
        print(f"{min(len(daily), args.fallback_count)} fallback memes -> {args.fw_data / 'fallback'}")
    if skipped:
        print("Skipped special files (name must be MM-DD, YYYY-MM-DD or a weekday):", ", ".join(skipped))


if __name__ == "__main__":
    main()
