"""Generate synthetic watermark layers on disjoint, licensed photograph splits."""

import io
import json
import random
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFont, ImageOps

SKIMAGE = "https://raw.githubusercontent.com/scikit-image/scikit-image/v0.24.0/skimage/data/"
# Public-domain and CC0 sample images documented by scikit-image:
# https://scikit-image.org/docs/stable/api/skimage.data.html
TRAIN_PHOTOS = (
    *(SKIMAGE + name for name in (
        "coffee.png", "rocket.jpg", "gravel.png", "grass.png", "camera.png",
    )),
    # NASA's 1979 portrait of Sally Ride, public domain.
    # https://commons.wikimedia.org/wiki/File:Sally_Ride_1979.jpg
    "https://upload.wikimedia.org/wikipedia/commons/2/2e/Sally_Ride_1979.jpg",
)
VALIDATION_PHOTOS = (SKIMAGE + "hubble_deep_field.jpg", SKIMAGE + "coins.png")
TEST_PHOTOS = tuple(SKIMAGE + name for name in (
    "astronaut.png", "chelsea.png", "brick.png", "clock_motion.png",
))
WORDS = ("VISTA", "proof", "© Oak Studio", "@cobalt77", "demo", "North / Sample", "studioframe")
KINDS = ("text", "transparent", "outline", "diagonal", "repeat", "logo", "multiple", "clean")


def load_photos(root: Path, sources):
    root.mkdir(parents=True, exist_ok=True)
    photos = []
    for source in sources:
        path = root / source.rsplit("/", 1)[-1]
        if not path.exists():
            request = Request(source, headers={"User-Agent": "Chisto developer watermark benchmark"})
            with urlopen(request, timeout=30) as response:
                photo = Image.open(io.BytesIO(response.read())).convert("RGB")
            photo.thumbnail((800, 800), Image.Resampling.LANCZOS)
            photo.save(path)
        with Image.open(path) as photo:
            photos.append(photo.convert("RGB"))
    return photos


def holdout_entries(split: str):
    manifest = json.loads(Path(__file__).with_name("photo-holdout.json").read_text(encoding="utf-8"))
    return manifest[split]


def load_holdout(root: Path, split: str):
    root = root / "cc0-holdout" / split
    root.mkdir(parents=True, exist_ok=True)
    photos = []
    for row in holdout_entries(split):
        path = root / f"{row['id']}.png"
        if not path.exists():
            headers = {"User-Agent": "Chisto/1.0 (licensed photography benchmark)"}
            for url in (row["url"], row["thumbnail"]):
                try:
                    with urlopen(Request(url, headers=headers), timeout=12) as response:
                        with Image.open(io.BytesIO(response.read())) as photo:
                            ImageOps.exif_transpose(photo).convert("RGB").save(path)
                    break
                except (HTTPError, URLError) as error:
                    if url == row["thumbnail"]:
                        raise RuntimeError(f"Unable to fetch {row['source']}") from error
        with Image.open(path) as photo:
            photos.append(photo.convert("RGB"))
    return photos


def crop_photo(photo, size, rng):
    width, height = photo.size
    fraction = rng.uniform(.44, 1)
    w, h = round(width * fraction), round(height * fraction)
    x, y = rng.randrange(width - w + 1), rng.randrange(height - h + 1)
    crop = photo.crop((x, y, x + w, y + h)).resize((size, size), Image.Resampling.BICUBIC)
    if rng.random() < .5:
        crop = ImageOps.mirror(crop)
    crop = ImageEnhance.Color(crop).enhance(rng.uniform(.25, 1.18))
    return ImageEnhance.Brightness(crop).enhance(rng.uniform(.72, 1.28))


def make_stamp(kind, size, rng, fonts):
    side = size * 2
    stamp = Image.new("RGBA", (side, side))
    draw = ImageDraw.Draw(stamp)
    alpha = rng.randint(32, 113) if kind in ("transparent", "outline", "repeat") else rng.randint(76, 254)
    value = rng.choice((20, 33, 224, 242, 255))
    color = (value, value, value, alpha)
    if kind == "logo" or (kind == "multiple" and rng.random() < .42):
        radius = rng.randint(round(.05 * side), round(.16 * side))
        x, y = 12, 12
        stroke = max(2, round(radius * rng.uniform(.08, .23)))
        form = rng.randrange(3)
        if form == 0:
            draw.ellipse((x, y, x + radius * 2, y + radius * 2), outline=color, width=stroke)
            draw.polygon(((x + radius, y + stroke), (x + stroke, y + radius * 1.65),
                          (x + radius * 1.82, y + radius * 1.65)), fill=color)
        elif form == 1:
            draw.rounded_rectangle((x, y, x + radius * 2, y + radius * 2), radius=radius // 3,
                                   outline=color, width=stroke)
            draw.line(((x + stroke, y + radius), (x + radius, y + radius * 1.65),
                       (x + radius * 1.78, y + radius * .42)), fill=color, width=stroke, joint="curve")
        else:
            draw.arc((x, y, x + radius * 2, y + radius * 2), 25, 345, fill=color, width=stroke)
            draw.ellipse((x + radius * .55, y + radius * .55, x + radius * 1.45, y + radius * 1.45), fill=color)
    else:
        font_size = rng.randint(max(14, side // 20), max(18, side // 5))
        font = ImageFont.truetype(str(rng.choice(fonts)), font_size) if fonts else ImageFont.load_default(font_size)
        ink = rng.choice(WORDS)
        if kind == "outline":
            draw.text((8, 8), ink, font=font, anchor="lt", fill=(0, 0, 0, 0),
                      stroke_width=max(2, font_size // 15), stroke_fill=color)
        else:
            shadow = (255 - value, 255 - value, 255 - value, alpha // 3)
            draw.text((8, 8), ink, font=font, anchor="lt", fill=color,
                      stroke_width=rng.choice((0, 1, 2)), stroke_fill=shadow)
    stamp = stamp.crop(stamp.getbbox())
    max_width = round(side * (.55 if kind == "repeat" else .84))
    stamp.thumbnail((max_width, side), Image.Resampling.LANCZOS)
    angle = rng.uniform(-57, -22) if kind in ("diagonal", "repeat") else rng.choice((0, 0, 0, -6, 8))
    stamp = stamp.rotate(angle, Image.Resampling.BICUBIC, expand=True)
    return stamp.resize((max(1, stamp.width // 2), max(1, stamp.height // 2)), Image.Resampling.LANCZOS)


def photo_pair(photo, index, seed, kind, size, fonts):
    rng = random.Random(seed + index * 137)
    clean = crop_photo(photo, size, rng).convert("RGBA")
    overlay = Image.new("RGBA", (size, size))
    if kind == "repeat":
        stamp = make_stamp(kind, size, rng, fonts)
        for y in range(-stamp.height // 2, size, stamp.height + round(size * .095)):
            for x in range(-stamp.width // 3, size, stamp.width + round(size * .065)):
                overlay.alpha_composite(stamp, (x + (y % 6), y))
    elif kind != "clean":
        for _ in range(rng.randint(2, 4) if kind == "multiple" else 1):
            stamp = make_stamp(kind, size, rng, fonts)
            x = rng.randrange(max(1, size - stamp.width))
            y = rng.randrange(max(1, size - stamp.height))
            overlay.alpha_composite(stamp, (x, y))
    marked = Image.alpha_composite(clean, overlay).convert("RGB")
    if rng.random() < .65:
        stream = io.BytesIO()
        marked.save(stream, format="JPEG", quality=rng.randint(72, 96))
        marked = Image.open(stream).convert("RGB")
    mask = Image.fromarray((np.asarray(overlay.getchannel("A")) >= 15).astype("uint8") * 255)
    return marked, clean.convert("RGB"), mask
