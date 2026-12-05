"""Export an end-to-end benchmark batch using backgrounds held out from training."""

import argparse
from pathlib import Path

from photo_pairs import KINDS, TEST_PHOTOS, load_photos, photo_pair
from train_detector import FONT_FILES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--photo-cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    photos = load_photos(args.photo_cache, TEST_PHOTOS)
    args.out.mkdir(parents=True, exist_ok=True)
    for kind_index, kind in enumerate(KINDS):
        for i in range(3):
            photo = photos[(i + kind_index) % len(photos)]
            images = photo_pair(photo, i, 331791, kind, 512, FONT_FILES)
            for suffix, image in zip(("marked", "clean", "mask"), images):
                image.save(args.out / f"{kind}-{i}-{suffix}.png")


if __name__ == "__main__":
    main()
