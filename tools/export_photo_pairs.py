"""Export an end-to-end benchmark batch using backgrounds held out from training."""

import argparse
import json
from pathlib import Path

from photo_pairs import KINDS, TEST_PHOTOS, holdout_entries, load_holdout, load_photos, photo_pair
from train_detector import FONT_FILES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--photo-cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--clean-only", action="store_true", help="Make 24 unmarked crops to measure false exports")
    parser.add_argument("--holdout", choices=("validation", "test"), help="Use 24 unique CC0 photographs from this split")
    args = parser.parse_args()
    photos = load_holdout(args.photo_cache, args.holdout) if args.holdout else load_photos(args.photo_cache, TEST_PHOTOS)
    args.out.mkdir(parents=True, exist_ok=True)
    kinds = ("clean",) if args.clean_only else KINDS
    examples = 24 // len(kinds)
    entries = holdout_entries(args.holdout) if args.holdout else None
    sources = {}
    for kind_index, kind in enumerate(kinds):
        for i in range(examples):
            photo_index = (kind_index * examples + i) * 7 if args.holdout else i + kind_index
            photo_index %= len(photos)
            photo = photos[photo_index]
            images = photo_pair(photo, i, 331791, kind, 512, FONT_FILES)
            if entries:
                sources[f"{kind}-{i}"] = entries[photo_index]["source"]
            for suffix, image in zip(("marked", "clean", "mask"), images):
                image.save(args.out / f"{kind}-{i}-{suffix}.png")
    if entries:
        (args.out / "backgrounds.json").write_text(json.dumps(sources, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
