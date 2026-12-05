"""Compare detector ONNX files on identical held-out photo and procedural pairs."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import onnxruntime as ort

from photo_pairs import KINDS as PHOTO_KINDS, TEST_PHOTOS, VALIDATION_PHOTOS, load_photos, photo_pair
from train_detector import FONT_FILES, KINDS, SIZE, pair

MEAN = np.array([.485, .456, .406], dtype=np.float32)
STD = np.array([.229, .224, .225], dtype=np.float32)


def bilinear(array, x, y):
    h, w = array.shape[:2]
    x = x.clip(0, w - 1)
    y = y.clip(0, h - 1)
    x0 = x.astype(int)
    y0 = y.astype(int)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    dx, dy = (x - x0)[None, :], (y - y0)[:, None]
    if array.ndim == 3:
        dx, dy = dx[..., None], dy[..., None]
    top = array[y0[:, None], x0] * (1 - dx) + array[y0[:, None], x1] * dx
    bottom = array[y1[:, None], x0] * (1 - dx) + array[y1[:, None], x1] * dx
    return top * (1 - dy) + bottom * dy


def sample_axes(cx, cy, cw, ch, side):
    axis = np.arange(side, dtype=np.float64) + .5
    return cx + axis * cw / side - .5, cy + axis * ch / side - .5


def predict(session, marked, agreement=False):
    rgb = np.asarray(marked, dtype=np.float32)
    native_width, native_height = marked.size
    scale = min(1., 640 / max(marked.size))
    width, height = (max(1, int(axis * scale + .5)) for axis in marked.size)
    scores = np.zeros((height, width), dtype=np.float32)
    local = np.zeros_like(scores) if agreement else scores
    crops = [(0, 0, width, height)]
    if max(width, height) >= 440:
        w, h = np.ceil(np.array(marked.size) * .62).astype(int)
        crops.extend((x, y, w, h) for y in (0, height - h) for x in (0, width - w))
    for index, (x, y, w, h) in enumerate(crops):
        sx, sy = sample_axes(x, y, w, h, SIZE)
        sx = (sx + .5) * native_width / width - .5
        sy = (sy + .5) * native_height / height - .5
        sample = bilinear(rgb, sx, sy)
        image = ((sample / 255 - MEAN) / STD).astype(np.float32).transpose(2, 0, 1)[None]
        [result] = session.run(["probability"], {"image": image})
        xs = (np.arange(w) + .5) * SIZE / w - .5
        ys = (np.arange(h) + .5) * SIZE / h - .5
        scaled = bilinear(result[0, 0], xs, ys)
        horizontal = np.minimum(np.arange(w) if x else np.full(w, np.inf),
                                np.arange(w - 1, -1, -1) if x + w < width else np.inf)
        vertical = np.minimum(np.arange(h) if y else np.full(h, np.inf),
                              np.arange(h - 1, -1, -1) if y + h < height else np.inf)
        weight = np.minimum(1, np.minimum(vertical[:, None], horizontal) / 18)
        region = (local if index else scores)[y:y + h, x:x + w]
        np.maximum(region, scaled * weight, out=region)
    if agreement and len(crops) > 1:
        scores = .75 * np.maximum(scores, local) + .25 * np.minimum(scores, local)
    if (width, height) != marked.size:
        xs = (np.arange(native_width) + .5) * width / native_width - .5
        ys = (np.arange(native_height) + .5) * height / native_height - .5
        return bilinear(scores, xs, ys)
    return scores


def run(path, datasets, thresholds, agreement):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    summary = {}
    for name, dataset in datasets.items():
        profiles = {threshold: defaultdict(list) for threshold in thresholds}
        times = []
        for kind, marked, mask in dataset:
            start = perf_counter()
            scores = predict(session, marked, agreement)
            times.append(1000 * (perf_counter() - start))
            truth = np.asarray(mask) >= 128
            expected = int(truth.sum())
            for threshold, results in profiles.items():
                prediction = scores >= threshold
                true_positive = int((prediction & truth).sum())
                predicted = int(prediction.sum())
                union = predicted + expected - true_positive
                if expected:
                    results[kind].append((true_positive / union, 2 * true_positive / (predicted + expected),
                                          true_positive / max(1, predicted), true_positive / expected))
                else:
                    results["clean"].append((float(prediction.mean()), float(predicted != 0)))
        stats = {}
        for threshold, results in profiles.items():
            positive = [row for kind, rows in results.items() if kind != "clean" for row in rows]
            stats[threshold] = {"macro": np.mean(positive, axis=0).round(4).tolist(),
                                "by_kind": {kind: np.mean(rows, axis=0).round(4).tolist()
                                            for kind, rows in results.items()}}
        summary[name] = {"thresholds": stats, "median_cpu_ms": round(median(times), 1), "count": len(times)}
    return {"file": str(path), "bytes": path.stat().st_size, "suites": summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path, nargs="+")
    parser.add_argument("--photo-cache", type=Path, required=True)
    parser.add_argument("--threshold", type=float, nargs="+", default=[.55])
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--split", choices=["validation", "test"], default="test")
    parser.add_argument("--agreement", action="store_true", help="Test agreement-weighted crop fusion")
    args = parser.parse_args()
    sources = VALIDATION_PHOTOS if args.split == "validation" else TEST_PHOTOS
    photos = load_photos(args.photo_cache, sources)

    def photographic(size):
        return [(kind, marked, mask) for j, photo in enumerate(photos) for kind in PHOTO_KINDS
                for i in range(j * args.trials, (j + 1) * args.trials)
                for marked, _, mask in [photo_pair(photo, i, 331791, kind, size, FONT_FILES)]]

    datasets = {
        "novel_procedural": [(kind, marked, mask) for kind in KINDS for i in range(args.trials * 4)
                             for marked, _, mask in [pair(i, 480212, kind)]],
        "photos_160": photographic(160),
        "photos_512": photographic(512),
    }
    print(json.dumps({"clean_columns": ["mean_positive_pixel_fraction", "fraction_with_positive_pixels"],
                      "marked_columns": ["IoU", "Dice", "precision", "recall"]}))
    for model in args.models:
        print(json.dumps({"split": args.split, "agreement": args.agreement,
                          **run(model, datasets, args.threshold, args.agreement)}), flush=True)


if __name__ == "__main__":
    main()
