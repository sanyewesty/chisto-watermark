"""Compare MI-GAN and LaMa on identical, already annotated image/mask pairs.

Dependencies: numpy, pillow, onnxruntime. The tool reads local files only.
LaMa weights: https://huggingface.co/g-ronimo/lama/resolve/386a67cedf9b8bb4fe76798c10c8d77abc0a5cc8/lama_512_int8.onnx
"""

import argparse
from hashlib import file_digest
from math import log10
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
LAMA_SIZE = (512, 512)
GAUSSIAN = np.exp(-(np.arange(-5, 6) ** 2) / (2 * 1.5**2))
GAUSSIAN /= GAUSSIAN.sum()


def gaussian_blur(image):
    for axis in (0, 1):
        pads = [(0, 0)] * image.ndim
        pads[axis] = (5, 5)
        padded = np.pad(image, pads, mode="reflect")
        window = np.lib.stride_tricks.sliding_window_view(padded, 11, axis=axis)
        image = np.einsum("...i,i->...", window, GAUSSIAN)
    return image


def scores(output, clean, mask):
    output = output.astype(np.float64) / 255
    clean = clean.astype(np.float64) / 255
    mse = np.mean((output[mask] - clean[mask]) ** 2)
    psnr = -10 * log10(mse) if mse else float("inf")

    mu_output, mu_clean = gaussian_blur(output), gaussian_blur(clean)
    variance_output = gaussian_blur(output**2) - mu_output**2
    variance_clean = gaussian_blur(clean**2) - mu_clean**2
    covariance = gaussian_blur(output * clean) - mu_output * mu_clean
    ssim = ((2 * mu_output * mu_clean + .01**2) * (2 * covariance + .03**2) /
            ((mu_output**2 + mu_clean**2 + .01**2) * (variance_output + variance_clean + .03**2)))
    return psnr, np.mean(ssim[mask])


def migan(session, image, mask):
    restored, = session.run(None, {
        "image": np.ascontiguousarray(image.transpose(2, 0, 1)[None]),
        "mask": np.where(mask, np.uint8(0), np.uint8(255))[None, None],
    })
    return restored[0].transpose(1, 2, 0)


def lama(session, image, mask):
    rgb = np.asarray(Image.fromarray(image).resize(LAMA_SIZE, Image.Resampling.BICUBIC),
                     dtype=np.float32) / 255
    unknown = np.asarray(Image.fromarray(mask).resize(LAMA_SIZE, Image.Resampling.NEAREST))
    rgb[unknown] = 0
    data = np.concatenate((rgb, unknown[:, :, None].astype(np.float32)), axis=2)
    restored, = session.run(None, {"input": np.ascontiguousarray(data.transpose(2, 0, 1)[None])})
    restored = np.rint(np.clip(restored[0].transpose(1, 2, 0), 0, 1) * 255).astype(np.uint8)
    return np.asarray(Image.fromarray(restored).resize(image.shape[:2][::-1], Image.Resampling.BICUBIC))


def run(path, fixtures, threads, runs, pad, restore):
    with path.open("rb") as model:
        digest = file_digest(model, "sha256").hexdigest()
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    start = perf_counter()
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    init_ms = 1000 * (perf_counter() - start)
    print(f"\n{path.name} ({path.stat().st_size:,} bytes) sha256={digest}")
    print(f"CPU session initialization: {init_ms:.1f} ms")
    results = []
    for name, image, clean, mask in fixtures:
        work_mask = mask
        if pad:
            mask_image = Image.fromarray(mask.astype(np.uint8) * 255)
            work_mask = np.asarray(mask_image.filter(ImageFilter.MaxFilter(2 * pad + 1))) > 0
        if not results:
            restore(session, image, work_mask)
        elapsed = []
        for _ in range(runs):
            start = perf_counter()
            result = restore(session, image, work_mask)
            elapsed.append(1000 * (perf_counter() - start))
        # Use the same compositor for both models. Pixels outside the supplied mask are copied.
        output = np.where(work_mask[:, :, None], result, image)
        psnr, ssim = scores(output, clean, mask)
        latency = median(elapsed)
        results.append((psnr, ssim, latency))
        print(f"{name:20s} {psnr:6.2f} dB  {ssim:.4f} SSIM  {latency:8.1f} ms")
    psnr, ssim, latency = zip(*results)
    print(f"{'Aggregate':20s} {mean(psnr):6.2f} dB  {mean(ssim):.4f} SSIM  {median(latency):8.1f} ms")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--migan", type=Path, required=True, help="Local MI-GAN Pipeline v2 ONNX file")
    parser.add_argument("--lama", type=Path, required=True, help="Local g-ronimo lama_512_int8.onnx file")
    parser.add_argument("--fixtures", type=Path, default=ROOT / "tests/fixtures")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--pad", type=int, default=2, help="Expand both input masks by N pixels before restoration")
    args = parser.parse_args()
    if min(args.runs, args.threads) < 1 or args.pad < 0:
        parser.error("--runs and --threads must be positive; --pad must be nonnegative")

    fixtures = []
    print(f"ONNX Runtime {ort.__version__}, CPU, {args.threads} thread(s), {args.runs} run(s) per case")
    print(f"Inference mask: annotated mask + {args.pad} px padding, scores over original annotations")
    print("Unprocessed baseline within the annotated mask")
    for path in sorted(args.fixtures.glob("*-mask.png")):
        name = path.name.removesuffix("-mask.png")
        with Image.open(path) as source:
            mask = np.asarray(source.convert("L")) > 0
        if not mask.any():
            continue
        with Image.open(args.fixtures / f"{name}-marked.png") as source:
            marked = np.asarray(source.convert("RGB"))
        with Image.open(args.fixtures / f"{name}-clean.png") as source:
            clean = np.asarray(source.convert("RGB"))
        if marked.shape != clean.shape or marked.shape[:2] != mask.shape:
            parser.error(f"{name}: mismatching fixture dimensions")
        fixtures.append((name, marked, clean, mask))
        psnr, ssim = scores(marked, clean, mask)
        print(f"{name:20s} {psnr:6.2f} dB  {ssim:.4f} SSIM")
    if not fixtures:
        parser.error("No nonempty annotated fixture masks found")
    run(args.migan, fixtures, args.threads, args.runs, args.pad, migan)
    run(args.lama, fixtures, args.threads, args.runs, args.pad, lama)


if __name__ == "__main__":
    main()
