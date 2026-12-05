"""Reproduce the MobileNetV3-Large U-Net detector and held-out synthetic scores."""
import argparse
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import mobilenet_v3_large, MobileNet_V3_Large_Weights
from photo_pairs import KINDS as PHOTO_KINDS, TRAIN_PHOTOS, VALIDATION_PHOTOS, load_holdout, load_photos, photo_pair

SIZE = 160
KINDS = ("text", "transparent", "diagonal", "repeat", "logo", "multiple", "clean")


def fonts():
    paths = [*Path("C:/Windows/Fonts").glob("arial*.ttf"),
             *Path("C:/Windows/Fonts").glob("segoe*.ttf"),
             *Path("/usr/share/fonts/truetype").rglob("*.ttf")]
    return [p for p in paths if p.is_file()]


FONT_FILES = fonts()


def pair(index, seed, kind=None):
    r = random.Random(seed + index * 137)
    rng = np.random.default_rng(seed + index * 137)
    kind = kind or r.choice(KINDS)
    sky = rng.integers(10, 246, size=(5, 5, 3), dtype=np.uint8)
    raw = np.asarray(Image.fromarray(sky).resize((SIZE, SIZE), Image.Resampling.BICUBIC)).astype("float32")
    raw += rng.normal(0, r.uniform(1, 11), (SIZE, SIZE, 1))
    clean = Image.fromarray(raw.clip(0, 255).astype("uint8")).convert("RGBA")
    background = ImageDraw.Draw(clean)
    for _ in range(r.randint(4, 17)):
        x, y = r.randrange(SIZE), r.randrange(SIZE)
        fill = tuple(r.randrange(20, 230) for _ in range(3))
        box = (x, y, x + r.randrange(8, 130), y + r.randrange(8, 90))
        (background.ellipse if r.random() < .45 else background.rectangle)(box, fill=fill)
    overlay = Image.new("RGBA", (SIZE, SIZE))
    if kind != "clean":
        stamp = Image.new("RGBA", (SIZE, SIZE))
        draw = ImageDraw.Draw(stamp)
        alpha = r.randrange(45, 122) if kind == "transparent" else r.randrange(90, 256)
        color = r.choice([(248, 248, 248), (20, 20, 20), (12, 144, 210), (236, 65, 138)]) + (alpha,)
        if kind == "logo":
            draw.polygon(((2, 25), (16, 1), (32, 24), (23, 35), (7, 32)), fill=color)
            draw.ellipse((25, 4, 47, 21), fill=color)
        else:
            size = r.randrange(11, 30)
            font = ImageFont.truetype(str(r.choice(FONT_FILES)), size) if FONT_FILES else ImageFont.load_default(size)
            text = r.choice(("@aurora", "PREVIEW", "Sample 29", "studio", "ARCHIVE", "COPY", "© Mira"))
            draw.text((2, 2), text, font=font, fill=color, anchor="lt",
                      stroke_width=r.randrange(2), stroke_fill=(26, 22, 38, alpha // 2))
        stamp = stamp.crop(stamp.getbbox())
        angle = r.choice((-55, -34, -22, 25, 42)) if kind in ("diagonal", "repeat") else r.choice((0, 0, 0, -8, 8))
        stamp = stamp.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True)
        if kind == "repeat":
            for y in range(-10, SIZE, 58):
                for x in range(-12, SIZE, max(61, stamp.width + 10)):
                    overlay.alpha_composite(stamp, (x + (y % 3) * 9, y))
        else:
            for _ in range(3 if kind == "multiple" else 1):
                overlay.alpha_composite(stamp, (r.randrange(max(1, SIZE - stamp.width)),
                                                r.randrange(max(1, SIZE - stamp.height))))
    marked = Image.alpha_composite(clean, overlay).convert("RGB")
    mask = Image.fromarray((np.asarray(overlay.getchannel("A")) >= 18).astype("uint8") * 255)
    return marked, clean.convert("RGB"), mask


def block(in_channels, out_channels):
    return nn.Sequential(nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
                         nn.BatchNorm2d(out_channels), nn.ReLU())


class Detector(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        self.encoder = mobilenet_v3_large(weights=MobileNet_V3_Large_Weights.DEFAULT if pretrained else None).features[:16]
        self.up = nn.ModuleList([block(160 + 112, 64), block(64 + 40, 32),
                                 block(32 + 24, 24), block(24 + 16, 16)])
        self.out = nn.Conv2d(16, 1, 1)

    def forward(self, image):
        skips = []
        x = image
        for i, stage in enumerate(self.encoder):
            x = stage(x)
            if i in (1, 3, 6, 12):
                skips.append(x)
        for stage, skip in zip(self.up, reversed(skips)):
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = stage(torch.cat((x, skip), dim=1))
        return torch.sigmoid(F.interpolate(self.out(x), size=image.shape[-2:], mode="bilinear", align_corners=False))


def tensor(sample):
    image, _, mask = sample
    rgb = np.asarray(image).transpose(2, 0, 1).astype("float32") / 255
    rgb = (rgb - np.array([.485, .456, .406], dtype=np.float32)[:, None, None]) / np.array(
        [.229, .224, .225], dtype=np.float32)[:, None, None]
    return torch.from_numpy(rgb), torch.from_numpy(np.asarray(mask).astype("float32")[None] / 255)


def load_exported_weights(model, path):
    import onnx
    from onnx.numpy_helper import to_array

    graph = onnx.load(path).graph
    values = {initializer.name: to_array(initializer) for initializer in graph.initializer}
    layers = [(name, layer) for name, layer in model.named_modules() if isinstance(layer, nn.Conv2d)]
    convolutions = [node for node in graph.node if node.op_type == "Conv"]
    if len(convolutions) != len(layers):
        raise ValueError("Warm start requires an ONNX export from this detector architecture")
    with torch.no_grad():
        for node, (name, layer) in zip(convolutions, layers, strict=True):
            weight, bias = (torch.from_numpy(values[key].copy()) for key in node.input[1:])
            if not name.endswith(node.name.split("/")[-2]) or weight.shape != layer.weight.shape:
                raise ValueError(f"Unexpected ONNX layer for {name}: {node.name}")
            layer.weight.copy_(weight)
            if layer.bias is not None:
                layer.bias.copy_(bias)
                continue
            parent, index = name.rsplit(".", 1)
            norm = model.get_submodule(parent)[int(index) + 1]
            if not isinstance(norm, nn.BatchNorm2d):
                raise ValueError(f"Missing batch normalization for {name}")
            # The export folds normalization into Conv. Reconstruct the same affine transform.
            norm.running_mean.zero_()
            norm.running_var.fill_(1)
            norm.weight.fill_((1 + norm.eps) ** .5)
            norm.bias.copy_(bias)


def select_hard_negatives(model, photos, count, device):
    candidates = [tensor(photo_pair(photos[i % len(photos)], i, 773910, "clean", SIZE, FONT_FILES))
                  for i in range(count * 3)]
    scores = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(candidates), 8):
            batch = torch.stack([x for x, _ in candidates[start:start + 8]]).to(device)
            probability = model(batch).flatten(1)
            confidence = probability.topk(SIZE * SIZE // 100, dim=1).values.mean(1)
            scores.extend(confidence.cpu().tolist())
    order = sorted(range(len(candidates)), key=scores.__getitem__, reverse=True)
    return [candidates[i] for i in order[:count]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("public/models/watermark-mnv3-v1.onnx"))
    parser.add_argument("--samples", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--fixtures", type=Path)
    parser.add_argument("--photo-cache", type=Path, help="Use licensed photographic backgrounds cached in this directory")
    parser.add_argument("--cc0-backgrounds", action="store_true", help="Use disjoint CC0 training and validation photographs")
    parser.add_argument("--threads", type=int, default=5)
    parser.add_argument("--from-onnx", type=Path, help="Warm start from an export of this detector")
    parser.add_argument("--hard-negatives", type=int, default=0, help="Add this many high-scoring clean training crops")
    parser.add_argument("--clean-weight", type=float, default=1, help="Relative loss weight on fully unmarked images")
    parser.add_argument("--lr", type=float, help="Override the learning rate")
    args = parser.parse_args()
    if args.hard_negatives < 0 or args.clean_weight < 1:
        parser.error("--hard-negatives must be nonnegative and --clean-weight must be at least one")
    if args.hard_negatives and not (args.from_onnx and args.photo_cache):
        parser.error("--hard-negatives requires --from-onnx and --photo-cache")
    if args.cc0_backgrounds and not args.photo_cache:
        parser.error("--cc0-backgrounds requires --photo-cache")
    if args.from_onnx and args.from_onnx.resolve() == args.out.resolve():
        parser.error("--out must differ from the warm-start model")
    torch.manual_seed(47)
    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Detector(pretrained=args.from_onnx is None)
    if args.from_onnx:
        load_exported_weights(model, args.from_onnx)
    model.to(device)
    frozen_encoder = model.encoder if args.from_onnx else model.encoder[:7]
    frozen_encoder.requires_grad_(False)
    lr = args.lr if args.lr is not None else (.00008 if args.from_onnx else .001)
    optim = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
    heldout = [(kind, pair(i, 998612, kind)) for kind in KINDS for i in range(1000, 1012)]
    if args.photo_cache:
        training_photos = load_photos(args.photo_cache, TRAIN_PHOTOS)
        validation_photos = load_photos(args.photo_cache, VALIDATION_PHOTOS)
        if args.cc0_backgrounds:
            training_photos.extend(load_holdout(args.photo_cache, "train"))
            validation_photos.extend(load_holdout(args.photo_cache, "validation"))
        data = []
        photo_index = 0
        for i in range(args.samples):
            block, kind_index = divmod(i, len(PHOTO_KINDS))
            if block % 4 == 0:
                data.append(tensor(pair(i, 4118)))
                continue
            index = photo_index if args.cc0_backgrounds else block
            photo = training_photos[index % len(training_photos)]
            data.append(tensor(photo_pair(photo, i, 952113, PHOTO_KINDS[kind_index], SIZE, FONT_FILES)))
            if kind_index == len(PHOTO_KINDS) - 1:
                photo_index += 1
        if args.hard_negatives:
            data.extend(select_hard_negatives(model, training_photos, args.hard_negatives, device))
        trials = 1 if args.cc0_backgrounds else 7
        heldout += [(f"photo-{kind}", photo_pair(photo, i, 1982, kind, SIZE, FONT_FILES))
                    for j, photo in enumerate(validation_photos) for i in range(trials * j, trials * (j + 1))
                    for kind in PHOTO_KINDS]
    else:
        data = [tensor(pair(i, 4118)) for i in range(args.samples)]
    validation = [(kind, *tensor(sample)) for kind, sample in heldout]
    if args.fixtures:
        args.fixtures.mkdir(parents=True, exist_ok=True)
        for i, (kind, (marked, clean, mask)) in enumerate(heldout):
            for name, image in (("marked", marked), ("clean", clean), ("mask", mask)):
                image.save(args.fixtures / f"{kind}-{i}-{name}.png")
    best = -1
    for epoch in range(args.epochs):
        model.train()
        frozen_encoder.eval()
        if args.from_onnx:
            for norm in model.modules():
                if isinstance(norm, nn.BatchNorm2d):
                    norm.eval()
        order = torch.randperm(len(data)).tolist()
        for start in range(0, len(order), 8):
            rows = [data[i] for i in order[start:start+8]]
            x, y = (torch.stack(items).to(device) for items in zip(*rows))
            p = model(x)
            weight = 1 + 4 * y
            if args.clean_weight != 1:
                is_clean = ~y.flatten(1).any(1)
                weight[is_clean] *= args.clean_weight
            dice_loss = 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)
            loss = F.binary_cross_entropy(p, y, weight=weight) + dice_loss
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
        by_kind = {kind: [] for kind, _ in heldout}
        model.eval()
        with torch.no_grad():
            for k, x, y in validation:
                pred = model(x[None].to(device))[0].cpu() >= .5
                truth = y >= .5
                inter, union = int((pred & truth).sum()), int((pred | truth).sum())
                by_kind[k].append(float(pred.float().mean()) if k.endswith("clean") else inter / max(1, union))
        scores = {k: round(float(np.mean(v)), 4) for k, v in by_kind.items()}
        print(epoch + 1, json.dumps(scores), flush=True)
        marked = [v for k, v in scores.items() if not k.endswith("clean")]
        unmarked = [v for k, v in scores.items() if k.endswith("clean")]
        score = float(np.mean(marked) - 2 * np.mean(unmarked))
        if score > best:
            best = score
            model.cpu()
            args.out.parent.mkdir(parents=True, exist_ok=True)
            torch.onnx.export(model, torch.zeros((1, 3, SIZE, SIZE)), args.out, opset_version=17,
                              input_names=["image"], output_names=["probability"], dynamo=False)
            model.to(device)
            print("exported", args.out.stat().st_size, flush=True)


if __name__ == "__main__":
    main()
