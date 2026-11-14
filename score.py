"""Compare reconstruction discrepancies across metrics and scales."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from evaluate import load_test_split, DEV, colorize, error_map, save_grid
from detect import evaluate_maps, reconstruct_blocks, smooth_map
from models import load_model, count_parameters
from losses import Perceptual
from train import load_images

SCORES = ("pixel", "gradient", "features")


def gradient_map(rec, image, c=0.0026):
    """Return one minus local gradient magnitude similarity using grayscale Prewitt derivatives."""
    px = torch.tensor([[1.0, 0.0, -1.0]] * 3, device=image.device).view(1, 1, 3, 3) / 3.0

    def magnitude(x):
        gray = F.avg_pool2d((x.mean(1, keepdim=True) + 1) / 2, 2)
        gray = F.pad(gray, (1, 1, 1, 1), mode="replicate")
        gx, gy = F.conv2d(gray, px), F.conv2d(gray, px.transpose(2, 3))
        return torch.sqrt(gx**2 + gy**2 + 1e-12)

    g1, g2 = magnitude(rec), magnitude(image)
    gms = (2 * g1 * g2 + c) / (g1**2 + g2**2 + c)
    return F.interpolate(1 - gms, size=image.shape[-2:], mode="bilinear", align_corners=False)


@torch.no_grad()
def feature_map(vgg, rec, image, batch_size=16):
    """Sum local VGG feature discrepancies, interpolated to input resolution."""
    parts = []
    for i in range(0, len(image), batch_size):
        r, o = rec[i : i + batch_size], image[i : i + batch_size]
        d = 0.0
        for f, a in zip(vgg.features(r), vgg.features(o)):

            dist = ((f - a) ** 2).sum(1, keepdim=True) / 2
            d = d + F.interpolate(dist, size=o.shape[-2:], mode="bilinear", align_corners=False)
        parts.append(d)
    return torch.cat(parts)


@torch.no_grad()
def three_maps(vgg, rec, image) -> dict:
    """Compute the three smoothed base maps and move them to CPU for evaluation."""
    return {
        "pixel": smooth_map(error_map(rec, image)).cpu(),
        "gradient": smooth_map(gradient_map(rec, image)).cpu(),
        "features": smooth_map(feature_map(vgg, rec, image)).cpu(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--categories", nargs="+", default=["carpet", "grid", "leather", "tile", "wood"])
    ap.add_argument("--suffix", default="_grid")
    ap.add_argument("--block-sizes", nargs="+", type=int, default=[8, 16, 32])
    ap.add_argument("--steps", type=int, default=128)
    ap.add_argument("--data", default="data/mvtec")
    ap.add_argument("--vgg", default="data/vgg16-397923af.pth")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--center", type=int, default=224)
    ap.add_argument("--output", default="results/scoring")
    ap.add_argument("--name", default="scores")
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()

    if not 1 <= args.center <= args.size:
        ap.error("The evaluation region must fit inside the image.")
    T = args.size
    output = Path(args.output)
    (output / "figs").mkdir(parents=True, exist_ok=True)
    a = (T - args.center) // 2
    center = slice(a, a + args.center)
    vgg = Perceptual(args.vgg).to(DEV)
    stats = {
        "checkpoint_suffix": args.suffix,
        "image_size": T,
        "torch_version": str(torch.__version__),
        "steps": args.steps,
        "block_sizes": args.block_sizes,
        "center": args.center,
        "categories": {},
    }

    for cat in args.categories:
        root = Path(args.data) / cat
        imgs, masks, kind_image, kinds = load_test_split(root, T)
        imgs = imgs.to(DEV)

        valid = load_images(root / "train" / "good", T)[-24:].to(DEV)

        model = load_model(Path("runs") / (cat + args.suffix), DEV)

        maps = {p: {} for p in SCORES}
        maps_val = {p: {} for p in SCORES}
        recs = {}
        for block_size in args.block_sizes:
            recs[block_size] = reconstruct_blocks(model, imgs, block_size, args.steps)
            for p, m in three_maps(vgg, recs[block_size], imgs).items():
                maps[p][str(block_size)] = m
            for p, m in three_maps(
                vgg, reconstruct_blocks(model, valid, block_size, args.steps), valid
            ).items():
                maps_val[p][str(block_size)] = m
        for p in SCORES:
            maps[p]["multi"] = torch.stack(list(maps[p].values())).mean(0)
            maps_val[p]["multi"] = torch.stack(list(maps_val[p].values())).mean(0)

        regions = {}
        for region_size in dict.fromkeys([args.center, T]):
            offset = (T - region_size) // 2
            center = slice(offset, offset + region_size)
            maps["combined"] = {}
            for block in maps["pixel"]:
                z = []
                for p in SCORES:
                    v = maps_val[p][block][..., center, center]
                    z.append(
                        (maps[p][block] - v.mean()) / v.std(unbiased=v.numel() > 1).clamp_min(1e-12)
                    )
                maps["combined"][block] = torch.stack(z).mean(0)

            r = {
                "kinds": kinds,
                "n_normal": kind_image.count("good"),
                "n_defect": len(kind_image) - kind_image.count("good"),
                "parameters": count_parameters(model),
                "image_labels": kind_image,
                "scores": {},
                "per_image": {
                    p: [v for v in m["multi"][..., center, center].flatten(1).amax(1).tolist()]
                    for p, m in maps.items()
                },
            }
            for p, by_block in maps.items():
                r["scores"][p] = {
                    b: evaluate_maps(
                        m[..., center, center], masks[..., center, center], kind_image, kinds
                    )
                    for b, m in by_block.items()
                }
            regions[str(region_size)] = r
        r = regions[str(args.center)]
        stats["categories"][cat] = dict(r, regions=regions)
        a = (T - args.center) // 2
        center = slice(a, a + args.center)
        e = [0, 1] + [
            max((i for i, t in enumerate(kind_image) if t == kind), key=lambda i: masks[i].sum().item())
            for kind in kinds
        ]
        if not args.no_figures:
            lf = 16 if 16 in recs else args.block_sizes[0]
            rows = [imgs[e].cpu(), (masks[e] * 2 - 1).expand(-1, 3, -1, -1), recs[lf][e].cpu()]
            for p in SCORES:
                m = maps[p][str(lf)]
                rows.append(
                    colorize(
                        m[e], vmax=torch.quantile(m[..., center, center].flatten()[::97], 0.999).item()
                    )
                )
            save_grid(torch.cat(rows), output / "figs" / f"{args.name}_{cat}.png", nrow=len(e))

        print(f"{cat}: {r['n_normal']} normal images, {r['n_defect']} defective images")
        print("score / block / image AUROC / pixel AUROC / per-defect image AUROC")
        for p, by_block in r["scores"].items():
            for b, v in by_block.items():
                tip = "  ".join(f"{t[:8]} {w['image_auroc']:.2f}" for t, w in v["by_type"].items())
                print(p, b, v["image_auroc"], v["pixel_auroc"], tip)

    (output / f"{args.name}.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")

    for p in list(SCORES) + ["combined"]:
        for b in stats["categories"][args.categories[0]]["scores"][p]:
            rs = [c["scores"][p][b] for c in stats["categories"].values()]
            print(
                p,
                b,
                sum((x["image_auroc"] for x in rs)) / len(rs),
                sum((x["pixel_auroc"] for x in rs)) / len(rs),
            )


if __name__ == "__main__":
    main()
