"""Inspect each pixel using complementary block masks."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from evaluate import load_test_split, DEV, auroc, load_masks, colorize, error_map, run_model, save_grid
from models import load_model
from train import grid_mask


@torch.no_grad()
def reconstruct_blocks(model, image, block_size, steps):
    """Keep each prediction only where its input was hidden in that phase."""
    _, _, h, w = image.shape
    output = torch.zeros_like(image)
    for k, (dy, dx) in enumerate([(0, 0), (0, block_size), (block_size, 0), (block_size, block_size)]):
        mask = (
            grid_mask(h, w, block_size, dy, dx)
            .to(image.device)[None, None]
            .expand(len(image), -1, -1, -1)
        )
        output = output + run_model(model, image, mask, steps, seed=10 + k) * mask
    return output


def smooth_map(error, window=9):
    """Average a local neighborhood using reflected padding."""
    return F.avg_pool2d(F.pad(error, [window // 2] * 4, mode="reflect"), window, stride=1)


def evaluate_maps(maps, masks, image_labels, kinds) -> dict:
    """Rank images by the peak score and pixels by their individual discrepancy."""
    scores_image = maps.flatten(1).amax(1)
    defective = torch.tensor([t != "good" for t in image_labels])
    normal = torch.tensor([t == "good" for t in image_labels])
    output = {
        "image_auroc": auroc(scores_image, defective),
        "pixel_auroc": auroc(maps, masks) if masks.any() and (masks == 0).any() else None,
        "normal_background_x255": maps[normal].mean().item() * 255,
        "by_type": {},
    }
    for kind in kinds:
        sel = torch.tensor([t == kind for t in image_labels])
        m, g = maps[sel], masks[sel]
        inside = (m * g).sum().item() / g.sum().item() if g.any() else None
        outside = (m * (1 - g)).sum().item() / (1 - g).sum().item() if (g == 0).any() else None
        output["by_type"][kind] = {
            "n": int(sel.sum()),
            "image_auroc": auroc(
                torch.cat([scores_image[normal], scores_image[sel]]),
                torch.cat([torch.zeros(int(normal.sum())), torch.ones(int(sel.sum()))]),
            ),
            "pixel_auroc": auroc(m, g) if g.any() and (g == 0).any() else None,
            "ratio_inside_outside": inside / outside if inside is not None and outside else None,
        }
    return output


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--block-sizes", nargs="+", type=int, default=[8, 16, 32])
    ap.add_argument("--steps", type=int, default=128)
    ap.add_argument("--data", default="data/mvtec")
    ap.add_argument("--size", type=int, default=256)

    ap.add_argument("--center", type=int, default=224)
    ap.add_argument("--output", default="results/detection")
    args = ap.parse_args()

    root, T, cat = Path(args.data) / args.category, args.size, args.category
    output = Path(args.output)
    figs = output / "figs"
    figs.mkdir(parents=True, exist_ok=True)

    imgs, masks, kind_image, kinds = load_test_split(root, T)
    imgs = imgs.to(DEV)
    a = (T - args.center) // 2
    center = slice(a, a + args.center)
    stats = {
        "category": cat,
        "steps": args.steps,
        "block_sizes": args.block_sizes,
        "kinds": kinds,
        "center": args.center,
        "n_normal": kind_image.count("good"),
        "n_defect": len(kind_image) - kind_image.count("good"),
        "models": {},
    }

    examples = [0, 1] + [
        max((i for i, t in enumerate(kind_image) if t == kind), key=lambda i: masks[i].sum().item())
        for kind in kinds
    ]

    for name in args.runs:
        model = load_model(Path("runs") / name, DEV)
        stats["models"][name] = {}
        maps_by_block_size = []
        for block_size in args.block_sizes:
            rec = reconstruct_blocks(model, imgs, block_size, args.steps)
            score_map = smooth_map(error_map(rec, imgs)).cpu()
            maps_by_block_size.append(score_map)
            stats["models"][name][str(block_size)] = evaluate_maps(
                score_map[..., center, center], masks[..., center, center], kind_image, kinds
            )

            e = examples
            save_grid(
                torch.cat(
                    [
                        imgs[e].cpu(),
                        (masks[e] * 2 - 1).expand(-1, 3, -1, -1),
                        rec[e].cpu(),
                        colorize(score_map[e], vmax=0.2),
                    ]
                ),
                figs / f"detection_{name}_{block_size}.png",
                nrow=len(e),
            )
        if len(args.block_sizes) > 1:
            multi = torch.stack(maps_by_block_size).mean(0)
            stats["models"][name]["multi"] = evaluate_maps(
                multi[..., center, center], masks[..., center, center], kind_image, kinds
            )

    (output / f"detection_{cat}.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")

    print(
        f"{cat}: {stats['n_normal']} normal images, {stats['n_defect']} defective images, {args.steps} updates"
    )
    for name, by_block_size in stats["models"].items():
        for block_size, r in by_block_size.items():
            tip = "  ".join(f"{t[:8]} {v['image_auroc']:.2f}" for t, v in r["by_type"].items())
            print(name, block_size, r["image_auroc"], r["pixel_auroc"], r["normal_background_x255"], tip)


if __name__ == "__main__":
    main()
