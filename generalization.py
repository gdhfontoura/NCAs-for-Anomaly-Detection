"""Compare reconstruction on normal training, validation and test samples."""

import argparse
import json
from pathlib import Path

import torch

from evaluate import DEV
from detect import reconstruct_blocks
from models import load_model
from losses import sharpness
from train import load_images


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--categories", nargs="+", default=["carpet", "grid", "leather", "tile", "wood"])
    ap.add_argument("--suffixes", nargs="+", default=["_grid", "_unet_small", "_unet_long"])
    ap.add_argument("--block-sizes", nargs="+", type=int, default=[8, 16])
    ap.add_argument("--steps", type=int, default=128)
    ap.add_argument("--output", default="results/ablations/generalization.json")
    args = ap.parse_args()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    stats = {}
    one = torch.ones(1, 1, 1, 1, device=DEV)
    for cat in args.categories:
        root = Path("data/mvtec") / cat
        normal_images = load_images(root / "train" / "good", 256)
        splits = {
            "train": normal_images[:-24][:: max(1, len(normal_images[:-24]) // 24)][:24],
            "validation": normal_images[-24:],
            "test": load_images(root / "test" / "good", 256),
        }
        stats[cat] = {}
        for suffix in args.suffixes:
            model = load_model(Path("runs") / (cat + suffix), DEV)
            r = {}
            for name, imgs in splits.items():
                imgs = imgs.to(DEV)
                for block_size in args.block_sizes:
                    rec = reconstruct_blocks(model, imgs, block_size, args.steps)

                    a, b = rec[..., 16:240, 16:240], imgs[..., 16:240, 16:240]
                    r[f"{name}_{block_size}"] = {
                        "mse": ((a - b) ** 2).mean().item(),
                        "n": len(imgs),
                        "mse_gray": (b**2).mean().item(),
                        "sharpness": sharpness(a, b, one.expand(len(a), -1, 224, 224)).item(),
                    }
            stats[cat][suffix] = r
            print(cat, suffix, " ".join((f"{k}:{v['mse']:.4f}" for k, v in r.items())))
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(stats, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
