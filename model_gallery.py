"""Generate visual comparisons of reconstruction models."""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.utils import make_grid

from evaluate import DEV
from detect import reconstruct_blocks
from models import load_model
from train import load_images


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--categories", nargs="+", default=["grid", "carpet", "tile"])
    ap.add_argument("--block_size", type=int, default=16)
    ap.add_argument("--output", default="results/comparison/figs")
    args = ap.parse_args()
    Path(args.output).mkdir(parents=True, exist_ok=True)
    for cat in args.categories:
        root = Path("data/mvtec") / cat / "test"
        kinds = sorted(d.name for d in root.iterdir() if d.is_dir() and d.name != "good")
        imgs = torch.cat(
            [load_images(root / "good", 256)[:3]] + [load_images(root / t, 256)[:1] for t in kinds[:3]]
        ).to(DEV)
        rows = [imgs]
        for suffix in ("_grid", "_unet_small", "_unet_long"):
            model = load_model(Path("runs") / (cat + suffix), DEV)
            rows.append(reconstruct_blocks(model, imgs, args.block_size, 128))
        crop_slice = slice(64, 192)
        x = torch.cat(rows)[..., crop_slice, crop_slice].cpu()
        x = F.interpolate(x, scale_factor=2, mode="nearest") * 0.5 + 0.5
        grid = make_grid(x, nrow=len(imgs), padding=2, pad_value=1.0)
        Image.fromarray((grid.permute(1, 2, 0).clamp(0, 1) * 255).byte().numpy()).save(
            Path(args.output) / f"models_{cat}.jpg", quality=88
        )
        print(cat, kinds[:3])


if __name__ == "__main__":
    main()
