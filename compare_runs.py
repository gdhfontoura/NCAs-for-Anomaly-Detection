"""Compare reconstruction trajectories on fixed inputs."""

import argparse
import json
import random
from pathlib import Path

import torch

from evaluate import DEV, square_mask, save_grid
from nca import NCA, RGB
from losses import Perceptual, sharpness
from train import load_images, masked_mse, sample_holes

MILESTONES = [32, 64, 128, 256, 512]


@torch.no_grad()
def trajectory(model, image, mask, milestones, seed=0):
    """Sample a single continuing rollout at the requested step counts."""
    torch.manual_seed(seed)
    state = model.initial_state(image, mask)
    output, t = {}, 0
    for target in milestones:
        state = model.evolve(state, image, mask, target - t)
        t = target
        output[target] = state[:, :RGB].clamp(-1, 1)
    return output


@torch.no_grad()
def measure(vgg, rec, image, mask) -> dict:
    perceptual, style = vgg(rec, image, mask)
    return {
        "mse": masked_mse(rec, image, mask).item(),
        "perceptual": perceptual.item(),
        "style": style.item(),
        "sharpness": sharpness(rec, image, mask).item(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--data", default="data/mvtec")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--vgg", default="data/vgg16-397923af.pth")
    ap.add_argument("--output", default="results/variants")
    args = ap.parse_args()

    output = Path(args.output)
    figs = output / "figs"
    figs.mkdir(parents=True, exist_ok=True)
    T, cat = args.size, args.category
    vgg = Perceptual(args.vgg).to(DEV)

    valid = load_images(Path(args.data) / cat / "train" / "good", T)[-24:].to(DEV)
    mask = sample_holes(len(valid), T, T, random.Random(7), n_max=6).to(DEV)
    stats = {
        "category": cat,
        "milestones": MILESTONES,
        "models": {},
        "gray": measure(vgg, torch.zeros_like(valid), valid, mask),
    }

    k = 5
    rows_64, rows_256 = [valid[:k], valid[:k] * (1 - mask[:k])], [valid[:k], valid[:k] * (1 - mask[:k])]
    center = {}
    for block_size in (32, 48):
        b = torch.zeros(4, 1, T, T, device=DEV)
        a = T // 2 - block_size // 2
        b[:, :, a : a + block_size, a : a + block_size] = 1
        center[block_size] = (valid[8:12], b)
    crop_slice = slice(T // 2 - 56, T // 2 + 56)
    detail = {
        block_size: [(im * (1 - b))[:, :, crop_slice, crop_slice]]
        for block_size, (im, b) in center.items()
    }

    for name in args.runs:
        model = NCA().to(DEV)
        model.load_state_dict(torch.load(Path("runs") / name / "model.pt", map_location=DEV))
        model.eval()

        recs = trajectory(model, valid, mask, MILESTONES)
        m = {"by_steps": {str(t): measure(vgg, recs[t], valid, mask) for t in MILESTONES}, "by_size": {}}
        rows_64.append(recs[64][:k])
        rows_256.append(recs[256][:k])

        for block_size in (16, 32, 48):
            b = square_mask(len(valid), T, block_size, random.Random(100 + block_size)).to(DEV)
            r = trajectory(model, valid, b, [64, 256])
            m["by_size"][str(block_size)] = {str(t): measure(vgg, r[t], valid, b) for t in (64, 256)}

        for block_size, (im, b) in center.items():
            detail[block_size].append(trajectory(model, im, b, [256])[256][:, :, crop_slice, crop_slice])

        im, b = center[32][0][:1], center[32][1][:1]
        frames = trajectory(model, im, b, [4, 8, 16, 32, 64, 128, 256, 512])
        save_grid(
            torch.cat(
                [(im * (1 - b))[:, :, crop_slice, crop_slice]]
                + [q[:, :, crop_slice, crop_slice] for q in frames.values()]
                + [im[:, :, crop_slice, crop_slice]]
            ),
            figs / f"evolution_{name}.png",
            nrow=10,
            scale=2,
        )
        stats["models"][name] = m

    save_grid(torch.cat(rows_64), figs / f"comparison_{cat}_064.png", nrow=k)
    save_grid(torch.cat(rows_256), figs / f"comparison_{cat}_256.png", nrow=k)
    for block_size, (im, _) in center.items():
        columns = detail[block_size] + [im[:, :, crop_slice, crop_slice]]

        grid = torch.stack(columns, dim=1).flatten(0, 1)
        save_grid(grid, figs / f"detail_{cat}_{block_size}.png", nrow=len(columns), scale=2)

    (output / f"comparison_{cat}.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")

    c = stats["gray"]
    print(cat, T, T)
    print(c["mse"], c["perceptual"], c["sharpness"])
    for name, m in stats["models"].items():
        for t in MILESTONES:
            v = m["by_steps"][str(t)]
            print(name, t, v["mse"], v["perceptual"], v["sharpness"])
    for name, m in stats["models"].items():
        print(
            f"{name:22s} "
            + "  ".join(
                (
                    f"{block_size}px: {m['by_size'][block_size]['256']['mse']:.4f} / {m['by_size'][block_size]['256']['sharpness']:.2f}"
                    for block_size in ("16", "32", "48")
                )
            )
        )


if __name__ == "__main__":
    main()
