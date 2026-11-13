"""Compute ROC curves and illustrate the four mask phases."""

import json
from pathlib import Path

import torch

from evaluate import DEV, load_masks, colorize, error_map, run_model, save_grid
from detect import reconstruct_blocks, smooth_map
from nca import NCA
from train import load_images, grid_mask

T, CENTER, STEPS = 256, 224, 128
CONFIGURATIONS = {
    "grid": [("grid", 16), ("grid_pool_perceptual", 8), ("grid_grid", 8)],
    "carpet": [("carpet_pool_perceptual", 16), ("carpet_grid", 16)],
}


def roc_curve(score, positive, n=51):
    """Sample the ROC envelope on an evenly spaced false-positive-rate grid."""
    pos, neg = score[positive], score[~positive]
    thresholds = torch.sort(score, descending=True).values
    fpr = torch.tensor([(neg >= t).float().mean().item() for t in thresholds])
    tpr = torch.tensor([(pos >= t).float().mean().item() for t in thresholds])
    grid = torch.linspace(0, 1, n)
    return [max([0.0] + tpr[fpr <= g + 1e-9].tolist()) for g in grid]


def load_model(name):
    model = NCA().to(DEV)
    model.load_state_dict(
        torch.load(Path("runs") / name / "model.pt", map_location=DEV, weights_only=True)
    )
    return model.eval()


def main():
    output = Path("results/detection")
    a = (T - CENTER) // 2
    center = slice(a, a + CENTER)
    (output / "figs").mkdir(parents=True, exist_ok=True)
    stats = {}
    for cat, configs in CONFIGURATIONS.items():
        root = Path("data/mvtec") / cat
        kinds = ["good"] + sorted(
            d.name for d in (root / "test").iterdir() if d.is_dir() and d.name != "good"
        )
        imgs = torch.cat([load_images(root / "test" / t, T) for t in kinds]).to(DEV)
        kind_image = [t for t in kinds for _ in (root / "test" / t).glob("*.png")]
        defective = torch.tensor([t != "good" for t in kind_image])
        stats[cat] = {}
        for name, block_size in configs:
            model = load_model(name)
            score_map = smooth_map(
                error_map(reconstruct_blocks(model, imgs, block_size, STEPS), imgs)
            ).cpu()
            scores = score_map[..., center, center].flatten(1).amax(1) * 255
            stats[cat][f"{name}_{block_size}"] = {
                "roc": roc_curve(scores, defective),
                "scores": {
                    t: [round(p, 2) for p, ti in zip(scores.tolist(), kind_image) if ti == t]
                    for t in kinds
                },
            }

    root = Path("data/mvtec/grid")
    image = load_images(root / "test" / "broken", T)[3:4].to(DEV)
    mask_tensor = load_masks(root / "ground_truth" / "broken", T)[3:4]
    model = load_model("grid_grid")
    frames = [image.cpu()]
    for dy, dx in [(0, 0), (0, 16), (16, 0), (16, 16)]:
        mask = grid_mask(T, T, 16, dy, dx).to(DEV)[None, None]
        frames.append((image * (1 - mask)).cpu())
    rec = reconstruct_blocks(model, image, 16, STEPS)
    score_map = smooth_map(error_map(rec, image)).cpu()
    frames += [rec.cpu(), colorize(score_map, vmax=0.2), (mask_tensor * 2 - 1).expand(-1, 3, -1, -1)]
    save_grid(torch.cat(frames), output / "figs" / "rounds_grid.png", nrow=4)

    (output / "roc_curves.json").write_text(json.dumps(stats), encoding="utf-8")
    for cat, d in stats.items():
        for name, v in d.items():
            print(cat, name, [round(x, 2) for x in v["roc"][::5]])
            print(
                {
                    t: (round(min(p), 1), round(sorted(p)[len(p) // 2], 1), round(max(p), 1))
                    for t, p in v["scores"].items()
                }
            )


if __name__ == "__main__":
    main()
