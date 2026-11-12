"""Reconstruction metrics, image utilities and initial evaluation."""

import argparse
import json
import math
import random
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.utils import save_image

from nca import NCA, RGB
from train import load_images, masked_mse, sample_holes

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def psnr(mse: float) -> float:

    return 10.0 * math.log10(4.0 / mse)


def metrics(rec, image, mask) -> dict:
    mse = masked_mse(rec, image, mask).item()

    mae = ((rec - image).abs() * mask).sum().item() / (mask.sum().item() * RGB) * 127.5
    return {"mse": mse, "psnr": psnr(mse), "mae_255": mae}


@torch.no_grad()
def run_model(model, image, mask, steps, seed=0, batch_size=16):
    """Use the same random seed across comparisons and return reconstructed RGB."""
    torch.manual_seed(seed)
    parts = []
    for i in range(0, len(image), batch_size):
        state = model(image[i : i + batch_size], mask[i : i + batch_size], steps)
        parts.append(state[:, :RGB].clamp(-1, 1))
    return torch.cat(parts)


@torch.no_grad()
def diffusion(image, mask, iters=3000):

    x = image * (1 - mask)
    for _ in range(iters):
        p = F.pad(x, (1, 1, 1, 1), mode="replicate")
        mean = (p[:, :, :-2, 1:-1] + p[:, :, 2:, 1:-1] + p[:, :, 1:-1, :-2] + p[:, :, 1:-1, 2:]) / 4
        x = mean * mask + image * (1 - mask)
    return x


def error_map(rec, image):

    return (rec - image).abs().mean(1, keepdim=True) / 2.0


def colorize(e, vmax):

    t = (e / max(float(vmax), 1e-12)).clamp(0, 1)
    color = torch.cat([(3 * t).clamp(0, 1), (3 * t - 1).clamp(0, 1), (3 * t - 2).clamp(0, 1)], dim=1)
    return color * 2 - 1


def save_grid(tensor, path, nrow, scale=1):

    if scale != 1:
        tensor = F.interpolate(tensor, scale_factor=scale, mode="nearest")
    save_image(tensor * 0.5 + 0.5, path, nrow=nrow, padding=2, pad_value=1.0)


def load_masks(folder: Path, size: int) -> torch.Tensor:
    """Resize binary annotations by area and apply the original 0.3 occupancy threshold."""
    output = []
    for path in sorted(folder.glob("*.png")):
        m = torch.from_numpy(np.asarray(Image.open(path).convert("L")).copy()).float() / 255.0
        m = F.interpolate(m[None, None], size=(size, size), mode="area")[0]
        output.append((m > 0.3).float())
    return torch.stack(output)


def load_test_split(root, size):
    """Load normal and defective images in the same order as their annotations."""
    kinds = sorted(p.name for p in (root / "test").iterdir() if p.is_dir() and p.name != "good")
    images, masks, labels = [], [], []
    for kind in ["good", *kinds]:
        folder = root / "test" / kind
        batch = load_images(folder, size)
        if kind == "good":
            annotations = torch.zeros(len(batch), 1, size, size)
        else:
            ground_truth = root / "ground_truth" / kind
            stems = sorted(p.stem for p in folder.glob("*.png"))
            annotated = sorted(p.stem.removesuffix("_mask") for p in ground_truth.glob("*.png"))
            if stems != annotated:
                raise ValueError(f"Image and mask filenames differ in {root.name}/{kind}.")
            annotations = load_masks(ground_truth, size)
        images.append(batch)
        masks.append(annotations)
        labels.extend([kind] * len(batch))
    return torch.cat(images), torch.cat(masks), labels, kinds


def auroc(score: torch.Tensor, positive: torch.Tensor) -> float:
    """Compute the probability of correct ranking with half credit for ties."""
    score = score.flatten().cpu()
    positive = positive.flatten().bool().cpu()
    if score.shape != positive.shape or not torch.isfinite(score).all():
        raise ValueError("Scores must be finite and paired with one label each.")
    count = int(positive.sum())
    negatives = score.numel() - count
    if not count or not negatives:
        raise ValueError("AUROC requires both classes.")
    values, order = score.sort()
    _, sizes = torch.unique_consecutive(values, return_counts=True)
    ends = sizes.cumsum(0)
    midranks = ends.double() - (sizes.double() - 1) / 2
    rank_sum = midranks.repeat_interleave(sizes)[positive[order]].sum().item()
    return (rank_sum - count * (count + 1) / 2) / (count * negatives)


def square_mask(n, size, block_size, rng):
    b = torch.zeros(n, 1, size, size)
    for i in range(n):
        y, x = rng.randint(0, size - block_size), rng.randint(0, size - block_size)
        b[i, 0, y : y + block_size, x : x + block_size] = 1.0
    return b


@torch.no_grad()
def reconstruct_grid(model, image, block_size=16, steps=64):

    _, _, h, w = image.shape
    yy = (torch.arange(h, device=image.device) // block_size) % 2
    xx = (torch.arange(w, device=image.device) // block_size) % 2
    output = torch.zeros_like(image)
    for oy in (0, 1):
        for ox in (0, 1):
            mask = (
                ((yy[:, None] == oy) & (xx[None, :] == ox))
                .float()[None, None]
                .expand(len(image), -1, -1, -1)
            )
            rec = run_model(model, image, mask, steps, seed=10 + 2 * oy + ox)
            output = output + rec * mask
    return output


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", default="grid")
    ap.add_argument("--data", default="data/mvtec")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--output", default="results/reconstruction")
    args = ap.parse_args()

    root = Path(args.data) / args.category
    output = Path(args.output)
    figs = output / "figs"
    figs.mkdir(parents=True, exist_ok=True)
    T = args.size
    stats = {}

    model = NCA().to(DEV)
    model.load_state_dict(torch.load(Path("runs") / args.category / "model.pt", map_location=DEV))
    model.eval()
    stats["parameters"] = sum(p.numel() for p in model.parameters())

    valid = load_images(root / "train" / "good", T)[-24:].to(DEV)
    test_normal = load_images(root / "test" / "good", T).to(DEV)
    stats["n_valid"], stats["n_test_normal"] = len(valid), len(test_normal)

    stats["inpainting"] = {}
    stored = {}
    for name, imgs, without in [("validation", valid, 7), ("test_without_defect", test_normal, 8)]:
        mask = sample_holes(len(imgs), T, T, random.Random(without), n_max=6).to(DEV)
        gray = torch.zeros_like(imgs)
        diff = diffusion(imgs, mask)
        execs = [run_model(model, imgs, mask, 64, seed=s) for s in range(5)]
        mses = [masked_mse(r, imgs, mask).item() for r in execs]
        stats["inpainting"][name] = {
            "masked_fraction": mask.mean().item(),
            "gray": metrics(gray, imgs, mask),
            "diffusion": metrics(diff, imgs, mask),
            "nca": metrics(execs[0], imgs, mask),
            "nca_mse_mean_5_seeds": float(np.mean(mses)),
            "nca_mse_deviation_5_seeds": float(np.std(mses)),
        }
        stored[name] = (imgs, mask, diff, execs[0])

    stats["by_size"] = []
    examples_size = []
    for block_size in [8, 16, 24, 32, 48, 64]:
        mask = square_mask(len(valid), T, block_size, random.Random(100 + block_size)).to(DEV)
        r64 = run_model(model, valid, mask, 64)
        r256 = run_model(model, valid, mask, 256)
        stats["by_size"].append(
            {
                "block_size": block_size,
                "gray": masked_mse(torch.zeros_like(valid), valid, mask).item(),
                "diffusion": masked_mse(diffusion(valid, mask), valid, mask).item(),
                "nca_64": masked_mse(r64, valid, mask).item(),
                "nca_256": masked_mse(r256, valid, mask).item(),
            }
        )

        c = torch.zeros(1, 1, T, T, device=DEV)
        a = T // 2 - block_size // 2
        c[:, :, a : a + block_size, a : a + block_size] = 1
        im = valid[3:4]
        rec64, rec256 = run_model(model, im, c, 64), run_model(model, im, c, 256)
        crop_slice = slice(T // 2 - 64, T // 2 + 64)
        examples_size.append(
            [t[:, :, crop_slice, crop_slice] for t in (im * (1 - c), rec64, rec256, im)]
        )
    rows = [torch.cat([e[k] for e in examples_size]) for k in range(4)]
    save_grid(torch.cat(rows), figs / "sizes.png", nrow=6)

    imgs, mask, _, _ = stored["validation"]
    torch.manual_seed(0)
    with torch.no_grad():
        state = model.initial_state(imgs, mask)
        curve = [{"step": 0, "mse": masked_mse(state[:, :RGB], imgs, mask).item()}]
        for t in range(1, 513):
            state = model.step(state, imgs, mask)
            if t % 4 == 0:
                curve.append(
                    {"step": t, "mse": masked_mse(state[:, :RGB].clamp(-1, 1), imgs, mask).item()}
                )
    stats["by_steps"] = curve

    for name, k in [("validation", 5), ("test_without_defect", 5)]:
        imgs, mask, diff, rec = stored[name]
        error = colorize(error_map(rec, imgs) * mask, vmax=0.25)
        save_grid(
            torch.cat([imgs[:k], imgs[:k] * (1 - mask[:k]), rec[:k], error[:k]]),
            figs / f"reconstructions_{name}.png",
            nrow=k,
        )
    imgs, mask, diff, rec = stored["validation"]
    k = 4
    save_grid(
        torch.cat([imgs[:k], imgs[:k] * (1 - mask[:k]), diff[:k], rec[:k]]),
        figs / "references.png",
        nrow=k,
    )

    im = valid[5:6]
    b = torch.zeros(1, 1, T, T, device=DEV)
    b[:, :, 112:144, 112:144] = 1
    crop_slice = slice(80, 176)
    frames, milestones = [], [0, 4, 8, 16, 24, 32, 48, 64, 128, 256]
    torch.manual_seed(0)
    with torch.no_grad():
        state = model.initial_state(im, b)
        for t in range(0, 257):
            if t in milestones:
                frames.append(state[:, :RGB, crop_slice, crop_slice].clamp(-1, 1))
            if t == 64:
                state64 = state.clone()
            state = model.step(state, im, b)
    frames.append(im[:, :, crop_slice, crop_slice])
    save_grid(torch.cat(frames), figs / "evolution.png", nrow=len(frames), scale=2)
    stats["evolution_milestones"] = milestones

    hidden_state = state64[0, RGB:, crop_slice, crop_slice]
    lo = hidden_state.amin(dim=(1, 2), keepdim=True)
    hi = hidden_state.amax(dim=(1, 2), keepdim=True)
    hidden_state = ((hidden_state - lo) / (hi - lo + 1e-8) * 2 - 1)[:, None].expand(-1, 3, -1, -1)
    save_grid(
        torch.cat([state64[:, :RGB, crop_slice, crop_slice].clamp(-1, 1), hidden_state]),
        figs / "hidden_state.png",
        nrow=7,
        scale=2,
    )

    rec_image = valid[5:6, :, 64:192, 64:192]
    reference_stats = torch.cat(
        [rec_image, torch.zeros(1, model.channels - RGB, 128, 128, device=DEV)], dim=1
    )
    with torch.no_grad():
        p = model.perceive(reference_stats)[0, :4]
    vis = torch.stack([p[0], (p[1] * 6).clamp(-1, 1), (p[2] * 6).clamp(-1, 1), (p[3] * 6).clamp(-1, 1)])
    save_grid(vis[:, None].expand(-1, 3, -1, -1), figs / "perception.png", nrow=4, scale=2)

    kinds = sorted(d.name for d in (root / "test").iterdir() if d.is_dir() and d.name != "good")
    rec_normal = reconstruct_grid(model, test_normal)
    error_normal = error_map(rec_normal, test_normal)
    smooth = lambda e: F.avg_pool2d(e, 9, stride=1, padding=4)
    scores_image = [smooth(error_normal).flatten(1).amax(1).cpu()]
    labels_image = [torch.zeros(len(test_normal))]
    scores_pixel = [smooth(error_normal).flatten().cpu()]
    labels_pixel = [torch.zeros(error_normal.numel())]
    stats["test"] = {"mean_normal_error": error_normal.mean().item() * 255, "by_type": {}}
    columns = []
    scores_normal = scores_image[0]
    for kind in kinds:
        imgs = load_images(root / "test" / kind, T).to(DEV)
        mask_tensor = load_masks(root / "ground_truth" / kind, T).to(DEV)
        rec = reconstruct_grid(model, imgs)
        error = error_map(rec, imgs)
        inside = (error * mask_tensor).sum().item() / mask_tensor.sum().item()
        outside = (error * (1 - mask_tensor)).sum().item() / (1 - mask_tensor).sum().item()
        p_image = smooth(error).flatten(1).amax(1).cpu()
        stats["test"]["by_type"][kind] = {
            "n": len(imgs),
            "mean_defect_area_pct": mask_tensor.mean().item() * 100,
            "error_inside_defects": inside * 255,
            "error_outside_defects": outside * 255,
            "ratio_inside_outside": inside / outside,
            "image_auroc": auroc(
                torch.cat([scores_normal, p_image]),
                torch.cat([torch.zeros(len(scores_normal)), torch.ones(len(p_image))]),
            ),
        }
        scores_image.append(p_image)
        labels_image.append(torch.ones(len(imgs)))
        scores_pixel.append(smooth(error).flatten().cpu())
        labels_pixel.append(mask_tensor.flatten().cpu())
        i = int(mask_tensor.flatten(1).sum(1).argmax())
        columns.append(
            (
                imgs[i : i + 1],
                (mask_tensor[i : i + 1] * 2 - 1).expand(-1, 3, -1, -1),
                rec[i : i + 1],
                colorize(error[i : i + 1], vmax=0.25),
            )
        )
    stats["test"]["kinds"] = kinds
    stats["test"]["image_auroc"] = auroc(torch.cat(scores_image), torch.cat(labels_image))
    stats["test"]["pixel_auroc"] = auroc(torch.cat(scores_pixel), torch.cat(labels_pixel))
    save_grid(
        torch.cat([torch.cat([c[k] for c in columns]) for k in range(4)]),
        figs / "defects.png",
        nrow=len(kinds),
    )
    k = 5
    save_grid(
        torch.cat([test_normal[:k], rec_normal[:k], colorize(error_normal[:k], vmax=0.25)]),
        figs / "grid_without_defect.png",
        nrow=k,
    )

    for it in ("00001", "00500", "02000"):
        source = Path("runs") / args.category / f"samples_{it}.png"
        if source.exists():
            shutil.copy(source, figs / f"train_{it}.png")
    with open(Path("runs") / args.category / "log.csv") as f:
        rows = [l.strip().split(",") for l in f.readlines()[1:]]
    stats["curve_train"] = [
        {"iter": int(l[0]), "train": float(l[1]), "valid": float(l[2]), "elapsed": float(l[4])}
        for l in rows
    ]
    stats["error_gray_train"] = float(rows[0][3])

    (output / "statistics.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in stats.items() if k not in ("by_steps", "curve_train")}, indent=1))
    print(
        [
            (c["step"], round(c["mse"], 4))
            for c in stats["by_steps"]
            if c["step"] in (0, 8, 16, 32, 48, 64, 96, 128, 192, 256, 384, 512)
        ]
    )


if __name__ == "__main__":
    main()
