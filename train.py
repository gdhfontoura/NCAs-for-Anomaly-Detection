"""Train a neural cellular automaton to reconstruct masked normal textures."""

from training_state import configure, restore, open_log, save_training

import argparse
import csv
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.utils import save_image

from nca import NCA, RGB
from losses import Perceptual, sharpness


def load_images(folder: Path, size: int) -> torch.Tensor:
    """Read sorted RGB PNGs, resize with antialiasing and map intensities to [-1, 1]."""
    paths = sorted(folder.glob("*.png"))
    if not paths:
        raise FileNotFoundError(f"No PNG images found in {folder}")
    images = []
    for path in paths:

        pixels = np.asarray(Image.open(path).convert("RGB"))
        image = torch.from_numpy(pixels.copy()).permute(2, 0, 1).float() / 255.0
        image = F.interpolate(
            image[None], size=(size, size), mode="bilinear", antialias=True, align_corners=False
        )[0]
        images.append(image)
    return torch.stack(images) * 2.0 - 1.0


def sample_holes(b, h, w, rng, block_size_min=8, block_size_max=32, n_max=3) -> torch.Tensor:
    """Draw one or more missing rectangles per training image."""
    mask = torch.zeros(b, 1, h, w)
    for i in range(b):
        for _ in range(rng.randint(1, n_max)):
            lh, lw = rng.randint(block_size_min, block_size_max), rng.randint(
                block_size_min, block_size_max
            )
            y, x = rng.randint(0, h - lh), rng.randint(0, w - lw)
            mask[i, 0, y : y + lh, x : x + lw] = 1.0
    return mask


def grid_mask(h, w, block_size, dy=0, dx=0) -> torch.Tensor:
    """Mask one block in each 2 by 2 group; phase offsets cover every pixel exactly once."""
    yy = ((torch.arange(h) + dy) // block_size) % 2
    xx = ((torch.arange(w) + dx) // block_size) % 2
    return ((yy[:, None] == 0) & (xx[None, :] == 0)).float()


def sample_grids(b, h, w, rng, block_sizes=(8, 16)) -> torch.Tensor:

    mask = torch.zeros(b, 1, h, w)
    for i in range(b):
        block_size = rng.choice(block_sizes)
        mask[i, 0] = grid_mask(
            h, w, block_size, rng.randrange(2 * block_size), rng.randrange(2 * block_size)
        )
    return mask


def sample_batch(images, batch_size, crop_size, rng) -> torch.Tensor:

    n, _, h, w = images.shape
    output = []
    for _ in range(batch_size):
        image = images[rng.randrange(n)]
        y, x = rng.randint(0, h - crop_size), rng.randint(0, w - crop_size)
        image = image[:, y : y + crop_size, x : x + crop_size]
        if rng.random() < 0.5:
            image = image.flip(-1)
        if rng.random() < 0.5:
            image = image.flip(-2)
        output.append(image)
    return torch.stack(output)


def masked_mse(rgb, image, mask) -> torch.Tensor:
    """Mean RGB squared error over the hidden pixels only."""
    return ((rgb - image) ** 2 * mask).sum() / (mask.sum() * RGB)


class Pool:
    """Carry detached states between batches and refresh a subset with new crops."""

    def __init__(self, model, images, size, crop_size, rng, dev, sample_masks=sample_holes):
        self.model, self.images, self.crop_size, self.rng, self.dev = model, images, crop_size, rng, dev
        self.size, self.sample_masks = size, sample_masks
        self.image = sample_batch(images, size, crop_size, rng).to(dev)
        self.mask = sample_masks(size, crop_size, crop_size, rng).to(dev)
        self.state = model.initial_state(self.image, self.mask)
        self.age = torch.zeros(size, dtype=torch.long, device=dev)

    def sample(self, batch_size, refresh):

        idx = torch.tensor(self.rng.sample(range(self.size), batch_size), device=self.dev)
        fresh = idx[:refresh]
        if not len(fresh):
            return idx, self.image[idx], self.mask[idx], self.state[idx]
        self.image[fresh] = sample_batch(self.images, refresh, self.crop_size, self.rng).to(self.dev)
        self.mask[fresh] = self.sample_masks(refresh, self.crop_size, self.crop_size, self.rng).to(
            self.dev
        )
        self.state[fresh] = self.model.initial_state(self.image[fresh], self.mask[fresh])
        self.age[fresh] = 0
        return idx, self.image[idx], self.mask[idx], self.state[idx]

    def put_back(self, idx, state, steps):

        state = state.detach()
        ok = torch.isfinite(state).flatten(1).all(1)
        if not ok.all():
            defects = idx[~ok]
            state[~ok] = self.model.initial_state(self.image[defects], self.mask[defects])
            self.age[defects] = 0
        self.state[idx] = state
        self.age[idx[ok]] += steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", default="grid")
    ap.add_argument("--run", default=None)
    ap.add_argument("--data", default="data/mvtec")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--crop-size", type=int, default=128)

    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--iters", type=int, default=2000)
    ap.add_argument("--steps-min", type=int, default=48)
    ap.add_argument("--steps-max", type=int, default=64)
    ap.add_argument("--pool", type=int, default=0)
    ap.add_argument("--refresh", type=int, default=2)
    ap.add_argument("--weight-perceptual", type=float, default=0.0)
    ap.add_argument("--weight-style", type=float, default=0.0)
    ap.add_argument("--vgg", default="data/vgg16-397923af.pth")
    ap.add_argument("--mask-type", choices=["sparse", "grid", "mixed"], default="sparse")
    ap.add_argument("--grid-sizes", nargs="+", type=int, default=[8, 16])
    ap.add_argument("--channels", type=int, default=16)
    ap.add_argument("--hidden", type=int, default=96)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument(
        "--resume", action="store_true", help="Resume the same run from its last saved update."
    )
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    dev = torch.device(args.device)
    if args.iters < 1 or args.steps_min < 1 or args.steps_max < args.steps_min:
        ap.error("Use positive iterations and an ordered positive step range.")
    if args.pool and (args.pool < args.batch_size or not 0 <= args.refresh <= args.batch_size):
        ap.error("The pool must fit a batch, and refresh must be between zero and the batch size.")
    if args.crop_size > args.size or max(args.grid_sizes) > args.crop_size or args.crop_size < 32:
        ap.error("Use a crop of at least 32 pixels that fits the image and the mask blocks.")
    output = Path("runs") / (args.run or args.category)
    configure(output, args, "nca")

    images = load_images(Path(args.data) / args.category / "train" / "good", args.size)
    if len(images) <= 24:
        raise ValueError("Each category needs at least 25 normal images for the fixed validation split.")
    train, valid = images[:-24], images[-24:]
    print(f"Device: {dev}; normal images: {len(train)} training, {len(valid)} validation")

    c0 = (args.size - args.crop_size) // 2
    val_image = valid[:, :, c0 : c0 + args.crop_size, c0 : c0 + args.crop_size].to(dev)
    val_mask = sample_holes(len(val_image), args.crop_size, args.crop_size, random.Random(123)).to(dev)

    val_grid = sample_grids(
        len(val_image), args.crop_size, args.crop_size, random.Random(124), args.grid_sizes
    ).to(dev)
    error_gray = masked_mse(torch.zeros_like(val_image), val_image, val_mask).item()
    print(f"Gray-fill validation MSE: {error_gray:.5f}")

    model = NCA(args.channels, args.hidden).to(dev)
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters()):,}")
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=[int(args.iters * 0.5), int(args.iters * 0.8)], gamma=0.3
    )

    def sample_masks(b, h, w, r):

        if args.mask_type == "sparse":
            return sample_holes(b, h, w, r)
        grids = sample_grids(b, h, w, r, args.grid_sizes)
        if args.mask_type == "grid":
            return grids
        sparse_masks = sample_holes(b, h, w, r)
        use_grid = torch.tensor([r.random() < 0.5 for _ in range(b)]).view(b, 1, 1, 1)
        return torch.where(use_grid, grids, sparse_masks)

    print(f"Training mask: {args.mask_type}")
    pool = (
        Pool(model, train, args.pool, args.crop_size, rng, dev, sample_masks) if args.pool > 0 else None
    )
    if pool:
        print(
            f"State pool: {args.pool} entries; refreshing {args.refresh} per batch of {args.batch_size}"
        )

    vgg = Perceptual(args.vgg).to(dev)
    print(f"Loss weights: RGB=1, perceptual={args.weight_perceptual}, style={args.weight_style}")

    iteration, training_ema, total_ema, elapsed = 0, None, None, 0.0
    if args.resume:
        iteration, training_ema, total_ema, elapsed = restore(
            output, model, optimizer, scheduler, rng, pool
        )
    log_file = open_log(output / "log.csv", args.resume, iteration)
    log = csv.writer(log_file)
    if not args.resume:
        log.writerow(
            [
                "iter",
                "error_train",
                "error_valid",
                "error_gray",
                "seconds",
                "error_valid_256",
                "mean_pool_age",
                "perceptual_valid",
                "style_valid",
                "sharpness_valid",
                "sharpness_valid_256",
                "total_loss_ema",
                "grid_validation_mse",
            ]
        )
    start = time.time() - elapsed
    for it in range(iteration + 1, args.iters + 1):
        if pool:
            idx, image, mask, initial = pool.sample(args.batch_size, args.refresh)
        else:
            image = sample_batch(train, args.batch_size, args.crop_size, rng).to(dev)
            mask = sample_masks(args.batch_size, args.crop_size, args.crop_size, rng).to(dev)
            initial = model.initial_state(image, mask)
        steps = rng.randint(args.steps_min, args.steps_max)

        state = model.evolve(initial, image, mask, steps)
        error = masked_mse(state[:, :RGB], image, mask)
        loss = error
        if args.weight_perceptual > 0 or args.weight_style > 0:
            perceptual, style = vgg(state[:, :RGB], image, mask)
            loss = error + args.weight_perceptual * perceptual + args.weight_style * style

        optimizer.zero_grad()
        # Backpropagate through the current rollout only.
        loss.backward()

        for p in model.parameters():
            if p.grad is not None:
                p.grad /= p.grad.norm() + 1e-8
        optimizer.step()
        scheduler.step()
        if pool:
            pool.put_back(idx, state, steps)

        objective = loss.item()
        total_ema = objective if total_ema is None else 0.95 * total_ema + 0.05 * objective
        v = error.item()
        training_ema = v if training_ema is None else 0.95 * training_ema + 0.05 * v

        if it % 100 == 0 or it == 1 or it == args.iters:
            with torch.no_grad():
                torch.manual_seed(999)
                stats = model(val_image, val_mask, 64)
                rec = stats[:, :RGB].clamp(-1, 1)
                error_val = masked_mse(rec, val_image, val_mask).item()
                perceptual_val, style_val = (t.item() for t in vgg(rec, val_image, val_mask))
                sharpness_val = sharpness(rec, val_image, val_mask).item()

                stats = model.evolve(stats, val_image, val_mask, 192)
                rec256 = stats[:, :RGB].clamp(-1, 1)
                error_val_256 = masked_mse(rec256, val_image, val_mask).item()
                sharpness_val_256 = sharpness(rec256, val_image, val_mask).item()
                grid_rgb = model(val_image, val_grid, 64)[:, :RGB].clamp(-1, 1)
                grid_mse = masked_mse(grid_rgb, val_image, val_grid).item()
                torch.manual_seed(args.seed + it)
            elapsed = time.time() - start
            age = pool.age.float().mean().item() if pool else 0.0
            print(
                "Iteration / train RGB EMA / validation MSE:",
                it,
                training_ema,
                error_val,
                error_val_256,
                error_gray,
                perceptual_val,
                sharpness_val,
                sharpness_val_256,
                age,
                elapsed,
            )
            log.writerow(
                [
                    it,
                    f"{training_ema:.6f}",
                    f"{error_val:.6f}",
                    f"{error_gray:.6f}",
                    f"{elapsed:.1f}",
                    f"{error_val_256:.6f}",
                    f"{age:.1f}",
                    f"{perceptual_val:.5f}",
                    f"{style_val:.6f}",
                    f"{sharpness_val:.4f}",
                    f"{sharpness_val_256:.4f}",
                    total_ema,
                    grid_mse,
                ]
            )
            log_file.flush()

            if it % 500 == 0 or it == 1 or it == args.iters:

                k = 8
                masked = val_image[:k] * (1 - val_mask[:k])
                figure = torch.cat([val_image[:k], masked, rec[:k]]) * 0.5 + 0.5
                save_image(figure, output / f"samples_{it:05d}.png", nrow=k, padding=2)
                save_training(
                    output,
                    model,
                    optimizer,
                    scheduler,
                    rng,
                    pool,
                    it,
                    (training_ema, total_ema),
                    elapsed,
                )

    log_file.close()
    print(f"Finished after {time.time()-start:.1f} seconds. Outputs: {output}")


if __name__ == "__main__":
    main()
