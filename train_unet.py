"""Train a U-Net on the same masked reconstruction task."""

from training_state import configure, restore, open_log, save_training

import argparse
import csv
import random
import time
from pathlib import Path

import torch

from models import UNet, count_parameters
from losses import Perceptual, sharpness
from train import load_images, masked_mse, sample_holes, sample_grids, sample_batch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--widths", nargs="+", type=int, default=[32, 64, 128])
    ap.add_argument("--convs", type=int, default=2)
    ap.add_argument("--data", default="data/mvtec")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--crop-size", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--iters", type=int, default=2000)
    ap.add_argument("--weight-perceptual", type=float, default=0.1)
    ap.add_argument("--vgg", default="data/vgg16-397923af.pth")
    ap.add_argument("--grid-sizes", nargs="+", type=int, default=[8, 16])
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument(
        "--resume", action="store_true", help="Resume the same run from its last saved update."
    )
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    dev = torch.device(args.device)
    output = Path("runs") / args.run
    configure(output, args, "unet")

    images = load_images(Path(args.data) / args.category / "train" / "good", args.size)
    if len(images) <= 24:
        raise ValueError("Each category needs at least 25 normal images for the fixed validation split.")
    train, valid = images[:-24], images[-24:]
    c0 = (args.size - args.crop_size) // 2
    val_image = valid[:, :, c0 : c0 + args.crop_size, c0 : c0 + args.crop_size].to(dev)
    val_mask = sample_holes(len(val_image), args.crop_size, args.crop_size, random.Random(123)).to(dev)
    val_grid = sample_grids(
        len(val_image), args.crop_size, args.crop_size, random.Random(124), args.grid_sizes
    ).to(dev)
    error_gray = masked_mse(torch.zeros_like(val_image), val_image, val_mask).item()

    model = UNet(args.widths, args.convs).to(dev)
    print(
        f"U-Net widths {args.widths}, {args.convs} convolutions per stage, {count_parameters(model):,} trainable parameters"
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=[int(args.iters * 0.5), int(args.iters * 0.8)], gamma=0.3
    )
    vgg = Perceptual(args.vgg).to(dev)

    iteration, training_ema, total_ema, elapsed = 0, None, None, 0.0
    if args.resume:
        iteration, training_ema, total_ema, elapsed = restore(
            output, model, optimizer, scheduler, rng, None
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
                "error_valid_grid",
                "perceptual_valid",
                "sharpness_valid",
                "total_loss_ema",
            ]
        )
    start = time.time() - elapsed
    for it in range(iteration + 1, args.iters + 1):
        image = sample_batch(train, args.batch_size, args.crop_size, rng).to(dev)
        mask = sample_grids(args.batch_size, args.crop_size, args.crop_size, rng, args.grid_sizes).to(
            dev
        )
        rec = model(image, mask)
        error = masked_mse(rec, image, mask)
        loss = error
        if args.weight_perceptual > 0:
            loss = error + args.weight_perceptual * vgg(rec, image, mask)[0]
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        objective = loss.item()
        total_ema = objective if total_ema is None else 0.95 * total_ema + 0.05 * objective
        v = error.item()
        training_ema = v if training_ema is None else 0.95 * training_ema + 0.05 * v

        if it % 100 == 0 or it == 1 or it == args.iters:
            with torch.no_grad():
                rec = model(val_image, val_mask).clamp(-1, 1)
                error_val = masked_mse(rec, val_image, val_mask).item()
                perceptual_val = vgg(rec, val_image, val_mask)[0].item()
                sharpness_val = sharpness(rec, val_image, val_mask).item()
                error_grid = masked_mse(
                    model(val_image, val_grid).clamp(-1, 1), val_image, val_grid
                ).item()
            elapsed = time.time() - start
            if it % 500 == 0 or it == 1 or it == args.iters:
                print(
                    "Iteration / train RGB EMA / validation MSE:",
                    it,
                    training_ema,
                    error_val,
                    error_gray,
                    error_grid,
                    perceptual_val,
                    sharpness_val,
                    elapsed,
                )
            log.writerow(
                [
                    it,
                    f"{training_ema:.6f}",
                    f"{error_val:.6f}",
                    f"{error_gray:.6f}",
                    f"{elapsed:.1f}",
                    f"{error_grid:.6f}",
                    f"{perceptual_val:.5f}",
                    f"{sharpness_val:.4f}",
                    total_ema,
                ]
            )
            log_file.flush()
            if it % 500 == 0 or it == 1 or it == args.iters:
                save_training(
                    output,
                    model,
                    optimizer,
                    scheduler,
                    rng,
                    None,
                    it,
                    (training_ema, total_ema),
                    elapsed,
                )
    log_file.close()
    print(f"Finished after {time.time()-start:.1f} seconds. Outputs: {output}")


if __name__ == "__main__":
    main()
