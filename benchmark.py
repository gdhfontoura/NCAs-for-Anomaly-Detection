"""Time a complete tensor-to-image-score inspection of individual test pieces."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from detect import reconstruct_blocks, smooth_map
from evaluate import error_map
from losses import Perceptual
from models import load_model, count_parameters
from patchcore import FeatureExtractor, coreset, nearest_distance
from score import feature_map
from train import load_images


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def measure(inspect, images, device):
    inspect(images[:1])
    synchronize(device)
    baseline = 0
    if device.type == "cuda":
        baseline = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
    timings = []
    for image in images:
        start = time.perf_counter()
        score = inspect(image.unsqueeze(0)).item()
        synchronize(device)
        timings.append(1000 * (time.perf_counter() - start))
        if not np.isfinite(score):
            raise ValueError("Nonfinite image score")
    result = dict(
        images=len(images),
        median_ms=float(np.median(timings)),
        p95_ms=float(np.percentile(timings, 95)),
        samples_ms=timings,
    )
    if device.type == "cuda":
        peak = torch.cuda.max_memory_allocated(device)
        result.update(resident_mib=baseline / 2**20, extra_peak_mib=(peak - baseline) / 2**20)
    return result


@torch.inference_mode()
def run_method(args, method, images, root, device, region):
    if method == "patchcore":
        extractor = FeatureExtractor("data/wide_resnet50_2-95faca4d.pth").to(device)
        normal = load_images(root / "train/good", 256)[:-24, :, region, region]
        features = extractor(normal.to(device))
        memory = coreset(features.permute(0, 2, 3, 1).reshape(-1, features.shape[1]), 0.1)
        del features, normal

        def inspect(image):
            patches = extractor(image[..., region, region])
            query = patches.permute(0, 2, 3, 1).reshape(-1, patches.shape[1])
            return nearest_distance(query, memory).max()

        return {"max_region": measure(inspect, images, device)}
    model = load_model(Path("runs") / f"{args.category}_{method}", device)

    def score_image(image, extractor=None):
        maps = []
        for side in args.block_sizes:
            prediction = reconstruct_blocks(model, image, side, args.steps)
            difference = (
                error_map(prediction, image)
                if extractor is None
                else feature_map(extractor, prediction, image)
            )
            maps.append(smooth_map(difference))
        return torch.stack(maps).mean(0)[..., region, region].max()

    result = {"parameters": count_parameters(model), "color": measure(score_image, images, device)}
    vgg = Perceptual("data/vgg16-397923af.pth").to(device)
    result["features"] = measure(lambda image: score_image(image, vgg), images, device)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--category", default="carpet")
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=["grid", "unet_small", "unet_medium", "unet_long", "patchcore"],
        default=["grid", "unet_small", "unet_long", "patchcore"],
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--block-sizes", nargs="+", type=int, default=[8, 16, 32])
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--center", type=int, default=224)
    parser.add_argument("--n", type=int, default=16)
    parser.add_argument("--output", type=Path, default=Path("results/benchmark.json"))
    args = parser.parse_args()
    if not (1 <= args.center <= 256 and args.n >= 1):
        parser.error("Use a center between 1 and 256 and a positive sample count.")
    device = torch.device(args.device)
    root = Path("data/mvtec") / args.category
    images = load_images(root / "test/good", 256)[: args.n].to(device)
    start = (256 - args.center) // 2
    region = slice(start, start + args.center)
    results = {method: run_method(args, method, images, root, device, region) for method in args.methods}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(settings=vars(args), methods=results), indent=2, default=str))


if __name__ == "__main__":
    main()
