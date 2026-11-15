"""Reduced PatchCore with local descriptors and nearest-neighbor search."""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import torchvision

from evaluate import load_test_split, DEV, auroc
from detect import evaluate_maps
from train import load_images


class FeatureExtractor(torch.nn.Module):

    def __init__(self, weights_path):
        super().__init__()
        network = torchvision.models.wide_resnet50_2(weights=None)
        network.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
        self.start = torch.nn.Sequential(
            network.conv1, network.bn1, network.relu, network.maxpool, network.layer1
        )
        self.stage2, self.stage3 = network.layer2, network.layer3
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("deviation", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.eval()

    @torch.no_grad()
    def forward(self, x, batch_size=16):

        parts = []
        for i in range(0, len(x), batch_size):
            y = ((x[i : i + batch_size] + 1) / 2 - self.mean) / self.deviation
            f2 = self.stage2(self.start(y))
            f3 = self.stage3(f2)
            f2 = F.avg_pool2d(f2, 3, stride=1, padding=1)
            f3 = F.avg_pool2d(f3, 3, stride=1, padding=1)
            f3 = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
            parts.append(torch.cat([f2, f3], dim=1))
        return torch.cat(parts)


def coreset(memory, fraction, seed=0):
    """Keep representative normal descriptors with greedy farthest-point sampling in a projected space."""
    if not 0 < fraction <= 1:
        raise ValueError("Coreset fraction must lie in (0, 1].")
    g = torch.Generator(device="cpu").manual_seed(seed)
    proj = torch.randn(memory.shape[1], 128, generator=g).to(memory.device) / 128**0.5
    z = memory @ proj
    n = len(z)
    selected = [int(torch.randint(n, (1,), generator=g))]
    dist = (z - z[selected[0]]).pow(2).sum(1)
    for _ in range(max(1, int(n * fraction)) - 1):
        k = int(dist.argmax())
        selected.append(k)
        dist = torch.minimum(dist, (z - z[k]).pow(2).sum(1))
    return memory[selected]


def nearest_distance(query, memory, block=4096):
    """Find the closest memory vector to each query, processing bounded chunks."""
    return torch.cat(
        [torch.cdist(query[i : i + block], memory).amin(1) for i in range(0, len(query), block)]
    )


def gaussian_smooth(score_map, sigma=4.0):
    radius = int(3 * sigma)
    x = torch.arange(-radius, radius + 1, dtype=torch.float32, device=score_map.device)
    k = torch.exp(-(x**2) / (2 * sigma**2))
    k = (k / k.sum()).view(1, 1, 1, -1)
    score_map = F.conv2d(F.pad(score_map, (radius, radius, 0, 0), mode="reflect"), k)
    return F.conv2d(F.pad(score_map, (0, 0, radius, radius), mode="reflect"), k.transpose(2, 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--categories", nargs="+", default=["carpet", "grid", "leather", "tile", "wood"])
    ap.add_argument("--weights", default="data/wide_resnet50_2-95faca4d.pth")
    ap.add_argument("--fraction", type=float, default=0.1)
    ap.add_argument("--data", default="data/mvtec")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--center", type=int, default=224)
    ap.add_argument("--output", default="results/comparison")
    args = ap.parse_args()

    if not 1 <= args.center <= args.size:
        ap.error("The evaluation region must fit inside the image.")
    T = args.size
    a = (T - args.center) // 2
    center = slice(a, a + args.center)
    extractor = FeatureExtractor(args.weights).to(DEV)
    stats = {
        "fraction": args.fraction,
        "parameters_extractor": sum(p.numel() for p in extractor.parameters()),
        "categories": {},
    }
    for cat in args.categories:
        root = Path(args.data) / cat

        train = load_images(root / "train" / "good", T)[:-24][..., center, center].to(DEV)
        t0 = time.time()
        f = extractor(train)
        dim, hf, wf = f.shape[1:]
        memory = coreset(f.permute(0, 2, 3, 1).reshape(-1, dim), args.fraction)
        t_memory = time.time() - t0

        imgs, masks, kind_image, kinds = load_test_split(root, T)
        imgs, masks = imgs[..., center, center].to(DEV), masks[..., center, center]
        fq = extractor(imgs)
        d = nearest_distance(fq.permute(0, 2, 3, 1).reshape(-1, dim), memory).view(len(imgs), 1, hf, wf)
        maps = gaussian_smooth(
            F.interpolate(d, size=imgs.shape[-2:], mode="bilinear", align_corners=False)
        ).cpu()
        r = evaluate_maps(maps, masks, kind_image, kinds)

        scores = d.flatten(1).amax(1).cpu()
        labels = torch.tensor([kind != "good" for kind in kind_image])
        r["image_auroc_smoothed_map"] = r["image_auroc"]
        r["image_auroc_max_region"] = auroc(scores, labels)
        r["image_auroc"] = r["image_auroc_max_region"]
        for kind, values in r["by_type"].items():
            selected = torch.tensor([label in ("good", kind) for label in kind_image])
            values["image_auroc_smoothed_map"] = values["image_auroc"]
            values["image_auroc"] = auroc(scores[selected], labels[selected])
        r.update(
            {
                "memory_vectors": len(memory),
                "dimension": dim,
                "memory_mb": memory.numel() * 4 / 2**20,
                "seconds_memory": t_memory,
                "image_labels": kind_image,
                "per_image": [v for v in scores.tolist()],
            }
        )
        stats["categories"][cat] = r
        print(
            f"{cat:8s} AUROC image {r['image_auroc_max_region']:.3f} (smoothed map {r['image_auroc_smoothed_map']:.3f}) | pixel {r['pixel_auroc']:.3f} | memory {len(memory)} x {dim} = {r['memory_mb']:.0f} MB | {t_memory:.0f}s | "
            + "  ".join((f"{t[:8]} {v['image_auroc']:.2f}" for t, v in r["by_type"].items()))
        )
        del memory, f, fq
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "patchcore.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    cs = stats["categories"].values()
    print(
        sum((c["image_auroc_max_region"] for c in cs)) / len(cs),
        sum((c["pixel_auroc"] for c in cs)) / len(cs),
    )


if __name__ == "__main__":
    main()
