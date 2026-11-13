"""U-Net architecture and checkpoint loading."""

import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from nca import NCA


class UNet(nn.Module):

    def __init__(self, widths=(32, 64, 128), convs: int = 2):
        super().__init__()
        self.widths, self.convs = tuple(widths), convs

        def stage(inputs, output):
            layers = []
            for i in range(convs):
                layers += [
                    nn.Conv2d(
                        inputs if i == 0 else output, output, 3, padding=1, padding_mode="reflect"
                    ),
                    nn.ReLU(),
                ]
            return nn.Sequential(*layers)

        self.encoder = nn.ModuleList()
        previous = 4
        for width in self.widths:
            self.encoder.append(stage(previous, width))
            previous = width
        self.decoder = nn.ModuleList()
        for width in reversed(self.widths[:-1]):
            self.decoder.append(stage(previous + width, width))
            previous = width
        self.output = nn.Conv2d(previous, 3, 1)

    def forward(self, image, mask, steps=None):

        x = torch.cat([image * (1.0 - mask), mask], dim=1)
        skips = []
        for i, stage in enumerate(self.encoder):
            if i > 0:
                x = F.avg_pool2d(x, 2)
            x = stage(x)
            skips.append(x)
        for stage, skip in zip(self.decoder, reversed(skips[:-1])):
            x = F.interpolate(x, size=skip.shape[-2:], mode="nearest")
            x = stage(torch.cat([x, skip], dim=1))
        rgb = self.output(x)
        return rgb * mask + image * (1.0 - mask)


def build_model(config: dict) -> nn.Module:
    """Instantiate the architecture described by a run configuration."""
    if config.get("kind", "nca") == "unet":
        return UNet(config["widths"], config["convs"])
    return NCA(config.get("channels", 16), config.get("hidden", 96))


def load_model(folder, dev) -> nn.Module:
    """Restore inference weights and select evaluation mode."""
    folder = Path(folder)
    file = folder / "config.json"
    config = json.loads(file.read_text(encoding="utf-8")) if file.exists() else {}
    model = build_model(config).to(dev)
    model.load_state_dict(torch.load(folder / "model.pt", map_location=dev, weights_only=True))
    return model.eval()


def count_parameters(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
