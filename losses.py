"""Frozen VGG features, masked perceptual losses and texture sharpness."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


class Perceptual(nn.Module):

    LAYERS = (3, 8, 15)

    def __init__(self, weights_path: str):
        super().__init__()
        vgg = torchvision.models.vgg16(weights=None)
        vgg.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
        self.network = vgg.features[: max(self.LAYERS) + 1].eval()
        for p in self.network.parameters():
            p.requires_grad_(False)

        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("deviation", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def features(self, x):
        """Read unit-normalized activations at three VGG resolutions."""
        x = ((x + 1.0) / 2.0 - self.mean) / self.deviation
        outputs = []
        for i, layer in enumerate(self.network):
            x = layer(x)
            if i in self.LAYERS:
                outputs.append(x / (x.norm(dim=1, keepdim=True) + 1e-6))
        return outputs

    def forward(self, rec, image, mask):
        with torch.no_grad():
            target = self.features(image)
        perceptual, style = 0.0, 0.0
        for f, a in zip(self.features(rec), target):

            m = F.adaptive_max_pool2d(mask, f.shape[-2:])
            perceptual = perceptual + (((f - a) ** 2).sum(1, keepdim=True) * m).sum() / m.sum()

            fm, am = (f * m).flatten(2), (a * m).flatten(2)
            n = m.flatten(2).sum(-1, keepdim=True).clamp(min=1.0)
            gram_f = fm @ fm.transpose(1, 2) / n
            gram_a = am @ am.transpose(1, 2) / n
            style = style + ((gram_f - gram_a) ** 2).sum((1, 2)).mean()
        return perceptual, style


def _edges(x):

    gray = F.pad(x.mean(1, keepdim=True), (1, 1, 1, 1), mode="replicate")
    sx = (
        torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=x.device).view(
            1, 1, 3, 3
        )
        / 8.0
    )
    gx, gy = F.conv2d(gray, sx), F.conv2d(gray, sx.transpose(2, 3))
    return torch.sqrt(gx**2 + gy**2 + 1e-12)


def sharpness(rec, image, mask) -> torch.Tensor:

    return (_edges(rec) * mask).sum() / (_edges(image) * mask).sum()
