"""Local perception and recurrent updates for texture inpainting."""

import torch
import torch.nn as nn
import torch.nn.functional as F

RGB = 3


def _perception_filters() -> torch.Tensor:
    """Build identity, two Sobel derivatives and the weighted Laplacian."""
    identity = torch.tensor([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]])

    sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 8.0
    sobel_y = sobel_x.t()

    laplacian = torch.tensor([[1.0, 2.0, 1.0], [2.0, -12.0, 2.0], [1.0, 2.0, 1.0]]) / 16.0
    return torch.stack([identity, sobel_x, sobel_y, laplacian])


class NCA(nn.Module):
    """Share one local residual update across positions and time steps."""

    def __init__(self, channels: int = 16, hidden: int = 96, fire_rate: float = 0.5):
        super().__init__()
        self.channels = channels
        self.fire_rate = fire_rate

        filters = _perception_filters()
        self.register_buffer("filters", filters.repeat(channels, 1, 1).unsqueeze(1))

        self.rule = nn.Sequential(
            nn.Conv2d(channels * 4 + 1, hidden, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False),
        )

        nn.init.zeros_(self.rule[-1].weight)

    def perceive(self, state: torch.Tensor) -> torch.Tensor:
        """Apply the fixed bank independently to every state channel."""
        x = F.pad(state, (1, 1, 1, 1), mode="reflect")
        return F.conv2d(x, self.filters, groups=self.channels)

    def step(self, state, image, mask):

        inputs = torch.cat([self.perceive(state), mask], dim=1)
        delta = self.rule(inputs)

        b, _, h, w = state.shape
        fires = (torch.rand(b, 1, h, w, device=state.device) < self.fire_rate).float()
        state = state + delta * fires

        # Keep observed RGB fixed while hidden channels can communicate everywhere.
        rgb = state[:, :RGB] * mask + image * (1.0 - mask)
        return torch.cat([rgb, state[:, RGB:]], dim=1)

    def initial_state(self, image, mask):

        b, _, h, w = image.shape
        hidden_state = torch.zeros(b, self.channels - RGB, h, w, device=image.device)
        return torch.cat([image * (1.0 - mask), hidden_state], dim=1)

    def evolve(self, state, image, mask, steps: int):
        """Continue an existing state through a sequence of shared local updates."""
        for _ in range(steps):
            state = self.step(state, image, mask)
        return state

    def forward(self, image, mask, steps: int):

        return self.evolve(self.initial_state(image, mask), image, mask, steps)
