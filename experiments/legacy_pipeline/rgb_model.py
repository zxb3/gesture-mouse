"""Small RGB CNN and optional causal temporal head, initialized from scratch."""
import torch
from torch import nn
from torch.nn import functional as F


class RGBEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        layers, previous = [], 3
        for width in (24, 48, 96, 128):
            layers.extend([nn.Conv2d(previous, width, 3, stride=2, padding=1, bias=False),
                           nn.GroupNorm(8, width), nn.SiLU(),
                           nn.Conv2d(width, width, 3, padding=1, groups=width, bias=False),
                           nn.GroupNorm(8, width), nn.SiLU()])
            previous = width
        self.layers = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten())

    def forward(self, image):
        return self.layers(image)


class CausalBlock(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.left_padding = 2 * dilation
        self.conv = nn.Conv1d(width, width, 3, dilation=dilation)
        # Normalize each timestamp independently; GroupNorm across time would leak future values.
        self.norm = nn.LayerNorm(width)
        self.dropout = nn.Dropout(.1)

    def forward(self, values):
        result = self.conv(F.pad(values, (self.left_padding, 0)))
        result = self.norm(result.transpose(1, 2)).transpose(1, 2)
        return values + self.dropout(F.silu(result))


class RGBGestureNet(nn.Module):
    def __init__(self, classes=14, variant="temporal", use_geometry=False):
        super().__init__()
        if classes < 2 or variant not in {"frame", "mean", "temporal"}:
            raise ValueError("Invalid RGB classifier configuration")
        if use_geometry and variant != "temporal":
            raise ValueError("Box trajectory is only defined for the temporal variant")
        self.variant = variant
        self.encoder = RGBEncoder()
        self.temporal = (nn.Sequential(*(CausalBlock(128, d) for d in (1, 2, 4)))
                         if variant == "temporal" else nn.Identity())
        self.classifier = nn.Linear(128, classes)
        self.geometry = None
        if use_geometry:
            # Start at the RGB-only function and preserve its random initialization.
            # The small trainable residual can then recover position/scale cues.
            with torch.random.fork_rng(devices=[]):
                self.geometry = nn.Linear(4, 128, bias=False)
                nn.init.zeros_(self.geometry.weight)

    def classify_features(self, features, geometry=None):
        """features: B,T,128. Live inference may reuse cached past frame features."""
        if self.geometry is not None:
            if geometry is None or geometry.shape != (*features.shape[:2], 4):
                raise ValueError("Expected B,T,4 box trajectory for this checkpoint")
            features = features + self.geometry(geometry)
        elif geometry is not None:
            raise ValueError("RGB-only checkpoint does not accept box trajectory")
        if self.variant == "temporal":
            summary = self.temporal(features.transpose(1, 2))[:, :, -1]
        elif self.variant == "mean":
            summary = features.mean(dim=1)
        else:
            summary = features[:, -1]
        return self.classifier(summary)

    def forward(self, clips, geometry=None):
        if clips.ndim != 5 or clips.shape[2] != 3:
            raise ValueError("Expected B,T,3,H,W RGB clips")
        if self.variant == "frame":
            return self.classifier(self.encoder(clips[:, -1]))
        batch, steps, channels, height, width = clips.shape
        features = self.encoder(clips.reshape(batch * steps, channels, height, width))
        return self.classify_features(features.reshape(batch, steps, -1), geometry)
