"""Shared hand encoder, permutation-invariant pooling, optional causal TCN."""
import torch
from torch import nn

from rgb_model import CausalBlock


class LandmarkGestureNet(nn.Module):
    def __init__(self, variant="temporal", classes=14):
        super().__init__()
        if variant not in ("mean", "temporal"):
            raise ValueError("Expected mean or temporal landmark model")
        self.variant = variant
        self.hand_encoder = nn.Sequential(nn.Linear(71, 128), nn.LayerNorm(128), nn.SiLU(),
                                          nn.Linear(128, 128), nn.SiLU())
        self.pair_encoder = nn.Linear(4, 128, bias=False)
        self.temporal = (nn.Sequential(*(CausalBlock(128, d) for d in (1, 2, 4)))
                         if variant == "temporal" else nn.Identity())
        self.classifier = nn.Linear(128, classes)

    def encode_frames(self, features):
        if features.ndim != 4 or features.shape[-2:] != (2, 72):
            raise ValueError("Expected B,T,2,72 hand features")
        masks = features[..., -1:]
        encoded = (self.hand_encoder(features[..., :71]) * masks).sum(dim=2) / 2
        centers = features[..., 68:70]
        difference = (centers[..., 0, :] - centers[..., 1, :]).abs() / 2
        both = masks[..., 0, 0] * masks[..., 1, 0]
        distance = torch.linalg.vector_norm(difference, dim=-1)
        pair = torch.stack((masks[..., 0, 0] + masks[..., 1, 0],
                            difference[..., 0] * both, difference[..., 1] * both, distance * both), dim=-1)
        pair[..., 0] /= 2
        return encoded + self.pair_encoder(pair)

    def classify_features(self, features):
        summary = (self.temporal(features.transpose(1, 2))[:, :, -1]
                   if self.variant == "temporal" else features.mean(dim=1))
        return self.classifier(summary)

    def forward(self, features, unused=None):
        if unused is not None:
            raise ValueError("Landmark model does not accept RGB box features")
        return self.classify_features(self.encode_frames(features))
