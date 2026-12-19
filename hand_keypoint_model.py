"""Single-hand RGB keypoint model and its shared image coordinate transforms."""

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


IMAGE_SIZE = 128
STRIDE = 4
NUM_JOINTS = 21
FINGERTIPS = (4, 8, 12, 16, 20)


def conv(in_channels, channels, stride=1):
    return nn.Sequential(
        nn.Conv2d(in_channels, channels, 3, stride, 1, bias=False),
        nn.BatchNorm2d(channels),
        nn.ReLU(inplace=True),
    )


class HandKeypointModel(nn.Module):
    """Fuse local features with a wider field of view before predicting heatmaps."""

    image_size = IMAGE_SIZE

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(conv(3, 16, 2), conv(16, 24, 2), conv(24, 24))
        self.context = nn.Sequential(
            conv(24, 32, 2), conv(32, 32), conv(32, 48, 2), conv(48, 48),
        )
        self.head = nn.Sequential(conv(72, 32), nn.Conv2d(32, NUM_JOINTS, 1))

    def forward(self, image):
        local = self.stem(image)
        context = F.interpolate(self.context(local), size=local.shape[-2:], mode="bilinear", align_corners=False)
        return self.head(torch.cat((local, context), dim=1))


class HandKeypointPresenceModel(nn.Module):
    """A higher-resolution joint model with a supervised hand presence output."""

    image_size = 192

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(conv(3, 16, 2), conv(16, 24, 2), conv(24, 24))
        self.mid = nn.Sequential(conv(24, 40, 2), conv(40, 40), conv(40, 40))
        self.deep = nn.Sequential(conv(40, 64, 2), conv(64, 96), conv(96, 96), conv(96, 96))
        self.mid_projection = nn.Conv2d(40, 16, 1)
        self.deep_projection = nn.Conv2d(96, 16, 1)
        self.heatmaps = nn.Sequential(conv(56, 28), nn.Conv2d(28, NUM_JOINTS, 1))
        self.presence = nn.Sequential(nn.Linear(192, 48), nn.ReLU(inplace=True), nn.Linear(48, 1))

    def forward(self, image, return_presence=False):
        local = self.stem(image)
        mid = self.mid(local)
        deep = self.deep(mid)
        size = local.shape[-2:]
        context = F.interpolate(self.mid_projection(mid), size=size, mode="bilinear", align_corners=False)
        global_context = F.interpolate(self.deep_projection(deep), size=size, mode="bilinear", align_corners=False)
        logits = self.heatmaps(torch.cat((local, context, global_context), dim=1))
        if return_presence:
            pooled = torch.cat((deep.mean(dim=(-2, -1)), deep.amax(dim=(-2, -1))), dim=1)
            return logits, self.presence(pooled).squeeze(1)
        return logits


class HandKeypointPresenceWideModel(nn.Module):
    """A modestly wider, higher-resolution model trained from random initialization."""

    image_size = 224

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(conv(3, 20, 2), conv(20, 30, 2), conv(30, 30))
        self.mid = nn.Sequential(conv(30, 50, 2), conv(50, 50), conv(50, 50))
        self.deep = nn.Sequential(conv(50, 80, 2), conv(80, 120), conv(120, 120), conv(120, 120))
        self.mid_projection = nn.Conv2d(50, 20, 1)
        self.deep_projection = nn.Conv2d(120, 20, 1)
        self.heatmaps = nn.Sequential(conv(70, 36), nn.Conv2d(36, NUM_JOINTS, 1))
        self.presence = nn.Sequential(nn.Linear(240, 60), nn.ReLU(inplace=True), nn.Linear(60, 1))

    def forward(self, image, return_presence=False):
        local = self.stem(image)
        mid = self.mid(local)
        deep = self.deep(mid)
        size = local.shape[-2:]
        context = F.interpolate(self.mid_projection(mid), size=size, mode="bilinear", align_corners=False)
        global_context = F.interpolate(self.deep_projection(deep), size=size, mode="bilinear", align_corners=False)
        logits = self.heatmaps(torch.cat((local, context, global_context), dim=1))
        if return_presence:
            pooled = torch.cat((deep.mean(dim=(-2, -1)), deep.amax(dim=(-2, -1))), dim=1)
            return logits, self.presence(pooled).squeeze(1)
        return logits


class HandKeypointPresenceXLModel(nn.Module):
    """A larger residual-width heatmap model for more data and finer localization."""

    image_size = 288

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(conv(3, 32, 2), conv(32, 48, 2), conv(48, 48), conv(48, 48))
        self.mid = nn.Sequential(conv(48, 80, 2), conv(80, 80), conv(80, 80), conv(80, 80))
        self.deep = nn.Sequential(
            conv(80, 128, 2), conv(128, 160), conv(160, 160), conv(160, 160), conv(160, 160),
        )
        self.mid_projection = nn.Conv2d(80, 32, 1)
        self.deep_projection = nn.Conv2d(160, 32, 1)
        self.heatmaps = nn.Sequential(conv(112, 64), conv(64, 48), nn.Conv2d(48, NUM_JOINTS, 1))
        self.presence = nn.Sequential(
            nn.Linear(320, 128), nn.ReLU(inplace=True), nn.Dropout(.1), nn.Linear(128, 1),
        )

    def forward(self, image, return_presence=False):
        local = self.stem(image)
        mid = self.mid(local)
        deep = self.deep(mid)
        size = local.shape[-2:]
        context = F.interpolate(self.mid_projection(mid), size=size, mode="bilinear", align_corners=False)
        global_context = F.interpolate(self.deep_projection(deep), size=size, mode="bilinear", align_corners=False)
        logits = self.heatmaps(torch.cat((local, context, global_context), dim=1))
        if return_presence:
            pooled = torch.cat((deep.mean(dim=(-2, -1)), deep.amax(dim=(-2, -1))), dim=1)
            return logits, self.presence(pooled).squeeze(1)
        return logits


def letterbox(bgr, image_size=IMAGE_SIZE):
    """Return square RGB input and the affine map from source to model pixels."""
    height, width = bgr.shape[:2]
    scale = image_size / max(height, width)
    scaled_width = max(1, round(width * scale))
    scaled_height = max(1, round(height * scale))
    left = (image_size - scaled_width) // 2
    top = (image_size - scaled_height) // 2
    resized = cv2.resize(bgr, (scaled_width, scaled_height), interpolation=cv2.INTER_AREA)
    canvas = np.full((image_size, image_size, 3), 114, dtype=np.uint8)
    canvas[top:top + scaled_height, left:left + scaled_width] = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    return canvas, np.array((scaled_width / width, scaled_height / height), np.float32), np.array((left, top), np.float32)


def model_input(rgb):
    return rgb.permute(0, 3, 1, 2).float().div_(127.5).sub_(1)


def decode_heatmaps(logits):
    """Decode each joint to its heatmap cell center in input pixels."""
    width = logits.shape[-1]
    indices = logits.flatten(2).argmax(dim=-1)
    return (torch.stack((indices % width, indices // width), dim=-1).float() + 0.5) * STRIDE - 0.5


def draw_skeleton(bgr, xy):
    result = bgr.copy()
    points = [tuple(point) for point in np.rint(xy).astype(np.int32)]
    colors = ((90, 130, 255), (40, 220, 255), (70, 230, 110), (255, 230, 80), (250, 130, 200))
    width = max(1, min(bgr.shape[:2]) // 180)
    for color, fingertip in zip(colors, FINGERTIPS):
        finger = [points[0], *points[fingertip - 3:fingertip + 1]]
        for start, end in zip(finger, finger[1:]):
            cv2.line(result, start, end, color, width, cv2.LINE_AA)
        for point in finger[1:]:
            cv2.circle(result, point, width + 1, color, -1, cv2.LINE_AA)
    cv2.circle(result, points[0], width + 1, (255, 255, 255), -1, cv2.LINE_AA)
    return result
