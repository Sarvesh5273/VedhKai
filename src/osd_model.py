from __future__ import annotations

import random
from typing import Any

import numpy as np
import torch
from torch import nn

from src.osd_data import NUM_OSD_CLASSES


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def inspect_osd_input_channels(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Determine effective input channels from actual audited OSD image metadata.

    OSD JPEGs are stored as 3-channel RGB containers, but if all channels are
    bit-for-bit identical across all audited samples, 1 grayscale input channel
    carries the complete signal without 3x redundant convolutions.
    """
    if not records:
        raise ValueError("Cannot inspect input channels from empty OSD record list")
    raw_channels = sorted({int(r["image_channels"]) for r in records})
    all_identical = all(bool(r.get("channels_identical", False)) for r in records)
    if raw_channels == [1] or all_identical:
        effective = 1
        rationale = (
            "All audited OSD .jpg images have bit-identical R/G/B channels; using 1 grayscale channel."
            if raw_channels != [1]
            else "Audited OSD images are single-channel grayscale."
        )
    elif len(raw_channels) == 1:
        effective = raw_channels[0]
        rationale = f"Distinct multi-channel values observed across {effective} channels."
    else:
        raise ValueError(f"Inconsistent image channel counts in OSD dataset: {raw_channels}")

    return {
        "stored_channels": raw_channels,
        "all_channels_identical": all_identical,
        "effective_in_channels": effective,
        "rationale": rationale,
    }


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class OsdUNet(nn.Module):
    """Separate 3-level U-Net for 5-class OSD segmentation (Sea, Oil, Look-alike, Ship, Land)."""

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = NUM_OSD_CLASSES,
        base_channels: int = 16,
    ) -> None:
        super().__init__()
        if in_channels <= 0 or num_classes < 2 or base_channels <= 0:
            raise ValueError("Require positive channels and num_classes >= 2")
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.base_channels = base_channels

        base = base_channels
        self.enc1 = ConvBlock(in_channels, base)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = ConvBlock(base, base * 2)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = ConvBlock(base * 2, base * 4)
        self.pool3 = nn.MaxPool2d(2)
        self.bottleneck = ConvBlock(base * 4, base * 8)

        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, kernel_size=2, stride=2)
        self.dec3 = ConvBlock(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(base * 2, base)
        self.head = nn.Conv2d(base, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s1 = self.enc1(x)
        s2 = self.enc2(self.pool1(s1))
        s3 = self.enc3(self.pool2(s2))
        b = self.bottleneck(self.pool3(s3))
        d3 = self.dec3(torch.cat([self.up3(b), s3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), s2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), s1], dim=1))
        return self.head(d1)
