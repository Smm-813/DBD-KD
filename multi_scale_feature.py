from __future__ import annotations

import math
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiScaleFeatureExtractor(nn.Module):


    def __init__(self, in_channels: int, out_channels: int):

        super().__init__()

        self.branch3 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

        self.branch5 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

        self.branch7 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

        self.branch_pool = nn.Sequential(
            nn.MaxPool2d(kernel_size=3, stride=1, padding=1),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

        self.branch_identity = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:

        return {
            'scale3': self.branch3(x),
            'scale5': self.branch5(x),
            'scale7': self.branch7(x),
            'pool': self.branch_pool(x),
            'identity': self.branch_identity(x),
        }


class MultiScaleFusionBlock(nn.Module):


    def __init__(self, in_channels: int, out_channels: int):

        super().__init__()

        self.branch3 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

        self.branch5 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

        self.branch7 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

        self.branch_pool = nn.Sequential(
            nn.MaxPool2d(kernel_size=3, stride=1, padding=1),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

        self.fusion = nn.Sequential(
            nn.Conv2d(out_channels * 4, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        features = [
            self.branch3(x),      # [B, C_out, H, W]
            self.branch5(x),      # [B, C_out, H, W]
            self.branch7(x),      # [B, C_out, H, W]
            self.branch_pool(x)   # [B, C_out, H, W]
        ]
        fused = torch.cat(features, dim=1)  # [B, 4*C_out, H, W]
        return self.fusion(fused)  # [B, C_out, H, W]


class MultiScaleFeatureAdapter(nn.Module):


    def __init__(self, out_channels: int = 256, trainable: bool = True):

        super().__init__()
        self.out_channels = out_channels
        self.trainable = trainable
        self.blocks = nn.ModuleDict()

    def forward(self, x: torch.Tensor, key: str) -> torch.Tensor:

        safe_key = key.replace('.', '_').replace('/', '_')

        if safe_key not in self.blocks:
            block = MultiScaleFusionBlock(x.shape[1], self.out_channels)
            self.blocks[safe_key] = block.to(x.device)
            if not self.trainable:
                self.blocks[safe_key].requires_grad_(False)

        return self.blocks[safe_key](x)


class GaussianWeightFactory:


    def __init__(self, sigma: float = 1.5, focus_high: bool = True):

        self.sigma = sigma
        self.focus_high = focus_high
        self.cache = {}

    def _build(self, height: int, width: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:

        y = torch.linspace(-(height - 1) / 2.0, (height - 1) / 2.0, height, device=device, dtype=dtype)
        x = torch.linspace(-(width - 1) / 2.0, (width - 1) / 2.0, width, device=device, dtype=dtype)
        yy, xx = torch.meshgrid(y, x, indexing="ij")  # yy: [H, W], xx: [H, W]

        sigma_sq = self.sigma ** 2
        gaussian = torch.exp(-(xx ** 2 + yy ** 2) / (2 * sigma_sq)) / (2 * math.pi * sigma_sq)

        gaussian = gaussian / gaussian.max().clamp_min(1e-12)

        if self.focus_high:
            gaussian = 1.0 - gaussian

        return gaussian.unsqueeze(0).unsqueeze(0)

    def get(self, height: int, width: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:

        key = (height, width, device, dtype)
        if key not in self.cache:
            self.cache[key] = self._build(height, width, device, dtype)
        return self.cache[key]

def fft_magnitude(feature_map: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:

    feature_map = feature_map.float()

    fft = torch.fft.fft2(feature_map, norm="ortho")
    magnitude = torch.abs(fft)  # [B, C, H, W]
    return magnitude.clamp_min(eps)


def frequency_alignment_loss(
    teacher_mag: torch.Tensor,
    student_mag: torch.Tensor,
    gaussian_weight: torch.Tensor,
    reduction: str = 'mean',
) -> torch.Tensor:

    if teacher_mag.shape != student_mag.shape:
        raise ValueError(
            f"teacher_mag  student_mag ，"
            f" {teacher_mag.shape}  {student_mag.shape}"
        )
    if gaussian_weight.shape[-2:] != teacher_mag.shape[-2:]:
        raise ValueError(
            f"，"
            f" {gaussian_weight.shape[-2:]}  {teacher_mag.shape[-2:]}"
        )

    diff = (teacher_mag - student_mag) ** 2  # [B, C, H, W]
    weighted = diff * gaussian_weight  # [B, C, H, W]

    if reduction == 'mean':
        return weighted.mean()
    elif reduction == 'none':
        return weighted.mean(dim=[1, 2, 3])
    else:
        raise ValueError(f" reduction Parameters: {reduction}， 'mean'  'none'")
