"""Shared residual refinements for the encoder and decoder stages."""
import os
import torch
from torch import nn
from torch.nn import functional as F


def smooth(x, window):
    return F.avg_pool2d(x, window, stride=1, padding=window // 2, count_include_pad=False)


class SDE(nn.Module):
    """Refine each modality's encoded detail before cross-modal fusion."""
    def __init__(self, channels=64):
        super().__init__()
        self.feature_mode = os.getenv("RASC_FEATURE_MODE", "inference")
        self.gain = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, features):
        fine = features - smooth(features, 3)
        coarse = features - smooth(features, 7)
        coherence = F.cosine_similarity(fine.float(), coarse.float(), dim=1, eps=1e-5)
        confidence = coherence.clamp(0, 1).unsqueeze(1).to(features.dtype)
        if self.feature_mode == "initial":
            return features + 0.25 * (8 * self.gain).tanh().to(features.dtype) * confidence * fine
        band = coarse - fine
        energy = lambda z: smooth(z.abs().mean(1, keepdim=True), 5)
        mid, high = energy(band), energy(fine)
        strength = (2 * mid / (mid + high + 1e-5)).clamp(0, 1)
        fine = 0.75 * strength * fine + 0.5 * band
        return features + 0.45 * (8 * self.gain).tanh().to(features.dtype) * confidence * fine

    def passband(self, x):
        if self.feature_mode != "inference":
            return x
        return x + 0.004 * (x - smooth(x, 3))
