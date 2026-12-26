"""Bounded complementary corrections to the original cross-modal gates."""
import os
import torch
from torch import nn
import torch.nn.functional as F


class CMI(nn.Module):
    def __init__(self, original_gate, channels=64):
        super().__init__()
        self.feature_mode = os.getenv("RASC_FEATURE_MODE", "inference")
        self.original = original_gate
        hidden = max(8, channels // 2)
        self.correction = nn.Sequential(
            nn.Conv2d(4 * channels, hidden, 1), nn.GELU(),
            nn.Conv2d(hidden, hidden, 5, padding=2, groups=hidden), nn.GELU(),
            nn.Conv2d(hidden, 2 * channels, 1))
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)

    def forward(self, ir, vi):
        base_ir, base_vi = self.original(ir, vi)
        a, b = F.normalize(ir, dim=1), F.normalize(vi, dim=1)
        context = torch.cat([a, b, (a - b).abs(), a * b], dim=1)
        ci, cv = self.correction(context).tanh().chunk(2, dim=1)
        if self.feature_mode == "initial":
            return (base_ir + 0.5 * ci * base_ir * (1 - base_ir),
                    base_vi + 0.5 * cv * base_vi * (1 - base_vi))

        def activity(z):
            low = F.avg_pool2d(z, 3, 1, 1, count_include_pad=False)
            mid = low - F.avg_pool2d(low, 7, 1, 3, count_include_pad=False)
            return F.avg_pool2d(mid.abs().mean(1, keepdim=True), 5, 1, 2, count_include_pad=False)
        i, v = activity(a), activity(b)
        evidence = (i - v) / (i + v + 1e-5)
        balance = 0.5 * (ci - cv) + evidence
        ci, cv = (ci + balance).tanh(), (cv - balance).tanh()
        # Stay in [0,1].
        return (base_ir + 0.8 * ci * base_ir * (1 - base_ir),
                base_vi + 0.8 * cv * base_vi * (1 - base_vi))

    def preserve(self, x, y, source):
        z = x + y
        if self.feature_mode != "inference":
            return z
        rough = source.diff(dim=-1).abs().mean((1,2,3),keepdim=True)
        confidence = ((0.024 - rough) / 0.012).clamp(0, 1)
        z = z + confidence * (0.04 * (z - z.mean((2,3),keepdim=True)) - 0.015 * (y - x))
        return z + 0.014 * (z - F.avg_pool2d(z, 3, 1, 1, count_include_pad=False))
