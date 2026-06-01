from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from .cbam import CBAM
from .hrnet_w32 import HRNetW32Backbone


class LandmarkModel(nn.Module):
    def __init__(self, num_landmarks: int, use_cbam: bool = True) -> None:
        super().__init__()
        self.num_landmarks = num_landmarks
        self.use_cbam = use_cbam

        self.backbone = HRNetW32Backbone()
        if use_cbam:
            self.cbam_s2 = nn.ModuleList([CBAM(32), CBAM(64)])
            self.cbam_s3 = nn.ModuleList([CBAM(32), CBAM(64), CBAM(128)])
            self.cbam_s4 = nn.ModuleList([CBAM(32), CBAM(64), CBAM(128), CBAM(256)])
        else:
            self.cbam_s2 = nn.ModuleList([nn.Identity(), nn.Identity()])
            self.cbam_s3 = nn.ModuleList([nn.Identity(), nn.Identity(), nn.Identity()])
            self.cbam_s4 = nn.ModuleList([nn.Identity(), nn.Identity(), nn.Identity(), nn.Identity()])

        self.head = nn.Conv2d(32, num_landmarks, kernel_size=1, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # The backbone returns 4 branches at stage4. We apply CBAM to each branch.
        xs = self.backbone.stem(x)

        s2 = [tr(xs) for tr in self.backbone.transition1]
        s2 = self.backbone.stage2(s2)
        s2 = [m(t) for m, t in zip(self.cbam_s2, s2)]

        s3 = self.backbone._apply_transition(s2, self.backbone.transition2)
        s3 = self.backbone.stage3(s3)
        s3 = [m(t) for m, t in zip(self.cbam_s3, s3)]

        s4 = self.backbone._apply_transition(s3, self.backbone.transition3)
        s4 = self.backbone.stage4(s4)
        s4 = [m(t) for m, t in zip(self.cbam_s4, s4)]

        # Use highest resolution branch (1/4 scale, 128x128 for 512 input)
        y = self.head(s4[0])
        return y

    def load_pretrained_backbone(self, checkpoint_path: str | Path) -> tuple[int, int]:
        """Best-effort load of matching backbone keys from a checkpoint."""
        ckpt = torch.load(checkpoint_path, map_location="cpu")
        if isinstance(ckpt, dict) and "state_dict" in ckpt:
            ckpt = ckpt["state_dict"]

        own = self.state_dict()
        matched = 0
        total = 0
        for k, v in ckpt.items():
            key = k
            if key.startswith("module."):
                key = key[len("module.") :]
            if key.startswith("backbone."):
                key = key[len("backbone.") :]

            full_key = f"backbone.{key}" if not key.startswith("backbone.") else key
            total += 1
            if full_key in own and own[full_key].shape == v.shape:
                own[full_key].copy_(v)
                matched += 1
        return matched, total
