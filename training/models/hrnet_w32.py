from __future__ import annotations

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F


def conv3x3(in_ch: int, out_ch: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)


class BasicBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv1 = conv3x3(in_ch, out_ch)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = conv3x3(out_ch, out_ch)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.down = None
        if in_ch != out_ch:
            self.down = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_ch),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x if self.down is None else self.down(x)
        y = self.relu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        y = self.relu(y + residual)
        return y


class HRModule(nn.Module):
    def __init__(self, num_branches: int, channels: List[int]) -> None:
        super().__init__()
        self.num_branches = num_branches
        self.channels = channels

        self.branches = nn.ModuleList(
            [nn.Sequential(BasicBlock(channels[i], channels[i]), BasicBlock(channels[i], channels[i])) for i in range(num_branches)]
        )

        self.fuse_layers = nn.ModuleList()
        for i in range(num_branches):
            row = nn.ModuleList()
            for j in range(num_branches):
                if i == j:
                    row.append(nn.Identity())
                elif j > i:
                    row.append(
                        nn.Sequential(
                            nn.Conv2d(channels[j], channels[i], kernel_size=1, bias=False),
                            nn.BatchNorm2d(channels[i]),
                        )
                    )
                else:
                    ops = []
                    in_ch = channels[j]
                    for k in range(i - j):
                        out_ch = channels[i] if k == (i - j - 1) else in_ch
                        ops.append(conv3x3(in_ch, out_ch, stride=2))
                        ops.append(nn.BatchNorm2d(out_ch))
                        if k != (i - j - 1):
                            ops.append(nn.ReLU(inplace=True))
                        in_ch = out_ch
                    row.append(nn.Sequential(*ops))
            self.fuse_layers.append(row)

        self.relu = nn.ReLU(inplace=True)

    def forward(self, xs: List[torch.Tensor]) -> List[torch.Tensor]:
        xs = [b(x) for b, x in zip(self.branches, xs)]

        out = []
        for i in range(self.num_branches):
            y = None
            for j in range(self.num_branches):
                z = xs[j]
                z = self.fuse_layers[i][j](z)
                if j > i:
                    z = F.interpolate(z, size=xs[i].shape[-2:], mode="bilinear", align_corners=False)
                y = z if y is None else y + z
            out.append(self.relu(y))
        return out


class HRNetW32Backbone(nn.Module):
    """Standalone HRNet-W32-like backbone producing 1/4-resolution features.

    Input:  (B, 1, 512, 512)
    Output: (B, 32, 128, 128)
    """

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            conv3x3(1, 64, stride=2),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            conv3x3(64, 64, stride=2),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            BasicBlock(64, 64),
            BasicBlock(64, 64),
        )

        # Stage 2: branches [32, 64]
        self.transition1 = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(64, 32, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(32),
                    nn.ReLU(inplace=True),
                ),
                nn.Sequential(
                    conv3x3(64, 64, stride=2),
                    nn.BatchNorm2d(64),
                    nn.ReLU(inplace=True),
                ),
            ]
        )
        self.stage2 = HRModule(2, [32, 64])

        # Stage 3: branches [32, 64, 128]
        self.transition2 = nn.ModuleList(
            [
                nn.Identity(),
                nn.Identity(),
                nn.Sequential(
                    conv3x3(64, 128, stride=2),
                    nn.BatchNorm2d(128),
                    nn.ReLU(inplace=True),
                ),
            ]
        )
        self.stage3 = HRModule(3, [32, 64, 128])

        # Stage 4: branches [32, 64, 128, 256]
        self.transition3 = nn.ModuleList(
            [
                nn.Identity(),
                nn.Identity(),
                nn.Identity(),
                nn.Sequential(
                    conv3x3(128, 256, stride=2),
                    nn.BatchNorm2d(256),
                    nn.ReLU(inplace=True),
                ),
            ]
        )
        self.stage4 = HRModule(4, [32, 64, 128, 256])

    def _apply_transition(self, xs: List[torch.Tensor], transition: nn.ModuleList) -> List[torch.Tensor]:
        out: List[torch.Tensor] = []
        for i, tr in enumerate(transition):
            if i < len(xs):
                out.append(tr(xs[i]))
            else:
                out.append(tr(xs[-1]))
        return out

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        x = self.stem(x)

        xs = [tr(x) for tr in self.transition1]
        xs = self.stage2(xs)

        xs = self._apply_transition(xs, self.transition2)
        xs = self.stage3(xs)

        xs = self._apply_transition(xs, self.transition3)
        xs = self.stage4(xs)
        return xs
