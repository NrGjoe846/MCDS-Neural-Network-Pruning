"""
ResNet-50 adapted for CIFAR-10.

Standard ResNet-50 is designed for ImageNet (224×224).
Two changes for CIFAR-10 (32×32):
  1. First conv: 7×7 stride-2  →  3×3 stride-1  (no spatial collapse on small images)
  2. MaxPool after conv1 is replaced with Identity
"""

import torch
import torch.nn as nn


# ── Bottleneck block (unchanged from torchvision) ─────────────────────────────

class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_planes, planes, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=1, bias=False)
        self.bn1   = nn.BatchNorm2d(planes)

        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(planes)

        self.conv3 = nn.Conv2d(planes, planes * self.expansion, kernel_size=1, bias=False)
        self.bn3   = nn.BatchNorm2d(planes * self.expansion)

        self.relu       = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x):
        identity = x

        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        return self.relu(out)


# ── ResNet-50 for CIFAR-10 ────────────────────────────────────────────────────

class ResNet50CIFAR(nn.Module):

    def __init__(self, num_classes=10):
        super().__init__()

        # ── Stem (CIFAR-adapted) ───────────────────────────────────────────────
        self.conv1   = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1     = nn.BatchNorm2d(64)
        self.relu    = nn.ReLU(inplace=True)
        self.maxpool = nn.Identity()          # no spatial downsampling on 32×32

        # ── Residual stages ────────────────────────────────────────────────────
        self.layer1 = self._make_layer(64,   64,  3, stride=1)
        self.layer2 = self._make_layer(256,  128, 4, stride=2)
        self.layer3 = self._make_layer(512,  256, 6, stride=2)
        self.layer4 = self._make_layer(1024, 512, 3, stride=2)

        # ── Classifier ────────────────────────────────────────────────────────
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc      = nn.Linear(2048, num_classes)

        # ── Weight init ────────────────────────────────────────────────────────
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias,   0)

    def _make_layer(self, in_planes, planes, num_blocks, stride):
        downsample = None
        if stride != 1 or in_planes != planes * Bottleneck.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(in_planes, planes * Bottleneck.expansion,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * Bottleneck.expansion),
            )

        layers = [Bottleneck(in_planes, planes, stride, downsample)]
        in_planes = planes * Bottleneck.expansion
        for _ in range(1, num_blocks):
            layers.append(Bottleneck(in_planes, planes))

        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)


def get_model(num_classes=10):
    return ResNet50CIFAR(num_classes=num_classes)
