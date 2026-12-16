"""MobileNetV3-Small authenticity detector with stage-based freezing and BN locking."""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small


StageName = Literal["head_only", "partial_finetune"]


class AuthenticityDetector(nn.Module):
    """Single-logit MobileNetV3-Small authenticity detector.

    Architecture:
    - Backbone: torchvision ``mobilenet_v3_small`` (width 1.0) with ``IMAGENET1K_V1`` weights.
    - Head: keeps pretrained projection ``classifier[0:3]`` and replaces ``classifier[3]``
      with ``nn.Linear(1024, 1)``.
    - Output: raw logit tensor of shape ``(batch_size, 1)`` per view.
    """

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = mobilenet_v3_small(weights=weights)

        in_features = backbone.classifier[3].in_features
        if in_features != 1024:
            raise RuntimeError(
                f"Expected classifier[3].in_features == 1024, got {in_features}"
            )
        backbone.classifier[3] = nn.Linear(1024, 1)

        self.backbone = backbone
        self._stage: StageName = "head_only"
        self.freeze_for_head_only()

    @property
    def features(self) -> nn.Sequential:
        return self.backbone.features

    @property
    def avgpool(self) -> nn.Module:
        return self.backbone.avgpool

    @property
    def classifier(self) -> nn.Sequential:
        return self.backbone.classifier

    @property
    def stage(self) -> StageName:
        return self._stage

    def freeze_for_head_only(self) -> None:
        """Freeze all parameters except the final ``Linear(1024, 1)`` layer."""
        for param in self.backbone.parameters():
            param.requires_grad = False
        for param in self.backbone.classifier[3].parameters():
            param.requires_grad = True
        self._stage = "head_only"
        self.lock_frozen_batchnorm()

    def unfreeze_for_partial_finetune(self) -> None:
        """Unfreeze the last three feature entries (``features[-3:]``) and ``classifier``."""
        for param in self.backbone.parameters():
            param.requires_grad = False
        for param in self.backbone.features[-3:].parameters():
            param.requires_grad = True
        for param in self.backbone.classifier.parameters():
            param.requires_grad = True
        self._stage = "partial_finetune"
        self.lock_frozen_batchnorm()

    def lock_frozen_batchnorm(self) -> None:
        """Force any BatchNorm layer with no trainable parameters into eval mode."""
        for module in self.backbone.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                params = list(module.parameters(recurse=False))
                if not params or all(not p.requires_grad for p in params):
                    module.eval()

    def train(self, mode: bool = True) -> "AuthenticityDetector":
        """Set training mode while keeping frozen BatchNorm layers in eval mode."""
        super().train(mode)
        if mode:
            self.lock_frozen_batchnorm()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return one raw logit per view with shape ``(batch_size, 1)``."""
        return self.backbone(x)

    def count_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def count_total_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]


def build_model(
    pretrained: bool = True,
    stage: StageName = "head_only",
) -> AuthenticityDetector:
    """Construct an ``AuthenticityDetector`` configured for the requested training stage."""
    model = AuthenticityDetector(pretrained=pretrained)
    if stage == "head_only":
        model.freeze_for_head_only()
    elif stage == "partial_finetune":
        model.unfreeze_for_partial_finetune()
    else:
        raise ValueError(f"Unknown stage {stage!r}; expected 'head_only' or 'partial_finetune'")
    return model
