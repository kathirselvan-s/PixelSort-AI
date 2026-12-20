"""Hybrid two-head MobileNetV3-Small network with 4-channel edge input and late scalar fusion."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

SHARPNESS_CLASSES = ("sharp", "soft", "blurry")
EXPOSURE_CLASSES = ("ok", "under", "over")


def _adapt_first_conv_to_4ch(conv: nn.Conv2d) -> nn.Conv2d:
    """Expand a 3-channel Conv2d to 4 channels, initializing channel 4 from RGB mean."""
    new_conv = nn.Conv2d(
        in_channels=4,
        out_channels=conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=(conv.bias is not None),
        padding_mode=conv.padding_mode,
    )
    with torch.no_grad():
        new_conv.weight[:, :3, :, :] = conv.weight
        new_conv.weight[:, 3:4, :, :] = conv.weight.mean(dim=1, keepdim=True)
        if conv.bias is not None and new_conv.bias is not None:
            new_conv.bias.copy_(conv.bias)
    return new_conv


class HybridPhotoQualityNet(nn.Module):
    """Two-head CNN fusing 4-channel RGB+Edge patches with 10 classical features."""

    def __init__(
        self,
        num_classical_features: int = 10,
        use_edge_channel: bool = True,
        use_late_fusion: bool = True,
        pretrained: bool = True,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.use_edge_channel = use_edge_channel
        self.use_late_fusion = use_late_fusion
        self.num_classical_features = num_classical_features

        weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = mobilenet_v3_small(weights=weights)

        if use_edge_channel:
            first_conv = backbone.features[0][0]
            if isinstance(first_conv, nn.Conv2d):
                backbone.features[0][0] = _adapt_first_conv_to_4ch(first_conv)

        self.features = backbone.features
        self.avgpool = backbone.avgpool
        # MobileNetV3-Small outputs 576-d pooled features
        backbone_dim = 576

        self.visual_proj = nn.Sequential(
            nn.Linear(backbone_dim, 256),
            nn.Hardswish(),
            nn.Dropout(p=dropout),
        )

        if use_late_fusion:
            self.scalar_mlp = nn.Sequential(
                nn.Linear(num_classical_features, 64),
                nn.LayerNorm(64),
                nn.SiLU(),
                nn.Linear(64, 64),
                nn.SiLU(),
            )
            fused_dim = 256 + 64
        else:
            self.scalar_mlp = None
            fused_dim = 256

        self.sharpness_head = nn.Sequential(
            nn.Linear(fused_dim, 128),
            nn.SiLU(),
            nn.Dropout(p=dropout * 0.5),
            nn.Linear(128, 3),
        )
        self.exposure_head = nn.Sequential(
            nn.Linear(fused_dim, 96),
            nn.SiLU(),
            nn.Dropout(p=dropout * 0.5),
            nn.Linear(96, 3),
        )

    def forward(
        self,
        patch: torch.Tensor,
        classical_feats: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            patch: (B, 4, H, W) tensor (if use_edge_channel is False, slices first 3 channels).
            classical_feats: (B, 10) float tensor of normalized classical scalars.

        Returns:
            (sharpness_logits [B, 3], exposure_logits [B, 3])
        """
        x = patch if self.use_edge_channel else patch[:, :3, :, :]
        feat_map = self.features(x)
        pooled = torch.flatten(self.avgpool(feat_map), 1)
        vis = self.visual_proj(pooled)

        if self.use_late_fusion and self.scalar_mlp is not None:
            sc = self.scalar_mlp(classical_feats)
            fused = torch.cat([vis, sc], dim=1)
        else:
            fused = vis

        return self.sharpness_head(fused), self.exposure_head(fused)


class OrdinalSharpnessLoss(nn.Module):
    """Cross-entropy with label smoothing + ordinal expectation L1 penalty."""

    def __init__(self, label_smoothing: float = 0.05, ordinal_weight: float = 0.35) -> None:
        super().__init__()
        self.ce = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        self.ordinal_weight = ordinal_weight
        self.register_buffer("ranks", torch.tensor([0.0, 1.0, 2.0], dtype=torch.float32))

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = self.ce(logits, targets)
        probs = F.softmax(logits, dim=-1)
        ranks = self.ranks.to(logits.device)
        expected_rank = torch.sum(probs * ranks.unsqueeze(0), dim=-1)
        ordinal_loss = F.smooth_l1_loss(expected_rank, targets.float())
        return ce_loss + self.ordinal_weight * ordinal_loss
