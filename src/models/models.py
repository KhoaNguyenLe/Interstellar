"""
models.py — Reusable model definitions for sky-image tracker control.

Provides multi-input architectures that combine sky images with auxiliary
meteorological features to predict the optimal single-axis tracker angle.

Each model follows the same two-branch design:
  1. **Image branch** — a pretrained vision backbone extracts a feature vector
     from the sky image (e.g., 2048-d for ResNet-50).
  2. **Auxiliary branch** — a small MLP projects scalar meteorological inputs
     (solar zenith, azimuth, clear-sky GHI, etc.) into a learned embedding.
  3. **Fusion** — the two feature vectors are concatenated and passed through
     a regression head that outputs the predicted optimal tracker angle.

Models accept the output format of NRELDataset:
  - images: (B, 18, 128, 128)  — 6 sky image products × RGB
  - aux:    (B, 12)             — normalised auxiliary features

Available architectures (see RESEARCH_PLAN.md §5.1):
  - ResNet50Tracker      — strong CNN baseline (Varaschin & Silva, 2025)
  - EfficientNetV2Tracker — lightweight CNN, good accuracy-per-FLOP
  - ViTTracker           — Vision Transformer, best for global cloud patterns
  - ConvNeXtTracker      — modernised CNN with transformer-level accuracy

Usage:
    from models import ResNet50Tracker, ViTTracker
    model = ResNet50Tracker(aux_dim=12)
    out = model(images, aux)  # (B,)
"""

import torch
import torch.nn as nn
from torchvision import models


def _adapt_conv(old_conv: nn.Conv2d, in_channels: int) -> nn.Conv2d:
    """
    Create a new Conv2d layer that accepts `in_channels` instead of 3,
    reusing the pretrained RGB weights by repeating them across channel groups.

    Why this is needed:
        Our input has 18 channels (6 stacked sky images × 3 RGB each), but
        pretrained models expect 3-channel RGB input.  Rather than training
        from scratch, we tile the learned 3-channel filters across all 18
        channels so the network starts with a useful initialisation.

    How it works:
        The original (out_ch, 3, kH, kW) weight tensor is repeated 6 times
        along the input-channel dimension to get (out_ch, 18, kH, kW).
        We divide by the number of repeats so the output magnitude stays
        roughly the same as the original layer.

    Parameters
    ----------
    old_conv : nn.Conv2d
        The pretrained 3-channel convolutional layer to replace.
    in_channels : int
        Number of input channels for the new layer (e.g. 18).

    Returns
    -------
    nn.Conv2d
        A new layer with shape-compatible weights.
    """
    new_conv = nn.Conv2d(
        in_channels, old_conv.out_channels,
        kernel_size=old_conv.kernel_size,
        stride=old_conv.stride,
        padding=old_conv.padding,
        bias=old_conv.bias is not None,
    )

    with torch.no_grad():
        n_repeats = in_channels // 3
        remainder = in_channels % 3
        weight = old_conv.weight.data  # (out_ch, 3, kH, kW)
        parts = [weight] * n_repeats
        if remainder:
            parts.append(weight[:, :remainder])
        new_conv.weight.data = torch.cat(parts, dim=1) / n_repeats
        if old_conv.bias is not None:
            new_conv.bias.data = old_conv.bias.data.clone()

    return new_conv


class AuxMLP(nn.Module):
    """Small MLP to project auxiliary features before fusion with image features."""

    def __init__(self, in_dim: int = 12, out_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, out_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ResNet50Tracker(nn.Module):
    """
    ResNet-50 backbone + auxiliary MLP → regression head for optimal angle.

    Architecture:
        images (B, 18, 128, 128) → ResNet-50 (adapted first conv) → 2048-d
        aux    (B, 12)           → AuxMLP                         → 64-d
                                   concat → FC(2112, 256) → ReLU → Dropout → FC(256, 1)
    """

    def __init__(
        self,
        in_channels: int = 18,
        aux_dim: int = 12,
        aux_hidden: int = 64,
        pretrained: bool = True,
    ):
        super().__init__()

        # Image backbone
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        backbone = models.resnet50(weights=weights)
        backbone.conv1 = _adapt_conv(backbone.conv1, in_channels)
        feat_dim = backbone.fc.in_features  # 2048
        backbone.fc = nn.Identity()
        self.backbone = backbone

        # Auxiliary branch
        self.aux_mlp = AuxMLP(aux_dim, aux_hidden)

        # Regression head
        self.head = nn.Sequential(
            nn.Linear(feat_dim + aux_hidden, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 1),
        )

    def forward(
        self, images: torch.Tensor, aux: torch.Tensor
    ) -> torch.Tensor:
        img_feat = self.backbone(images)       # (B, 2048)
        aux_feat = self.aux_mlp(aux)           # (B, 64)
        fused = torch.cat([img_feat, aux_feat], dim=1)  # (B, 2112)
        return self.head(fused).squeeze(-1)    # (B,)


# ---------------------------------------------------------------------------
# EfficientNetV2-S
# ---------------------------------------------------------------------------

class EfficientNetV2Tracker(nn.Module):
    """
    EfficientNetV2-Small backbone + auxiliary MLP → regression head.

    Why EfficientNetV2?
        EfficientNetV2 uses a combination of fused-MBConv and standard MBConv
        blocks to achieve high accuracy with fewer FLOPs than ResNet-50.  The
        "Small" variant is practical for training on a single GPU and has been
        shown to reach ~98% cloud classification accuracy in prior sky-image
        work.  It is a good choice when compute is limited (e.g. Colab Pro).

    Architecture:
        images (B, 18, 128, 128) → EfficientNetV2-S (adapted first conv) → 1280-d
        aux    (B, 12)           → AuxMLP                                 → 64-d
                                   concat → FC(1344, 256) → ReLU → Dropout → FC(256, 1)

    Parameters
    ----------
    in_channels : int
        Number of input image channels (default 18 = 6 images × 3 RGB).
    aux_dim : int
        Number of auxiliary scalar features (default 12).
    aux_hidden : int
        Output dimension of the auxiliary MLP (default 64).
    pretrained : bool
        If True, load ImageNet-pretrained weights for the backbone.
    """

    def __init__(
        self,
        in_channels: int = 18,
        aux_dim: int = 12,
        aux_hidden: int = 64,
        pretrained: bool = True,
    ):
        super().__init__()

        # --- Image backbone ---
        weights = (
            models.EfficientNet_V2_S_Weights.DEFAULT if pretrained else None
        )
        backbone = models.efficientnet_v2_s(weights=weights)

        # Replace the first conv layer to accept 18 input channels.
        # In EfficientNetV2, the first conv lives at features[0][0].
        backbone.features[0][0] = _adapt_conv(
            backbone.features[0][0], in_channels
        )

        # The classifier head is a Sequential(Dropout, Linear).  We grab
        # the input size of that Linear layer (1280) then remove the whole
        # classifier so the backbone outputs a flat feature vector.
        feat_dim = backbone.classifier[1].in_features  # 1280
        backbone.classifier = nn.Identity()
        self.backbone = backbone

        # --- Auxiliary branch ---
        self.aux_mlp = AuxMLP(aux_dim, aux_hidden)

        # --- Regression head (fuses image + auxiliary features) ---
        self.head = nn.Sequential(
            nn.Linear(feat_dim + aux_hidden, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 1),
        )

    def forward(
        self, images: torch.Tensor, aux: torch.Tensor
    ) -> torch.Tensor:
        img_feat = self.backbone(images)       # (B, 1280)
        aux_feat = self.aux_mlp(aux)           # (B, 64)
        fused = torch.cat([img_feat, aux_feat], dim=1)  # (B, 1344)
        return self.head(fused).squeeze(-1)    # (B,)


# ---------------------------------------------------------------------------
# Vision Transformer (ViT-B/16)
# ---------------------------------------------------------------------------

class ViTTracker(nn.Module):
    """
    Vision Transformer (ViT-B/16) backbone + auxiliary MLP → regression head.

    Why a Vision Transformer?
        Unlike CNNs that look at small local patches and gradually build up
        to a global view, a Vision Transformer splits the image into 16×16
        patches and uses *self-attention* to let every patch attend to every
        other patch from the very first layer.  This global receptive field
        is especially useful for sky images where distant cloud formations
        affect whether the panel should track the sun or go flat.

    How ViT works (simplified):
        1. The image is split into a grid of non-overlapping 16×16-pixel
           patches (for a 128×128 image → 8×8 = 64 patches).
        2. Each patch is linearly projected into a 768-dimensional embedding
           (like turning each patch into a "word" for a language model).
        3. A learnable [CLS] token is prepended to the sequence of patches.
        4. The sequence passes through 12 Transformer encoder layers, each
           with multi-head self-attention and an MLP block.
        5. The final [CLS] token embedding (768-d) is used as the image
           representation — similar to how BERT uses [CLS] for classification.

    Architecture:
        images (B, 18, 128, 128) → ViT-B/16 (adapted patch embedding) → 768-d
        aux    (B, 12)           → AuxMLP                              → 64-d
                                   concat → FC(832, 256) → ReLU → Dropout → FC(256, 1)

    Parameters
    ----------
    in_channels : int
        Number of input image channels (default 18 = 6 images × 3 RGB).
    aux_dim : int
        Number of auxiliary scalar features (default 12).
    aux_hidden : int
        Output dimension of the auxiliary MLP (default 64).
    image_size : int
        Spatial resolution of input images (default 128).  ViT requires the
        image size at construction time to build positional embeddings.
    pretrained : bool
        If True, load ImageNet-pretrained weights for the backbone.
    """

    def __init__(
        self,
        in_channels: int = 18,
        aux_dim: int = 12,
        aux_hidden: int = 64,
        image_size: int = 128,
        pretrained: bool = True,
    ):
        super().__init__()

        # --- Image backbone ---
        # Note: we must set image_size to match our sky images (128×128).
        # The default ViT-B/16 expects 224×224.  When image_size=128 and
        # patch_size=16, we get 128/16 = 8 patches per side → 64 patches
        # total (vs. 196 for 224×224).  Pretrained weights still transfer
        # well because the patch embedding conv and transformer layers are
        # not resolution-dependent — only the positional embeddings change,
        # and torchvision interpolates them automatically.
        weights = models.ViT_B_16_Weights.DEFAULT if pretrained else None
        backbone = models.vit_b_16(weights=weights, image_size=image_size)

        # ViT's first layer is `conv_proj`, a Conv2d that projects each
        # 16×16 patch into a 768-d embedding.  We replace it to accept 18
        # input channels instead of 3.
        backbone.conv_proj = _adapt_conv(backbone.conv_proj, in_channels)

        # The classification head is a single Linear layer.  We record its
        # input size (768) and replace it with Identity so the backbone
        # returns the raw [CLS] token embedding.
        feat_dim = backbone.heads.head.in_features  # 768
        backbone.heads.head = nn.Identity()
        self.backbone = backbone

        # --- Auxiliary branch ---
        self.aux_mlp = AuxMLP(aux_dim, aux_hidden)

        # --- Regression head ---
        self.head = nn.Sequential(
            nn.Linear(feat_dim + aux_hidden, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 1),
        )

    def forward(
        self, images: torch.Tensor, aux: torch.Tensor
    ) -> torch.Tensor:
        img_feat = self.backbone(images)       # (B, 768)
        aux_feat = self.aux_mlp(aux)           # (B, 64)
        fused = torch.cat([img_feat, aux_feat], dim=1)  # (B, 832)
        return self.head(fused).squeeze(-1)    # (B,)


# ---------------------------------------------------------------------------
# ConvNeXt-Tiny
# ---------------------------------------------------------------------------

class ConvNeXtTracker(nn.Module):
    """
    ConvNeXt-Tiny backbone + auxiliary MLP → regression head.

    Why ConvNeXt?
        ConvNeXt is a "modernised ResNet" — it takes the standard ResNet
        architecture and applies design ideas borrowed from Vision
        Transformers (larger kernel sizes, fewer activation functions, layer
        normalisation instead of batch normalisation).  The result is a pure
        CNN that matches ViT accuracy while being faster to train and easier
        to deploy on edge devices (relevant for field-deployed trackers).

    Key differences from ResNet:
        - Uses 7×7 depthwise-separable convolutions (like ViT's large patches)
        - Replaces BatchNorm with LayerNorm
        - Uses GELU activation instead of ReLU
        - Has an inverted bottleneck design (wide → narrow → wide)

    Architecture:
        images (B, 18, 128, 128) → ConvNeXt-Tiny (adapted first conv) → 768-d
        aux    (B, 12)           → AuxMLP                              → 64-d
                                   concat → FC(832, 256) → ReLU → Dropout → FC(256, 1)

    Parameters
    ----------
    in_channels : int
        Number of input image channels (default 18 = 6 images × 3 RGB).
    aux_dim : int
        Number of auxiliary scalar features (default 12).
    aux_hidden : int
        Output dimension of the auxiliary MLP (default 64).
    pretrained : bool
        If True, load ImageNet-pretrained weights for the backbone.
    """

    def __init__(
        self,
        in_channels: int = 18,
        aux_dim: int = 12,
        aux_hidden: int = 64,
        pretrained: bool = True,
    ):
        super().__init__()

        # --- Image backbone ---
        weights = (
            models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        )
        backbone = models.convnext_tiny(weights=weights)

        # ConvNeXt's first conv lives at features[0][0], same location as
        # EfficientNet.  It's a 4×4 conv with stride 4 (the "patchify" stem
        # that mimics ViT's patch embedding).
        backbone.features[0][0] = _adapt_conv(
            backbone.features[0][0], in_channels
        )

        # The classifier is Sequential(LayerNorm2d, Flatten, Linear).
        # We keep LayerNorm and Flatten (so output is (B, 768)) but remove
        # the final Linear layer so the backbone returns a flat feature vector.
        feat_dim = backbone.classifier[2].in_features  # 768
        backbone.classifier[2] = nn.Identity()
        self.backbone = backbone

        # --- Auxiliary branch ---
        self.aux_mlp = AuxMLP(aux_dim, aux_hidden)

        # --- Regression head ---
        self.head = nn.Sequential(
            nn.Linear(feat_dim + aux_hidden, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 1),
        )

    def forward(
        self, images: torch.Tensor, aux: torch.Tensor
    ) -> torch.Tensor:
        img_feat = self.backbone(images)       # (B, 768)
        aux_feat = self.aux_mlp(aux)           # (B, 64)
        fused = torch.cat([img_feat, aux_feat], dim=1)  # (B, 832)
        return self.head(fused).squeeze(-1)    # (B,)
