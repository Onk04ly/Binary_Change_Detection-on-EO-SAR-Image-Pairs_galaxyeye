"""
EO-SAR Change Detection — Model Definition

Uses segmentation-models-pytorch UNet with ResNet50 encoder.
  Input : (B, 4, H, W)  — 3ch EO + 1ch SAR, normalised
  Output: (B, 1, H, W)  — raw logits (no sigmoid)

Apply sigmoid externally:
  BCEWithLogitsLoss applies it internally (numerically stable).
  At inference: torch.sigmoid(logits) > 0.5 -> binary change mask.

4th channel (SAR) initialisation:
  smp copies the 3-channel imagenet weights and sets the SAR channel's
  weights to the mean of the R, G, B weights — reasonable init, not noise.
"""

import torch
import segmentation_models_pytorch as smp


def build_model(
    encoder_name: str = "resnet34",
    encoder_weights: str = "imagenet",
    in_channels: int = 4,
    classes: int = 1,
):
    return smp.Unet(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=in_channels,
        classes=classes,
        activation=None,    # raw logits; sigmoid applied externally
    )


if __name__ == "__main__":
    model = build_model()
    x = torch.randn(2, 4, 512, 512)
    y = model(x)
    print(f"Input  : {x.shape}")
    print(f"Output : {y.shape}")
    print(f"Range  : [{y.min():.3f}, {y.max():.3f}]  (raw logits)")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Params : {n_params / 1e6:.1f}M")
