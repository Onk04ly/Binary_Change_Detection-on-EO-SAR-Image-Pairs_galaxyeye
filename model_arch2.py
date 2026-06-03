"""
EO-SAR Change Detection — Architecture 2: Dual-Encoder Fusion UNet

Two independent ResNet-50 encoders:
  EO  encoder : 3-ch input, ImageNet pretrained (exact weights, no first-conv mod)
  SAR encoder : 1-ch input, weight-averaged ImageNet init
    (EO conv1 weights averaged across channel dim → good low-level feature starting point)

At every decoder scale, EO and SAR skip connections are concatenated before
being passed into the decoder block. The decoder has doubled skip-channel counts
relative to a single-encoder UNet.

Input:
  eo_image  : (B, 3, H, W)  — EO channels (RGB)
  sar_image : (B, 1, H, W)  — SAR channel
Output:
  logits    : (B, 1, H, W)  — raw logits; apply sigmoid externally

ResNet-50 encoder.out_channels = (3, 64, 256, 512, 1024, 2048)
Fused bottleneck = 2048 + 2048 = 4096
Fused skip chs   = (2048, 1024, 512, 128, 4) — reversed, excluding bottleneck
Decoder out chs  = (256,  128,  64,  32,  16)
"""

import torch
import torch.nn as nn
from segmentation_models_pytorch.encoders import get_encoder


# ---------------------------------------------------------------------------
# SAR encoder initialisation — weight-averaging trick
# ---------------------------------------------------------------------------

def _init_sar_from_imagenet(sar_enc, eo_enc) -> None:
    """
    Copy averaged EO conv1 weights into SAR conv1.

    eo conv1.weight  : (64, 3, 7, 7)
    sar conv1.weight : (64, 1, 7, 7)  <- receives mean across channel dim
    """
    with torch.no_grad():
        eo_w = eo_enc.conv1.weight.data              # (64, 3, 7, 7)
        sar_enc.conv1.weight.data.copy_(
            eo_w.mean(dim=1, keepdim=True)           # (64, 1, 7, 7)
        )


# ---------------------------------------------------------------------------
# Decoder components
# ---------------------------------------------------------------------------

class _ConvBnRelu(nn.Sequential):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )


class _DecoderBlock(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.up   = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.conv = _ConvBnRelu(in_ch + skip_ch, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        return self.conv(torch.cat([self.up(x), skip], dim=1))


# ---------------------------------------------------------------------------
# Main model
# ---------------------------------------------------------------------------

class DualEncoderUNet(nn.Module):
    """Dual-encoder fusion UNet for EO-SAR change detection."""

    _DECODER_CHANNELS = (256, 128, 64, 32, 16)

    def __init__(self, encoder_name: str = "resnet50"):
        super().__init__()

        # EO encoder — 3-ch, full ImageNet weights, no first-conv modification
        self.eo_encoder  = get_encoder(encoder_name, in_channels=3, depth=5, weights="imagenet")

        # SAR encoder — 1-ch, weight-averaged ImageNet init
        self.sar_encoder = get_encoder(encoder_name, in_channels=1, depth=5, weights=None)
        _init_sar_from_imagenet(self.sar_encoder, self.eo_encoder)

        eo_ch  = self.eo_encoder.out_channels    # (3,  64, 256, 512, 1024, 2048)
        sar_ch = self.sar_encoder.out_channels   # (1,  64, 256, 512, 1024, 2048)

        # Skip channel counts at each decoder level (reversed, excluding bottleneck)
        skip_chs = tuple(
            eo_ch[i] + sar_ch[i]
            for i in range(len(eo_ch) - 2, -1, -1)
        )
        # For ResNet-50: (2048, 1024, 512, 128, 4)

        self.decoder_blocks = nn.ModuleList()
        in_ch = eo_ch[-1] + sar_ch[-1]          # 4096 — fused bottleneck
        for skip_ch, out_ch in zip(skip_chs, self._DECODER_CHANNELS):
            self.decoder_blocks.append(_DecoderBlock(in_ch, skip_ch, out_ch))
            in_ch = out_ch

        self.head = nn.Conv2d(self._DECODER_CHANNELS[-1], 1, kernel_size=1)

    def forward(self, eo: torch.Tensor, sar: torch.Tensor) -> torch.Tensor:
        eo_feats  = self.eo_encoder(eo)    # list[6] for ResNet-50
        sar_feats = self.sar_encoder(sar)  # list[6]

        # Fused bottleneck
        x = torch.cat([eo_feats[-1], sar_feats[-1]], dim=1)  # (B, 4096, H/32, W/32)

        # Decode — skips at indices [4, 3, 2, 1, 0]
        for block, idx in zip(self.decoder_blocks, range(len(eo_feats) - 2, -1, -1)):
            skip = torch.cat([eo_feats[idx], sar_feats[idx]], dim=1)
            x = block(x, skip)

        return self.head(x)                # (B, 1, H, W)


def build_model_arch2(encoder_name: str = "resnet50") -> DualEncoderUNet:
    return DualEncoderUNet(encoder_name=encoder_name)


# ---------------------------------------------------------------------------
# Smoke test + weight verification
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    model = build_model_arch2()
    model.eval()

    eo  = torch.randn(2, 3, 512, 512)
    sar = torch.randn(2, 1, 512, 512)

    with torch.no_grad():
        out = model(eo, sar)

    print(f"EO  input : {eo.shape}")
    print(f"SAR input : {sar.shape}")
    print(f"Output    : {out.shape}")

    n = sum(p.numel() for p in model.parameters())
    print(f"Params    : {n / 1e6:.1f}M  (expect 45–60 M)")

    # Verify EO encoder has pretrained weights (not all-zero / pure noise)
    w = model.eo_encoder.layer1[0].conv1.weight
    print(f"\nEO encoder layer1[0].conv1.weight:")
    print(f"  mean={w.mean():.4f}  std={w.std():.4f}  (ImageNet: std ~ 0.05–0.20)")

    # Verify SAR first-conv is weight-averaged (not random noise std ~0.01)
    sw = model.sar_encoder.conv1.weight
    ew = model.eo_encoder.conv1.weight
    print(f"\nSAR encoder conv1.weight  std={sw.std():.4f}")
    print(f"EO  encoder conv1.weight  std={ew.std():.4f}")
    print(f"Match (averaged): {torch.allclose(sw, ew.mean(dim=1, keepdim=True))}")
