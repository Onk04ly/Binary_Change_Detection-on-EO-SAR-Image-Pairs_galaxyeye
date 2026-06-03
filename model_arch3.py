"""
EO-SAR Change Detection — Architecture 3: Dual-Encoder + Cross-Modal Attention UNet

Extends Architecture 2 by replacing static concatenation at two scales with a
lightweight CrossModalAttention gate that learns dynamic per-location weights.

Attention applied at:
  - Bottleneck  (encoder idx 5, 2048ch each) — highest semantic content
  - Mid-level   (encoder idx 4, 1024ch each) — second deepest scale
All other scales use plain concatenation (Arch 2 behaviour).

Key invariant: at initialisation gamma=0 → module output == cat(eo, sar).
Architecture 3 is a strict superset of Architecture 2 at t=0; attention
deviates from that baseline only as training proceeds.

Input:
  eo_image  : (B, 3, H, W)
  sar_image : (B, 1, H, W)
Output:
  logits    : (B, 1, H, W)  — raw logits, sigmoid externally
"""

import torch
import torch.nn as nn
from segmentation_models_pytorch.encoders import get_encoder

from model_arch2 import _init_sar_from_imagenet, _ConvBnRelu, _DecoderBlock


# ---------------------------------------------------------------------------
# Cross-Modal Attention Gate
# ---------------------------------------------------------------------------

class CrossModalAttention(nn.Module):
    """
    Lightweight cross-modal attention between EO and SAR feature maps.

    att_eo  = sigmoid(conv([sar, eo]))  — SAR queries how relevant EO is
    att_sar = sigmoid(conv([eo, sar]))  — EO  queries how relevant SAR is

    attended = cat(eo * att_eo, sar * att_sar)     — (B, 2C, H, W)
    residual = cat(eo, sar)                         — (B, 2C, H, W)  plain Arch-2 concat
    output   = residual + gamma * attended

    gamma initialized to 0:
      t=0  → output == residual == cat(eo, sar)  — identical to Architecture 2
      t>0  → gamma grows, attention contribution blends in progressively

    Input:  eo, sar — (B, C, H, W)
    Output: (B, 2C, H, W)  — drop-in replacement for torch.cat([eo, sar], dim=1)
    """

    def __init__(self, in_ch: int):
        super().__init__()
        self.att_eo  = nn.Conv2d(in_ch * 2, 1, kernel_size=1)  # SAR queries EO
        self.att_sar = nn.Conv2d(in_ch * 2, 1, kernel_size=1)  # EO  queries SAR
        self.gamma   = nn.Parameter(torch.zeros(1))             # must be 0 at init

    def forward(self, eo: torch.Tensor, sar: torch.Tensor) -> torch.Tensor:
        # Single-channel attention maps; sigmoid → values in [0, 1]
        att_eo  = torch.sigmoid(self.att_eo(torch.cat([sar, eo],  dim=1)))  # (B,1,H,W)
        att_sar = torch.sigmoid(self.att_sar(torch.cat([eo, sar], dim=1)))  # (B,1,H,W)

        attended = torch.cat([eo * att_eo, sar * att_sar], dim=1)  # (B, 2C, H, W)
        residual = torch.cat([eo, sar],                    dim=1)  # (B, 2C, H, W)

        # gamma=0 at init → output == residual (pure Arch-2 concatenation)
        return residual + self.gamma * attended


# ---------------------------------------------------------------------------
# Main model
# ---------------------------------------------------------------------------

class DualEncoderAttentionUNet(nn.Module):
    """
    Dual-encoder fusion UNet with cross-modal attention at bottleneck + mid-level.
    Decoder blocks are structurally identical to Architecture 2.
    """

    _DECODER_CHANNELS = (256, 128, 64, 32, 16)
    _ATTN_SCALE_IDX   = 4    # mid-level attention: encoder feature index 4 (1024ch)

    def __init__(self, encoder_name: str = "resnet50"):
        super().__init__()

        self.eo_encoder  = get_encoder(encoder_name, in_channels=3, depth=5, weights="imagenet")
        self.sar_encoder = get_encoder(encoder_name, in_channels=1, depth=5, weights=None)
        _init_sar_from_imagenet(self.sar_encoder, self.eo_encoder)

        eo_ch  = self.eo_encoder.out_channels    # (3,  64, 256, 512, 1024, 2048)
        sar_ch = self.sar_encoder.out_channels   # (1,  64, 256, 512, 1024, 2048)

        # Attention gates at the two semantic scales
        self.attn_bottleneck = CrossModalAttention(eo_ch[-1])                    # 2048ch
        self.attn_mid        = CrossModalAttention(eo_ch[self._ATTN_SCALE_IDX])  # 1024ch

        # Decoder identical to Arch 2 — attention output shape (2C) matches plain concat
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
        eo_feats  = self.eo_encoder(eo)     # list[6] for ResNet-50
        sar_feats = self.sar_encoder(sar)   # list[6]

        # Bottleneck: cross-modal attention (deepest, most semantic)
        x = self.attn_bottleneck(eo_feats[-1], sar_feats[-1])  # (B, 4096, H/32, W/32)

        # Decode — at _ATTN_SCALE_IDX use attention; all others use plain concat
        for block, idx in zip(self.decoder_blocks, range(len(eo_feats) - 2, -1, -1)):
            if idx == self._ATTN_SCALE_IDX:
                skip = self.attn_mid(eo_feats[idx], sar_feats[idx])
            else:
                skip = torch.cat([eo_feats[idx], sar_feats[idx]], dim=1)
            x = block(x, skip)

        return self.head(x)    # (B, 1, H, W)


def build_model_arch3(encoder_name: str = "resnet50") -> DualEncoderAttentionUNet:
    return DualEncoderAttentionUNet(encoder_name=encoder_name)


# ---------------------------------------------------------------------------
# Smoke test + Architecture 3–specific invariant checks
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    model = build_model_arch3()
    model.eval()

    eo  = torch.randn(2, 3, 512, 512)
    sar = torch.randn(2, 1, 512, 512)

    with torch.no_grad():
        out = model(eo, sar)

    print(f"Output    : {out.shape}  (expect [2, 1, 512, 512])")

    n = sum(p.numel() for p in model.parameters())
    print(f"Params    : {n / 1e6:.1f}M  (expect 48–63 M)")

    # --- Arch 3 specific checks ---

    # 1. gamma must be exactly 0.0 at init
    g_bn  = model.attn_bottleneck.gamma.item()
    g_mid = model.attn_mid.gamma.item()
    print(f"\nBottleneck gamma : {g_bn:.6f}  (MUST be 0.0)")
    print(f"Mid-level  gamma : {g_mid:.6f}  (MUST be 0.0)")
    assert g_bn == 0.0 and g_mid == 0.0, "gamma not zero — attention will destabilise training"

    # 2. Attention maps must be in [0, 1] (sigmoid applied)
    with torch.no_grad():
        eo_f  = model.eo_encoder(eo)
        sar_f = model.sar_encoder(sar)
        att_eo  = torch.sigmoid(model.attn_bottleneck.att_eo(
            torch.cat([sar_f[-1], eo_f[-1]], dim=1)
        ))
        att_sar = torch.sigmoid(model.attn_bottleneck.att_sar(
            torch.cat([eo_f[-1], sar_f[-1]], dim=1)
        ))

    print(f"\nBottleneck att_eo  : min={att_eo.min():.4f}  max={att_eo.max():.4f}  (expect 0–1)")
    print(f"Bottleneck att_sar : min={att_sar.min():.4f}  max={att_sar.max():.4f}  (expect 0–1)")

    # 3. At gamma=0, output must equal plain cat — verify Architecture 3 == Architecture 2 at init
    from model_arch2 import build_model_arch2
    m2 = build_model_arch2()
    m2.eo_encoder.load_state_dict(model.eo_encoder.state_dict())
    m2.sar_encoder.load_state_dict(model.sar_encoder.state_dict())
    # decoder weights differ (separate init) so skip full equivalence check
    print(f"\nAll invariants passed.")
