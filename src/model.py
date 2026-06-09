"""U-Net con GroupNorm, GELU y skip residuales para denoising auto-supervisado.

Soporta dos tipos de downsampling:
  - pool='max'  : MaxPool2d clásico (N2V, Neighbor2Neighbor).
  - pool='blur' : BlurPool anti-aliasing (recomendado por N2V2 para reducir
                  artefactos de tipo checkerboard en la reconstrucción).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _norm(ch: int) -> nn.GroupNorm:
    # GroupNorm es independiente del batch size -> estable en val/test con batch=1
    return nn.GroupNorm(num_groups=min(8, ch), num_channels=ch)


class BlurPool2d(nn.Module):
    """Downsampling anti-aliasing: suaviza con un kernel binomial 3x3 y submuestrea.

    Reduce el aliasing de alta frecuencia que introduce el MaxPool, lo que en
    denoising auto-supervisado se traduce en menos artefactos en la salida (N2V2).
    """

    def __init__(self, channels: int, stride: int = 2):
        super().__init__()
        k = torch.tensor([1.0, 2.0, 1.0])
        k2d = (k[:, None] * k[None, :])
        k2d = k2d / k2d.sum()
        self.register_buffer("kernel", k2d[None, None].repeat(channels, 1, 1, 1))
        self.channels = channels
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.pad(x, (1, 1, 1, 1), mode="reflect")
        return F.conv2d(x, self.kernel, stride=self.stride, groups=self.channels)


def _make_pool(kind: str, channels: int) -> nn.Module:
    if kind == "max":
        return nn.MaxPool2d(2)
    if kind == "blur":
        return BlurPool2d(channels)
    raise ValueError(f"pool desconocido: {kind}")


class DoubleConv(nn.Module):
    """Dos convoluciones con GroupNorm + GELU + shortcut residual."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            _norm(out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            _norm(out_ch),
            nn.GELU(),
        )
        self.shortcut = (
            nn.Conv2d(in_ch, out_ch, 1, bias=False)
            if in_ch != out_ch
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x) + self.shortcut(x)


class UNet(nn.Module):
    """U-Net configurable. Salida con sigmoide -> [0, 1]."""

    def __init__(self, in_channels: int = 1, base_channels: int = 48,
                 depth: int = 3, pool: str = "max"):
        super().__init__()
        self.depth = depth
        self.downs = nn.ModuleList()
        self.pools = nn.ModuleList()

        ch, feats = in_channels, base_channels
        enc_channels = []
        for _ in range(depth):
            self.downs.append(DoubleConv(ch, feats))
            self.pools.append(_make_pool(pool, feats))
            enc_channels.append(feats)
            ch, feats = feats, feats * 2

        self.bottleneck = DoubleConv(ch, feats)

        self.ups = nn.ModuleList()
        self.up_convs = nn.ModuleList()
        for skip_ch in reversed(enc_channels):
            self.ups.append(nn.ConvTranspose2d(feats, skip_ch, 2, stride=2))
            self.up_convs.append(DoubleConv(skip_ch * 2, skip_ch))
            feats = skip_ch

        self.head = nn.Conv2d(feats, in_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for down, pool in zip(self.downs, self.pools):
            x = down(x)
            skips.append(x)
            x = pool(x)

        x = self.bottleneck(x)

        for up, up_conv, skip in zip(self.ups, self.up_convs, reversed(skips)):
            x = up(x)
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:],
                                  mode="bilinear", align_corners=False)
            x = up_conv(torch.cat([x, skip], dim=1))

        return torch.sigmoid(self.head(x))
