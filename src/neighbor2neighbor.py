"""
Neighbor2Neighbor (Huang et al., CVPR 2021) — denoising auto-supervisado.

A diferencia de N2V, NO usa enmascarado blind-spot. La idea:

  1. De una sola imagen ruidosa `y` se generan dos sub-imágenes `g1(y)` y `g2(y)`
     tomando, en cada bloque 2x2, dos píxeles VECINOS distintos. Al ser vecinos,
     comparten (aprox.) la misma señal limpia pero tienen ruido independiente, así
     que funcionan como un par "entrada/objetivo" ruidoso-ruidoso.

  2. Se entrena   f(g1(y)) ≈ g2(y)   (pérdida de reconstrucción).

  3. Como g1 y g2 no son idénticas en señal, se añade un término de regularización
     que corrige ese hueco usando la predicción sobre la imagen completa:

        L = ||f(g1(y)) - g2(y)||²
          + γ · ||f(g1(y)) - g2(y) - (g1(f(y)) - g2(f(y)))||²

     El segundo término se calcula con f(y) en modo no_grad para la parte
     (g1(f(y)) - g2(f(y))).

Inferencia: simplemente `f(y)` sobre la imagen ruidosa completa.
Suele superar a N2V por 1-3 dB porque no sacrifica el píxel central.
"""
import torch
import torch.nn.functional as F


def _space_to_depth(x: torch.Tensor, block: int = 2) -> torch.Tensor:
    n, c, h, w = x.shape
    unf = F.unfold(x, block, stride=block)               # (N, C*block*block, L)
    return unf.view(n, c * block * block, h // block, w // block)


def generate_mask_pair(img: torch.Tensor):
    """Genera dos máscaras booleanas que seleccionan vecinos distintos en cada 2x2."""
    n, c, h, w = img.shape
    device = img.device
    n_cells = n * (h // 2) * (w // 2)

    mask1 = torch.zeros(n_cells * 4, dtype=torch.bool, device=device)
    mask2 = torch.zeros(n_cells * 4, dtype=torch.bool, device=device)

    # posiciones en el bloque 2x2: 0=(0,0) 1=(0,1) 2=(1,0) 3=(1,1)
    # pares de vecinos adyacentes (y sus inversos) -> 8 opciones
    idx_pair = torch.tensor(
        [[0, 1], [0, 2], [1, 3], [2, 3], [1, 0], [2, 0], [3, 1], [3, 2]],
        dtype=torch.int64, device=device,
    )
    rd_idx = torch.randint(0, 8, (n_cells,), device=device)
    rd_pair = idx_pair[rd_idx]                            # (n_cells, 2)
    base = torch.arange(0, n_cells * 4, 4, device=device).view(-1, 1)
    rd_pair = rd_pair + base
    mask1[rd_pair[:, 0]] = True
    mask2[rd_pair[:, 1]] = True
    return mask1, mask2


def generate_subimages(img: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Extrae la sub-imagen (N, C, H/2, W/2) según la máscara de selección."""
    n, c, h, w = img.shape
    sub = torch.zeros(n, c, h // 2, w // 2, dtype=img.dtype, device=img.device)
    for ch in range(c):
        s2d = _space_to_depth(img[:, ch:ch + 1])         # (N, 4, H/2, W/2)
        s2d = s2d.permute(0, 2, 3, 1).reshape(-1)        # (N*H/2*W/2*4,)
        sub[:, ch:ch + 1] = s2d[mask].view(n, h // 2, w // 2, 1).permute(0, 3, 1, 2)
    return sub


def n2n_loss(model, noisy: torch.Tensor, gamma: float = 2.0):
    """Pérdida de Neighbor2Neighbor para un lote ruidoso (B, C, H, W)."""
    mask1, mask2 = generate_mask_pair(noisy)
    sub1 = generate_subimages(noisy, mask1)
    sub2 = generate_subimages(noisy, mask2)

    with torch.no_grad():
        denoised_full = model(noisy)
    sub1_d = generate_subimages(denoised_full, mask1)
    sub2_d = generate_subimages(denoised_full, mask2)

    pred = model(sub1)                                    # f(g1(y))
    diff = pred - sub2                                    # f(g1(y)) - g2(y)
    exp_diff = sub1_d - sub2_d                            # g1(f(y)) - g2(f(y))  (no grad)

    loss_rec = (diff ** 2).mean()
    loss_reg = ((diff - exp_diff) ** 2).mean()
    return loss_rec + gamma * loss_reg
