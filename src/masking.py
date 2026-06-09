"""
Enmascarado blind-spot de Noise2Void (y variante N2V2).

Idea clave (Krull et al., 2019):
  No tenemos imágenes limpias (GT). Durante el entrenamiento seleccionamos un
  subconjunto pequeño de píxeles del parche ruidoso y REEMPLAZAMOS su valor. La
  red recibe el parche modificado como entrada, pero la pérdida se calcula SOLO
  en esos píxeles, comparando la predicción con el valor ORIGINAL ruidoso.

  Como el píxel central ya no contiene su propio valor en la entrada, la red no
  puede aprender la identidad y se ve forzada a predecir la señal a partir del
  vecindario. Asumiendo ruido independiente por píxel, el óptimo de esa
  predicción es la señal limpia subyacente -> denoising sin GT.

Estrategias de reemplazo:
  - 'neighbor' (N2V)  : copia el valor de un vecino aleatorio del píxel.
  - 'median'   (N2V2) : usa la mediana de la ventana NxN alrededor del píxel.
                        Reduce el sesgo de copiar un único vecino ruidoso y, junto
                        con BlurPool, mejora la reconstrucción (Höck et al., 2022).
"""
import torch
import torch.nn.functional as F


def _median_window(patch: torch.Tensor, k: int) -> torch.Tensor:
    """Mediana de la ventana kxk en cada píxel (B, C, H, W) -> (B, C, H, W)."""
    b, c, h, w = patch.shape
    pad = k // 2
    x = F.pad(patch, (pad, pad, pad, pad), mode="reflect")
    unf = F.unfold(x, k)                       # (B, C*k*k, H*W)
    unf = unf.view(b, c, k * k, h * w)
    med = unf.median(dim=2).values             # (B, C, H*W)
    return med.view(b, c, h, w)


def n2v_mask(patch: torch.Tensor, mask_ratio: float = 0.02,
             neighborhood: int = 5, replacement: str = "neighbor"):
    """
    Aplica el esquema de enmascarado a un lote de parches.

    Args:
        patch: tensor (B, C, H, W) en [0, 1] -> imagen ruidosa de entrada.
        mask_ratio: fracción de píxeles a enmascarar por parche.
        neighborhood: tamaño de la ventana NxN para tomar el reemplazo.
        replacement: 'neighbor' (N2V) o 'median' (N2V2).

    Returns:
        inp:    (B, C, H, W) entrada con píxeles reemplazados.
        target: (B, C, H, W) los valores ruidosos originales (objetivo).
        mask:   (B, 1, H, W) 1.0 en píxeles enmascarados, 0.0 en el resto.
    """
    b, c, h, w = patch.shape
    device = patch.device
    inp = patch.clone()
    mask = torch.zeros((b, 1, h, w), device=device)

    n_mask = max(1, int(mask_ratio * h * w))
    half = neighborhood // 2

    med = _median_window(patch, neighborhood) if replacement == "median" else None

    for i in range(b):
        ys = torch.randint(0, h, (n_mask,), device=device)
        xs = torch.randint(0, w, (n_mask,), device=device)

        if replacement == "median":
            inp[i, :, ys, xs] = med[i, :, ys, xs]
        elif replacement == "neighbor":
            dy = torch.randint(-half, half + 1, (n_mask,), device=device)
            dx = torch.randint(-half, half + 1, (n_mask,), device=device)
            zero = (dy == 0) & (dx == 0)
            dy[zero] = 1  # fuerza un vecino distinto del propio píxel
            ny = torch.clamp(ys + dy, 0, h - 1)
            nx = torch.clamp(xs + dx, 0, w - 1)
            inp[i, :, ys, xs] = patch[i, :, ny, nx]
        else:
            raise ValueError(f"replacement desconocido: {replacement}")

        mask[i, 0, ys, xs] = 1.0

    return inp, patch, mask


def masked_mse_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor):
    """MSE calculado únicamente sobre los píxeles enmascarados."""
    diff2 = (pred - target) ** 2              # (B, C, H, W)
    diff2 = diff2.mean(dim=1, keepdim=True)   # promedio sobre canales -> (B,1,H,W)
    denom = mask.sum().clamp(min=1.0)
    return (diff2 * mask).sum() / denom
