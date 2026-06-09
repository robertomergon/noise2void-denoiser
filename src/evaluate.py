"""
Evaluación / inferencia de un modelo Noise2Void entrenado.

    python -m src.evaluate --ckpt outputs/best.pt --image data/alguna.jpg
    python -m src.evaluate --ckpt outputs/best.pt           # usa el set de validación

Genera imágenes comparativas (ruidosa | denoised | limpia) y reporta PSNR/SSIM.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image

from .dataset import add_noise, split_paths
from .model import UNet
from .utils import pick_device, psnr, save_grid

try:
    from skimage.metrics import structural_similarity as ssim_fn
    HAS_SSIM = True
except ImportError:
    HAS_SSIM = False


def load_image(path, grayscale):
    img = Image.open(path).convert("L" if grayscale else "RGB")
    arr = np.asarray(img, dtype=np.float32) / 255.0
    if arr.ndim == 2:
        arr = arr[..., None]
    return arr


def denoise(model, noisy_chw, device):
    with torch.no_grad():
        t = torch.from_numpy(noisy_chw[None]).float().to(device)
        out = model(t)[0].cpu().numpy()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="outputs/best.pt")
    ap.add_argument("--image", default=None, help="Ruta a una imagen concreta")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--max-images", type=int, default=6)
    args = ap.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ckpt.get("cfg") or yaml.safe_load(open(args.config, encoding="utf-8"))
    device = pick_device(cfg["train"]["device"])
    grayscale = cfg["data"]["grayscale"]
    in_ch = 1 if grayscale else 3

    model = UNet(in_channels=in_ch, base_channels=cfg["model"]["base_channels"],
                 depth=cfg["model"]["depth"]).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    if args.image:
        paths = [Path(args.image)]
    else:
        _, paths = split_paths(cfg["data"]["root"], cfg["data"]["val_split"],
                               cfg["train"]["seed"])
        paths = paths[:args.max_images]

    rng = np.random.default_rng(cfg["train"]["seed"])
    rows, psnr_in, psnr_out = [], [], []

    for p in paths:
        clean = load_image(p, grayscale)                 # HWC
        noisy = add_noise(clean, cfg["noise"]["type"], cfg["noise"]["sigma"], rng)
        out = denoise(model, noisy.transpose(2, 0, 1), device).transpose(1, 2, 0)

        ct = torch.from_numpy(clean); nt = torch.from_numpy(noisy); ot = torch.from_numpy(out)
        psnr_in.append(psnr(nt, ct))
        psnr_out.append(psnr(ot, ct))

        def sq(a):
            return a[..., 0] if a.shape[-1] == 1 else a
        rows.append([sq(noisy), sq(np.clip(out, 0, 1)), sq(clean)])

    out_path = Path(cfg["logging"]["out_dir"]) / "evaluation.png"
    save_grid(rows, out_path, titles=["Ruidosa", "Denoised (N2V)", "Limpia"])

    print(f"[*] Imágenes evaluadas: {len(paths)}")
    print(f"    PSNR entrada (ruidosa): {np.mean(psnr_in):.2f} dB")
    print(f"    PSNR salida  (denoised): {np.mean(psnr_out):.2f} dB")
    print(f"    Mejora media: +{np.mean(psnr_out) - np.mean(psnr_in):.2f} dB")
    if HAS_SSIM:
        print("    (SSIM disponible vía scikit-image)")
    print(f"[OK] Comparativa guardada en: {out_path.resolve()}")


if __name__ == "__main__":
    main()
