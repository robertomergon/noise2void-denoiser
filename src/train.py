"""
Entrenamiento de Noise2Void.

    python -m src.train --config config.yaml

Solo usa imágenes ruidosas. La validación calcula:
  - pérdida N2V enmascarada (objetivo de entrenamiento),
  - PSNR de la imagen denoised vs limpia (solo informativo; el modelo NUNCA ve GT).
"""
import argparse
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from .dataset import PatchDataset, split_paths
from .masking import masked_mse_loss, n2v_mask
from .model import UNet
from .utils import pick_device, psnr, save_grid, set_seed


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@torch.no_grad()
def validate(model, loader, cfg, device):
    model.eval()
    val_loss, val_psnr, n = 0.0, 0.0, 0
    for noisy, clean in loader:
        noisy, clean = noisy.to(device), clean.to(device)
        inp, target, mask = n2v_mask(noisy, cfg["n2v"]["mask_ratio"],
                                     cfg["n2v"]["neighborhood"])
        pred = model(inp)
        val_loss += masked_mse_loss(pred, target, mask).item()
        # inferencia limpia (sin máscara) para PSNR
        denoised = model(noisy)
        val_psnr += psnr(denoised, clean)
        n += 1
    return val_loss / max(n, 1), val_psnr / max(n, 1)


@torch.no_grad()
def save_preview(model, loader, cfg, device, epoch):
    model.eval()
    noisy, clean = next(iter(loader))
    k = min(cfg["logging"]["preview_samples"], noisy.size(0))
    noisy, clean = noisy[:k].to(device), clean[:k].to(device)
    denoised = model(noisy)

    def to_img(t):
        a = t.cpu().numpy().transpose(1, 2, 0)
        return a[..., 0] if a.shape[-1] == 1 else a

    rows = [[to_img(noisy[i]), to_img(denoised[i]), to_img(clean[i])] for i in range(k)]
    out = Path(cfg["logging"]["out_dir"]) / f"preview_epoch_{epoch:03d}.png"
    save_grid(rows, out, titles=["Ruidosa (input)", "Denoised (N2V)", "Limpia (ref)"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)

    set_seed(cfg["train"]["seed"])
    device = pick_device(cfg["train"]["device"])
    out_dir = Path(cfg["logging"]["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[*] Dispositivo: {device}")

    train_paths, val_paths = split_paths(cfg["data"]["root"], cfg["data"]["val_split"],
                                         cfg["train"]["seed"])
    print(f"[*] Imágenes -> train: {len(train_paths)} | val: {len(val_paths)}")

    train_ds = PatchDataset(train_paths, cfg, train=True)
    val_ds = PatchDataset(val_paths, cfg, train=False)
    train_loader = DataLoader(train_ds, batch_size=cfg["train"]["batch_size"],
                              shuffle=True, num_workers=cfg["train"]["num_workers"],
                              drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=cfg["train"]["batch_size"],
                            shuffle=False, num_workers=cfg["train"]["num_workers"])

    in_ch = 1 if cfg["data"]["grayscale"] else 3
    model = UNet(in_channels=in_ch, base_channels=cfg["model"]["base_channels"],
                 depth=cfg["model"]["depth"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["train"]["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["train"]["epochs"])

    best_psnr = -1.0
    for epoch in range(1, cfg["train"]["epochs"] + 1):
        model.train()
        running = 0.0
        pbar = tqdm(train_loader, desc=f"Época {epoch}/{cfg['train']['epochs']}")
        for noisy, _ in pbar:
            noisy = noisy.to(device)
            inp, target, mask = n2v_mask(noisy, cfg["n2v"]["mask_ratio"],
                                         cfg["n2v"]["neighborhood"])
            pred = model(inp)
            loss = masked_mse_loss(pred, target, mask)

            opt.zero_grad()
            loss.backward()
            opt.step()
            running += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.5f}")
        sched.step()

        val_loss, val_psnr = validate(model, val_loader, cfg, device)
        print(f"  train_loss={running/len(train_loader):.5f} "
              f"val_loss={val_loss:.5f}  val_PSNR={val_psnr:.2f} dB")

        if epoch % cfg["logging"]["save_every"] == 0 or epoch == cfg["train"]["epochs"]:
            save_preview(model, val_loader, cfg, device, epoch)
            torch.save({"model": model.state_dict(), "cfg": cfg, "epoch": epoch},
                       out_dir / f"ckpt_epoch_{epoch:03d}.pt")

        if val_psnr > best_psnr:
            best_psnr = val_psnr
            torch.save({"model": model.state_dict(), "cfg": cfg, "epoch": epoch},
                       out_dir / "best.pt")

    print(f"[OK] Entrenamiento terminado. Mejor PSNR val: {best_psnr:.2f} dB")
    print(f"     Checkpoints y previews en: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
