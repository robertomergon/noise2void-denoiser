"""
Dataset de parches para Noise2Void.

Carga imágenes de `data/`, opcionalmente les añade ruido sintético y extrae parches
aleatorios. El entrenamiento solo usa la versión RUIDOSA; la versión limpia se
conserva únicamente para calcular métricas (PSNR) en evaluación.

Augmentación durante entrenamiento (solo sobre la imagen limpia, antes de añadir ruido):
  - flip horizontal/vertical aleatorio
  - rotación aleatoria en múltiplos de 90°
Estas operaciones preservan las estadísticas del ruido independiente por píxel,
por lo que son compatibles con el supuesto de N2V.
"""
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def list_images(root):
    root = Path(root)
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in IMAGE_EXTS)


def add_noise(img: np.ndarray, noise_type: str, sigma: float, rng: np.random.Generator):
    """img en [0,1]. Devuelve imagen ruidosa en [0,1]."""
    if noise_type == "none":
        return img
    if noise_type == "gaussian":
        noisy = img + rng.normal(0, sigma / 255.0, img.shape)
    elif noise_type == "poisson":
        lam = np.clip(img, 0, 1) * 255.0
        noisy = rng.poisson(lam) / 255.0
    else:
        raise ValueError(f"noise_type desconocido: {noise_type}")
    return np.clip(noisy, 0.0, 1.0).astype(np.float32)


def _augment(arr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Flips + rotaciones en múltiplos de 90° (HxWxC)."""
    if rng.random() > 0.5:
        arr = arr[::-1].copy()          # flip vertical
    if rng.random() > 0.5:
        arr = arr[:, ::-1].copy()       # flip horizontal
    k = int(rng.integers(0, 4))
    if k:
        arr = np.rot90(arr, k, axes=(0, 1)).copy()
    return arr


class PatchDataset(Dataset):
    def __init__(self, paths, cfg, train=True):
        self.paths = list(paths)
        self.grayscale = cfg["data"]["grayscale"]
        self.patch_size = cfg["train"]["patch_size"]
        self.ppi = cfg["train"]["patches_per_image"] if train else 1
        self.noise_type = cfg["noise"]["type"]
        self.sigma = cfg["noise"]["sigma"]
        self.train = train
        self.rng = np.random.default_rng(cfg["train"]["seed"])

    def __len__(self):
        return len(self.paths) * self.ppi

    def _load(self, path):
        img = Image.open(path)
        img = img.convert("L" if self.grayscale else "RGB")
        arr = np.asarray(img, dtype=np.float32) / 255.0
        if arr.ndim == 2:
            arr = arr[..., None]   # HxWx1
        return arr

    def _random_crop(self, arr):
        h, w, _ = arr.shape
        ps = self.patch_size
        if h < ps or w < ps:
            pad_h = max(0, ps - h)
            pad_w = max(0, ps - w)
            arr = np.pad(arr, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
            h, w, _ = arr.shape
        top  = self.rng.integers(0, h - ps + 1)
        left = self.rng.integers(0, w - ps + 1)
        return arr[top:top + ps, left:left + ps, :]

    def __getitem__(self, idx):
        path = self.paths[idx % len(self.paths)]
        clean = self._load(path)
        clean = self._random_crop(clean)
        if self.train:
            clean = _augment(clean, self.rng)
        noisy = add_noise(clean, self.noise_type, self.sigma, self.rng)

        clean_t = torch.from_numpy(clean.transpose(2, 0, 1)).float()
        noisy_t = torch.from_numpy(noisy.transpose(2, 0, 1)).float()
        return noisy_t, clean_t


def split_paths(root, val_split, seed=42):
    paths = list_images(root)
    if not paths:
        raise SystemExit(f"No hay imágenes en '{root}'. Ejecuta download_data.py primero.")
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(paths))
    n_val = max(1, int(len(paths) * val_split))
    val_idx = set(idx[:n_val].tolist())
    train = [p for i, p in enumerate(paths) if i not in val_idx]
    val   = [p for i, p in enumerate(paths) if i in val_idx]
    return train, val
