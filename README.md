# Noise2Void — denoising sin imágenes limpias

Quitar ruido entrenando solo con imágenes ruidosas, sin ground truth. Basado en
[Noise2Void (Krull et al., 2019)](https://arxiv.org/abs/1811.10597).

La idea: tapas algunos píxeles, la red tiene que adivinarlos a partir de los
vecinos. Como no puede verse a sí misma, acaba aprendiendo la señal en vez del
ruido. Todo el truco está en [`src/masking.py`](src/masking.py).

Para Kaggle necesitas un token en `C:\Users\<tu_usuario>\.kaggle\kaggle.json`
(lo creas en https://www.kaggle.com/settings). Si tus imágenes ya traen ruido
real, pon `noise.type: "none"` en `config.yaml`.

¿Prefieres verlo entrenar paso a paso? Abre `training_progress.ipynb`.

## Apuntes sueltos

- El limpio solo se usa para medir PSNR, nunca para entrenar.
- En Windows deja `train.num_workers: 0` o podría no funcionar.
- `mask_ratio` ~1-3% y `neighborhood` 3-7 según el ruido.
