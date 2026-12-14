"""Kör Nokta - COCO görüntülerini yapay olarak karartma (düşük ışık simülasyonu).
Üç seviye: hafif, orta, agir. Aynı dosya adı her zaman aynı sonucu verir (tekrarlanabilir)."""
import random
import zlib
import cv2
import numpy as np
import albumentations as A

# Her seviye: gamma aralığı (koyu tonları bastırır), ışık ölçeği (genel ışığı azaltır), gürültü std (0-1)
LEVELS = {
    "hafif": {"gamma": (1.3, 1.6), "scale": (0.70, 0.80), "noise": (0.01, 0.02),  "iso": False},
    "orta":  {"gamma": (1.7, 2.1), "scale": (0.55, 0.65), "noise": (0.02, 0.035), "iso": False},
    "agir":  {"gamma": (2.2, 2.6), "scale": (0.30, 0.40), "noise": (0.035, 0.05), "iso": True},
}


def _noise(cfg, seed):
    try:   # albumentations 2.x
        gauss = A.GaussNoise(std_range=cfg["noise"], p=1.0)
    except TypeError:   # albumentations 1.x
        lo, hi = cfg["noise"]
        gauss = A.GaussNoise(var_limit=((lo * 255) ** 2, (hi * 255) ** 2), p=1.0)
    tfs = [gauss]
    if cfg["iso"]:   # ağır seviyede kamera sensörü renk gürültüsü
        tfs.append(A.ISONoise(color_shift=(0.02, 0.05), intensity=(0.3, 0.6), p=1.0))
    try:
        return A.Compose(tfs, seed=seed)        # 2.x: tohum doğrudan verilir
    except TypeError:
        random.seed(seed); np.random.seed(seed)  # 1.x: global tohum
        return A.Compose(tfs)


def degrade(img, level, key="0"):
    """img: BGR uint8, level: hafif/orta/agir, key: dosya adı (rastgeleliği sabitler)."""
    cfg = LEVELS[level]
    seed = zlib.crc32(f"{key}-{level}".encode()) % (2**31)   # dosya adına bağlı sabit tohum
    rng = np.random.default_rng(seed)
    g = rng.uniform(*cfg["gamma"])
    s = rng.uniform(*cfg["scale"])
    x = (img.astype(np.float32) / 255.0) ** g * s            # önce gamma, sonra ışığı azalt
    out = (x * 255).clip(0, 255).astype(np.uint8)
    return _noise(cfg, seed)(image=out)["image"]             # en son gürültü ekle
