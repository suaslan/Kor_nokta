"""Adım 1: İyileştirme modülünü tek bir görüntü üzerinde görsel olarak test et.

Çalıştırma:
    python scripts/01_demo_enhancement.py                 # Ultralytics örnek görüntüsü karartılarak
    python scripts/01_demo_enhancement.py yol/resim.jpg   # kendi (karanlık) görüntün

Çıktı: D:\\KorNokta_work\\results\\demo_enhancement.jpg  (5 varyant yan yana)
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

import config
from src.enhancement import ENHANCERS

if len(sys.argv) > 1:
    img = cv2.imread(sys.argv[1])
    if img is None:
        sys.exit(f"Görüntü okunamadı: {sys.argv[1]}")
else:
    # Gerçek veri gelene kadar: örnek görüntüyü yapay olarak karart + gürültü ekle
    from ultralytics.utils import ASSETS
    img = cv2.imread(str(ASSETS / "bus.jpg"))
    rng = np.random.default_rng(config.SEED)
    dark = (img.astype(np.float32) / 255) ** 2.5 * 255 * 0.6          # karartma
    dark += rng.normal(0, 6, img.shape)                                # sensör gürültüsü
    img = dark.clip(0, 255).astype(np.uint8)

tiles = []
for name, fn in ENHANCERS.items():
    t = time.perf_counter()
    out = fn(img)
    ms = (time.perf_counter() - t) * 1000
    print(f"{name:14s} {ms:7.1f} ms   ortalama parlaklık: {out.mean():6.1f}")
    out = cv2.resize(out, (480, int(480 * out.shape[0] / out.shape[1])))
    cv2.putText(out, name, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 2)
    tiles.append(out)

grid = np.hstack(tiles)
dst = config.RESULTS_DIR / "demo_enhancement.jpg"
cv2.imwrite(str(dst), grid)
print("Kaydedildi:", dst)
