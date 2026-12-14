"""Kör Nokta - görüntü ölçümleri (AUTO sisteminin 'gözü').
Girdi: BGR uint8 görüntü. Çıktı: sayılardan oluşan bir sözlük."""
import cv2
import numpy as np
from skimage.restoration import estimate_sigma


def measure(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)          # L kanalı = insan gözüne yakın parlaklık
    L = lab[:, :, 0].astype(np.float32)                  # 0 (siyah) .. 255 (beyaz)

    brightness = float(L.mean())                         # ortalama parlaklık
    contrast = float(L.std())                            # kontrast = parlaklığın yayılımı
    dark_ratio = float((L < 50).mean())                  # çok karanlık piksellerin oranı (0..1)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (min(512, gray.shape[1]), min(512, gray.shape[0])))  # hız için küçült
    noise = float(estimate_sigma(small.astype(np.float32) / 255.0))  # gürültü sigması (0..1 ölçeği)

    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    p = hist / hist.sum()
    p = p[p > 0]
    entropy = float(-(p * np.log2(p)).sum())             # bilgi miktarı (0..8 bit)

    return {
        "brightness": round(brightness, 2),
        "contrast": round(contrast, 2),
        "noise": round(noise, 4),
        "dark_ratio": round(dark_ratio, 3),
        "entropy": round(entropy, 3),
    }
