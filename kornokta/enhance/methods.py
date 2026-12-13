"""Modül 2: Görüntü iyileştirme yöntemleri.

Her fonksiyon BGR uint8 bir görüntü alır ve aynı boyutta BGR uint8 döndürür.
"""
import cv2
import numpy as np


def gamma(img: np.ndarray, g: float = 0.6) -> np.ndarray:
    """Gamma düzeltme: çıkış = 255 * (giriş / 255) ** g.
    g < 1 karanlık bölgeleri açar, g > 1 karartır."""
    lut = np.array([((i / 255.0) ** g) * 255 for i in range(256)], dtype=np.float32)
    lut = np.clip(lut, 0, 255).astype(np.uint8)
    return cv2.LUT(img, lut)


def clahe(img: np.ndarray, clip: float = 2.0, tile: int = 8) -> np.ndarray:
    """CLAHE: LAB renk uzayının L (parlaklık) kanalında yerel kontrast artırma.
    Renkler bozulmasın diye sadece L kanalına uygulanır."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    op = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile))
    l = op.apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


def denoise(img: np.ndarray, h: int = 8) -> np.ndarray:
    """Non-local means gürültü azaltma. h büyüdükçe daha güçlü (ve daha bulanık)."""
    return cv2.fastNlMeansDenoisingColored(img, None, h, h, 7, 21)


def combo(img: np.ndarray, h: int = 8, clip: float = 2.0, tile: int = 8) -> np.ndarray:
    """Birleşik işlem: önce gürültü azaltma, sonra CLAHE."""
    return clahe(denoise(img, h), clip, tile)


METHODS = {
    "gamma": gamma,
    "clahe": clahe,
    "denoise": denoise,
    "combo": combo,
}
