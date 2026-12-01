"""KÖR NOKTA — Görüntü İyileştirme Modülü.

Tüm fonksiyonlar OpenCV'nin BGR formatındaki uint8 görüntüleriyle çalışır
(cv2.imread ne döndürürse onu alır, aynı formatta geri verir). Böylece hem deney
scriptleri hem de arayüz (Streamlit) aynı fonksiyonları doğrudan kullanabilir.

Yöntemler:
  1) Gamma düzeltme  -> global parlaklık dağılımını değiştirir
  2) CLAHE           -> yerel (bölgesel) kontrastı artırır
  3) Denoising       -> düşük ışık / sensör kaynaklı gürültüyü azaltır
  4) Denoise + CLAHE -> birleşik işlem (önce gürültü azalt, sonra kontrast artır)
"""
from __future__ import annotations

import cv2
import numpy as np


def gamma_correction(img: np.ndarray, gamma: float = 0.5) -> np.ndarray:
    """Gamma düzeltme: çıkış = 255 * (giriş/255) ** gamma

    gamma < 1  -> görüntü AYDINLANIR (karanlık pikseller daha çok yükselir)
    gamma > 1  -> görüntü KARARIR
    Örnek (gamma=0.5): giriş 25 (çok karanlık) -> çıkış 80 ; giriş 200 -> 226.
    Yani karanlık bölgeler belirgin biçimde açılırken parlak bölgeler az değişir.

    Hız için 256 elemanlı bir tablo (LUT) önceden hesaplanır; her piksel tabloya
    bakılarak dönüştürülür.
    """
    table = (np.linspace(0, 1, 256) ** gamma * 255).clip(0, 255).astype(np.uint8)
    return cv2.LUT(img, table)


def clahe(img: np.ndarray, clip_limit: float = 2.0, tile_grid: int = 8) -> np.ndarray:
    """CLAHE (Contrast Limited Adaptive Histogram Equalization).

    - Görüntü tile_grid x tile_grid parçaya bölünür, her parçada ayrı histogram
      eşitleme yapılır (adaptif = yerel).
    - clip_limit histogramın kırpılma eşiğidir; gürültünün aşırı büyütülmesini önler
      (contrast limited).
    - Renkleri bozmamak için yalnızca LAB uzayındaki L (aydınlık) kanalına uygulanır;
      a ve b (renk) kanallarına dokunulmaz.
    """
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    op = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid, tile_grid))
    l = op.apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def denoise(img: np.ndarray, h: int = 7, h_color: int = 7,
            template_window: int = 7, search_window: int = 21) -> np.ndarray:
    """Non-Local Means gürültü azaltma (cv2.fastNlMeansDenoisingColored).

    Her pikseli yalnızca komşularıyla değil, görüntüdeki BENZER yamalarla (patch)
    ortalar. Bu sayede kenarları Gauss bulanıklaştırmasına göre çok daha iyi korur.
    - h        : parlaklık kanalı için filtre gücü (büyük = daha çok yumuşatma,
                 ama ayrıntı kaybı da artar)
    - h_color  : renk kanalları için filtre gücü
    """
    return cv2.fastNlMeansDenoisingColored(img, None, h, h_color,
                                           template_window, search_window)


def denoise_clahe(img: np.ndarray) -> np.ndarray:
    """Birleşik işlem: önce gürültü azaltma, sonra CLAHE.

    Sıralama bilinçlidir: CLAHE kontrastı artırırken gürültüyü de büyütür. Gürültü
    önce temizlenirse CLAHE'nin yapay doku/kenar üretme riski azalır.
    """
    return clahe(denoise(img))


# Varyant adı -> fonksiyon. Deney scriptleri ve arayüz bu sözlüğü kullanır.
ENHANCERS = {
    "original": lambda img: img.copy(),
    "gamma": gamma_correction,
    "clahe": clahe,
    "denoise": denoise,
    "denoise_clahe": denoise_clahe,
}


def enhance(img: np.ndarray, method: str) -> np.ndarray:
    """Tek giriş noktası: enhance(img, "clahe") gibi kullanılır."""
    if method not in ENHANCERS:
        raise ValueError(f"Bilinmeyen yöntem: {method}. Seçenekler: {list(ENHANCERS)}")
    return ENHANCERS[method](img)
