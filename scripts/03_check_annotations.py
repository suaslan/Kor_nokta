"""Adım 3: Anotasyon doğrulaması. Etiket kutuları görüntünün üzerine çizilir.

Kutular nesnelerin üstüne oturuyorsa YOLO formatına çevirme doğrudur. Kayma, ters dönme ya da
ölçek hatası varsa bu görselde hemen fark edilir.

Çalıştırma:  python scripts/03_check_annotations.py
Çıktı:       D:/KorNokta_work/results/annotation_check_{llvip,exdark}.jpg
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

import config
from src.datasets import read_yolo_labels

COCO_NAMES = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 8: "boat",
              15: "cat", 16: "dog", 39: "bottle", 41: "cup", 56: "chair", 60: "dining table"}


def grid_for(ds: str, n: int = 12, tile_w: int = 400):
    img_dir = config.PROCESSED_DIR / ds / "original" / "images"
    lbl_dir = config.PROCESSED_DIR / ds / "original" / "labels"
    files = sorted(img_dir.glob("*.png"))
    rng = np.random.default_rng(config.SEED)
    tiles = []
    for p in rng.choice(files, min(n, len(files)), replace=False):
        img = cv2.imread(str(p))
        h, w = img.shape[:2]
        # Karanlık görüntülerde kutuları görebilmek için yalnızca GÖRSELLEŞTİRMEDE aydınlatma
        vis = cv2.convertScaleAbs(img, alpha=2.5, beta=30)
        for c, x1, y1, x2, y2 in read_yolo_labels(lbl_dir / f"{p.stem}.txt", w, h):
            cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), max(2, w // 300))
            cv2.putText(vis, COCO_NAMES.get(int(c), str(int(c))), (int(x1), max(15, int(y1) - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, w / 800, (0, 255, 0), max(1, w // 400))
        vis = cv2.resize(vis, (tile_w, int(tile_w * h / w)))
        vis = cv2.copyMakeBorder(vis, 0, 300 - vis.shape[0] if vis.shape[0] < 300 else 0, 0, 0,
                                 cv2.BORDER_CONSTANT)[:300]
        cv2.putText(vis, p.stem, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        tiles.append(vis)
    rows = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]
    out = config.RESULTS_DIR / f"annotation_check_{ds}.jpg"
    cv2.imwrite(str(out), np.vstack(rows))
    print("Kaydedildi:", out)


if __name__ == "__main__":
    for ds in ("llvip", "exdark"):
        grid_for(ds)
