"""Adım 0: Ortam kontrolü. Tüm kütüphaneler yüklü mü, YOLO çalışıyor mu?

Çalıştırma (proje klasöründen):  python scripts/00_check_env.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2, numpy, torch, ultralytics, skimage, albumentations, pandas  # noqa: E401
import config

print("Python        :", sys.version.split()[0])
print("PyTorch       :", torch.__version__, "| CUDA:", torch.cuda.is_available())
print("Ultralytics   :", ultralytics.__version__)
print("OpenCV        :", cv2.__version__)
print("scikit-image  :", skimage.__version__)
print("Albumentations:", albumentations.__version__)
print("Çalışma klasörü:", config.WORK_ROOT, "| var mı:", config.WORK_ROOT.exists())

# YOLO testi: Ultralytics içindeki örnek görüntüde çıkarım yap
from ultralytics import YOLO
from ultralytics.utils import ASSETS

model = YOLO(str(config.WORK_ROOT / config.DET_MODEL)) if (config.WORK_ROOT / config.DET_MODEL).exists() \
    else YOLO(config.DET_MODEL)
res = model.predict(ASSETS / "bus.jpg", imgsz=config.IMGSZ, device="cpu", verbose=False)[0]
names = [res.names[int(c)] for c in res.boxes.cls]
print(f"YOLO testi    : {len(names)} nesne bulundu -> {names}")
print("\nORTAM HAZIR ✅")
