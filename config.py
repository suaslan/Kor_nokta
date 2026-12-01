"""Proje genelinde kullanılan yollar ve sabitler.

Büyük dosyalar (veri seti, model çıktıları) OneDrive dışında tutulur, çünkü OneDrive
binlerce görüntüyü senkronize etmeye çalışırsa bilgisayar yavaşlar ve disk dolar.
"""
from pathlib import Path

# Kodun bulunduğu klasör (OneDrive içinde)
PROJECT_ROOT = Path(__file__).resolve().parent

# Büyük dosyaların bulunduğu klasör (OneDrive dışında, D: diski)
WORK_ROOT = Path(r"D:\KorNokta_work")
RAW_DIR = WORK_ROOT / "data" / "raw"            # indirilen orijinal veri setleri
PROCESSED_DIR = WORK_ROOT / "data" / "processed"  # alt küme + iyileştirilmiş varyantlar
RUNS_DIR = WORK_ROOT / "runs"                   # YOLO çıktıları
RESULTS_DIR = WORK_ROOT / "results"             # CSV, grafikler, fail örnekleri

# Deneylerde kullanılan iyileştirme varyantları (sıra raporda da aynı kalmalı)
VARIANTS = ["original", "gamma", "clahe", "denoise", "denoise_clahe"]

# Tekrarlanabilirlik: rastgele seçimler hep aynı sonucu versin
SEED = 42

# Model ayarları: tüm varyantlarda birebir aynı tutulur (adil karşılaştırma)
DET_MODEL = "yolov8s.pt"
IMGSZ = 640

for d in (RAW_DIR, PROCESSED_DIR, RUNS_DIR, RESULTS_DIR):
    d.mkdir(parents=True, exist_ok=True)
