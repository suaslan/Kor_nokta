"""Adım 4: Her alt kümeye 4 iyileştirme yöntemini uygula -> iyileştirilmiş görüntü havuzları.

Çalıştırma:  python scripts/04_make_variants.py

Her görüntü için gamma, clahe, denoise ve denoise_clahe varyantları üretilir. Etiketler
DEĞİŞMEZ (iyileştirme piksellerin yerini değiştirmez), bu yüzden original/labels kopyalanır.
YOLO, etiketi görüntü yolundaki "images" kelimesini "labels" ile değiştirerek bulur; bu nedenle
her varyant kendi images/ + labels/ klasörüne sahiptir.

Non-Local Means yavaş olduğu için (büyük görüntüde ~1-2 sn) işlem tüm CPU çekirdeklerine
dağıtılır. denoise_clahe, hesaplanmış denoise sonucunun üzerine CLAHE uygulanarak üretilir;
bu src.enhancement.denoise_clahe ile birebir aynı sonucu verir, sadece NLM iki kez çalışmaz.
"""
import os
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
from tqdm import tqdm

import config
from src.enhancement import clahe, denoise, gamma_correction


def process_one(args):
    src, ds = args
    img = cv2.imread(str(src))
    den = denoise(img)
    outs = {"gamma": gamma_correction(img), "clahe": clahe(img),
            "denoise": den, "denoise_clahe": clahe(den)}
    for v, out in outs.items():
        cv2.imwrite(str(config.PROCESSED_DIR / ds / v / "images" / src.name), out)
    return src.name


def make_variants(ds: str):
    base = config.PROCESSED_DIR / ds / "original"
    files = sorted((base / "images").glob("*.png"))
    for v in config.VARIANTS[1:]:
        (config.PROCESSED_DIR / ds / v / "images").mkdir(parents=True, exist_ok=True)
        lbl = config.PROCESSED_DIR / ds / v / "labels"
        if lbl.exists():
            shutil.rmtree(lbl)
        shutil.copytree(base / "labels", lbl)
    workers = max(1, (os.cpu_count() or 2) - 2)   # 2 çekirdeği bilgisayarın kullanımına bırak
    with ProcessPoolExecutor(workers) as ex:
        list(tqdm(ex.map(process_one, [(f, ds) for f in files]), total=len(files), desc=ds))


if __name__ == "__main__":
    for ds in ("llvip", "exdark"):
        make_variants(ds)
    print("Varyantlar hazır:", config.PROCESSED_DIR)
