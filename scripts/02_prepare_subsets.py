"""Adım 2: LLVIP ve ExDark alt kümelerini seç, zip'ten çıkar, YOLO formatına çevir.

Çalıştırma:  python scripts/02_prepare_subsets.py

Seçim stratejisi
  LLVIP : visible/test (3.463 kare) sıralanır ve EŞİT ARALIKLARLA 300 kare alınır
          (sistematik örnekleme). Kareler videodan geldiği için ardışık kareler neredeyse
          aynıdır; rastgele seçim aynı sahneden kopyalar getirebilirdi. Eşit aralık tüm
          sahneleri ve tüm test süresini kapsar.
  ExDark: Yalnızca resmi TEST bölümü (imageclasslist 5. sütun = 3). Her sınıftan 40 görüntü
          (12 x 40 = 480), seed=42 ile rastgele -> sınıf dengesi + tekrarlanabilirlik.

Görüntüler kayıpsız PNG olarak yazılır. Böylece tüm varyantlar (original dahil) aynı
kayıpsız formatta olur; JPEG sıkıştırma artefaktı varyantlar arasında fark yaratmaz.

Çıktılar
  D:/KorNokta_work/data/processed/{llvip,exdark}/original/images/*.png
  D:/KorNokta_work/data/processed/{llvip,exdark}/original/labels/*.txt
  D:/KorNokta_work/results/subset_{llvip,exdark}.csv   (seçilen görüntülerin listesi + bilgileri)
"""
import sys
import zipfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

import config
from src.datasets import (EXDARK_CLASS_IDS, EXDARK_LIGHT, decode_image, parse_exdark_txt,
                          parse_llvip_xml, to_yolo_lines)

N_LLVIP = 300
N_EXDARK_PER_CLASS = 40


def out_dirs(ds: str):
    img_dir = config.PROCESSED_DIR / ds / "original" / "images"
    lbl_dir = config.PROCESSED_DIR / ds / "original" / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    return img_dir, lbl_dir


def save_sample(img, lines, stem, img_dir, lbl_dir):
    cv2.imwrite(str(img_dir / f"{stem}.png"), img)
    (lbl_dir / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))


def prepare_llvip():
    z = zipfile.ZipFile(config.RAW_DIR / "llvip" / "LLVIP.zip")
    pool = sorted(n for n in z.namelist()
                  if n.startswith("LLVIP/visible/test/") and n.lower().endswith(".jpg"))
    idx = np.linspace(0, len(pool) - 1, N_LLVIP).round().astype(int)   # sistematik örnekleme
    chosen = [pool[i] for i in idx]
    print(f"LLVIP: havuz {len(pool)} kare -> {len(chosen)} seçildi (adım ~ {len(pool) / N_LLVIP:.1f})")

    img_dir, lbl_dir = out_dirs("llvip")
    rows, total_clipped = [], 0
    for name in tqdm(chosen, desc="LLVIP"):
        stem = Path(name).stem
        img = decode_image(z.read(name))
        h, w = img.shape[:2]
        boxes = parse_llvip_xml(z.read(f"LLVIP/Annotations/{stem}.xml"))
        lines, clipped = to_yolo_lines(boxes, w, h)
        total_clipped += clipped
        save_sample(img, lines, stem, img_dir, lbl_dir)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        rows.append({"file": stem, "width": w, "height": h, "n_person": len(lines),
                     "mean_brightness": round(float(gray.mean()), 2)})
    df = pd.DataFrame(rows)
    df.to_csv(config.RESULTS_DIR / "subset_llvip.csv", index=False)
    print(f"  toplam kişi kutusu: {df.n_person.sum()} | kişisiz kare: {(df.n_person == 0).sum()} "
          f"| kırpılan kutu: {total_clipped} | ort. parlaklık: {df.mean_brightness.mean():.1f}/255")


def prepare_exdark():
    raw = config.RAW_DIR / "exdark"
    zi, za = zipfile.ZipFile(raw / "ExDark.zip"), zipfile.ZipFile(raw / "ExDark_Annno.zip")
    # __MACOSX/ çöp girdileri atlanır; eşleştirme büyük/küçük harfe duyarsız
    imgs = {n.split("/")[-1].lower(): n for n in zi.namelist()
            if n.startswith("ExDark/") and not n.endswith("/")}
    anns = {n.split("/")[-1].lower(): n for n in za.namelist()
            if n.startswith("ExDark_Annno/") and n.endswith(".txt")}

    meta = pd.read_csv(raw / "imageclasslist.txt", sep=r"\s+", skiprows=1,
                       names=["name", "cls", "light", "inout", "split"])
    test = meta[meta.split == 3]
    rng = np.random.default_rng(config.SEED)
    chosen = pd.concat([g.iloc[rng.choice(len(g), N_EXDARK_PER_CLASS, replace=False)]
                        for _, g in test.groupby("cls")])
    print(f"ExDark: test bölümü {len(test)} görüntü -> {len(chosen)} seçildi "
          f"({N_EXDARK_PER_CLASS} x {test.cls.nunique()} sınıf)")

    img_dir, lbl_dir = out_dirs("exdark")
    rows, total_clipped = [], 0
    for r in tqdm(chosen.itertuples(), total=len(chosen), desc="ExDark"):
        img = decode_image(zi.read(imgs[r.name.lower()]))
        h, w = img.shape[:2]
        boxes = parse_exdark_txt(za.read(anns[(r.name + ".txt").lower()]).decode("utf-8"))
        lines, clipped = to_yolo_lines(boxes, w, h)
        total_clipped += clipped
        stem = Path(r.name).stem
        save_sample(img, lines, stem, img_dir, lbl_dir)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        rows.append({"file": stem, "orig_name": r.name, "folder_class": EXDARK_CLASS_IDS[r.cls - 1],
                     "light": EXDARK_LIGHT[r.light - 1], "indoor_outdoor": "indoor" if r.inout == 1 else "outdoor",
                     "width": w, "height": h, "n_objects": len(lines),
                     "mean_brightness": round(float(gray.mean()), 2)})
    df = pd.DataFrame(rows)
    df.to_csv(config.RESULTS_DIR / "subset_exdark.csv", index=False)
    print(f"  toplam nesne kutusu: {df.n_objects.sum()} | kırpılan kutu: {total_clipped} "
          f"| ort. parlaklık: {df.mean_brightness.mean():.1f}/255")
    print("  ışık türü dağılımı:", dict(Counter(df.light)))


if __name__ == "__main__":
    prepare_llvip()
    prepare_exdark()
    print("\nAlt kümeler hazır:", config.PROCESSED_DIR)
