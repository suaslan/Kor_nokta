"""LLVIP ve ExDark veri setlerini okuma ve YOLO formatına çevirme yardımcıları.

YOLO etiket formatı (her görüntü için aynı adlı bir .txt, her satır bir nesne):
    <sınıf_id> <x_merkez> <y_merkez> <genişlik> <yükseklik>
Koordinatlar görüntü boyutuna bölünerek 0–1 aralığına normalize edilir.

Sınıf numaraları olarak COCO'nun 80 sınıflık indeksleri kullanılır. Böylece COCO üzerinde
önceden eğitilmiş YOLOv8 modeli, hiç eğitim yapmadan doğrudan değerlendirilebilir.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET

import cv2
import numpy as np

# ExDark sınıf adı -> COCO sınıf indeksi (YOLOv8'in kullandığı 0–79 numaralandırma)
EXDARK_TO_COCO = {
    "People": 0,      # person
    "Bicycle": 1,     # bicycle
    "Car": 2,         # car
    "Motorbike": 3,   # motorcycle
    "Bus": 5,         # bus
    "Boat": 8,        # boat
    "Bottle": 39,     # bottle
    "Cup": 41,        # cup
    "Chair": 56,      # chair
    "Cat": 15,        # cat
    "Dog": 16,        # dog
    "Table": 60,      # dining table (ExDark "Table" her tür masayı kapsar -> sınırlılık)
}
EXDARK_CLASS_IDS = ["Bicycle", "Boat", "Bottle", "Bus", "Car", "Cat",
                    "Chair", "Cup", "Dog", "Motorbike", "People", "Table"]  # imageclasslist 1..12
EXDARK_LIGHT = ["Low", "Ambient", "Object", "Single", "Weak", "Strong",
                "Screen", "Window", "Shadow", "Twilight"]                   # imageclasslist 1..10
LLVIP_PERSON = 0  # LLVIP'in tek sınıfı "person" -> COCO 0


def decode_image(data: bytes) -> np.ndarray:
    """Zip'ten okunan baytları BGR görüntüye çevirir.

    IMREAD_IGNORE_ORIENTATION: Telefon fotoğraflarındaki EXIF "döndürme" bilgisini yok sayar.
    Anotasyonlar ham piksel düzeni üzerinde yapıldığı için görüntüyü döndürmek kutuları kaydırırdı.
    IMREAD_COLOR: gri tonlu / alfa kanallı dosyalar da 3 kanallı BGR'a çevrilir.
    """
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if img is None:
        raise ValueError("Görüntü çözülemedi")
    return img


def parse_llvip_xml(xml_bytes: bytes) -> list[tuple[int, float, float, float, float]]:
    """LLVIP Pascal VOC XML -> [(sınıf, xmin, ymin, xmax, ymax), ...] (piksel)."""
    root = ET.fromstring(xml_bytes)
    boxes = []
    for obj in root.iter("object"):
        if obj.findtext("name", "").strip() != "person":
            continue
        bb = obj.find("bndbox")
        x1, y1, x2, y2 = (float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
        boxes.append((LLVIP_PERSON, x1, y1, x2, y2))
    return boxes


def parse_exdark_txt(txt: str) -> list[tuple[int, float, float, float, float]]:
    """ExDark bbGt satırları -> [(coco_sınıf, xmin, ymin, xmax, ymax), ...] (piksel).

    Satır biçimi: "<Sınıf> l t w h 0 0 0 0 0 0 0"  (l=sol, t=üst, w=genişlik, h=yükseklik).
    '%' ile başlayan ilk satır araç bilgisidir, atlanır.
    """
    boxes = []
    for line in txt.splitlines():
        if not line.strip() or line.startswith("%"):
            continue
        t = line.split()
        l, top, w, h = map(float, t[1:5])
        boxes.append((EXDARK_TO_COCO[t[0]], l, top, l + w, top + h))
    return boxes


def to_yolo_lines(boxes, img_w: int, img_h: int) -> tuple[list[str], int]:
    """Piksel kutuları YOLO satırlarına çevirir. Görüntü dışına taşan kutular kırpılır.

    Dönüş: (satırlar, kırpılan_kutu_sayısı). Kırpma sonrası alanı kalmayan kutular atılır.
    """
    lines, clipped = [], 0
    for c, x1, y1, x2, y2 in boxes:
        cx1, cy1 = max(0.0, x1), max(0.0, y1)
        cx2, cy2 = min(float(img_w), x2), min(float(img_h), y2)
        if (cx1, cy1, cx2, cy2) != (x1, y1, x2, y2):
            clipped += 1
        if cx2 - cx1 < 1 or cy2 - cy1 < 1:
            continue
        xc, yc = (cx1 + cx2) / 2 / img_w, (cy1 + cy2) / 2 / img_h
        bw, bh = (cx2 - cx1) / img_w, (cy2 - cy1) / img_h
        lines.append(f"{c} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
    return lines, clipped


def read_yolo_labels(path, img_w: int, img_h: int) -> np.ndarray:
    """YOLO .txt -> N x 5 dizi [sınıf, x1, y1, x2, y2] (piksel). Görselleştirme/analiz için."""
    rows = []
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                c, xc, yc, w, h = map(float, line.split())
                rows.append([c, (xc - w / 2) * img_w, (yc - h / 2) * img_h,
                             (xc + w / 2) * img_w, (yc + h / 2) * img_h])
    return np.array(rows, dtype=np.float32).reshape(-1, 5)
