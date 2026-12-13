"""SAHTE backend: Sude'nin arayüzü ilk günden kurabilmesi için.

Fonksiyon imzaları app/backend.py ile birebir aynıdır. Gerçek fonksiyonlar
hazır oldukça arayüzde USE_MOCK = False yapılarak gerçeğine geçilir.
Görüntüler her yerde BGR uint8 numpy dizisidir.
"""
import cv2
import numpy as np
import pandas as pd


def list_models() -> dict:
    return {
        "detection": ["Hazır YOLOv8s", "LLVIP eğitimli", "ExDark eğitimli", "LLVIP-AUTO eğitimli"],
        "segmentation": ["Hazır YOLOv8n-seg", "Karanlık COCO eğitimli"],
    }


def analyze(img) -> dict:
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    L = lab[:, :, 0].astype(np.float32)
    return {
        "parlaklik": round(float(L.mean()), 1),
        "kontrast": round(float(L.std()), 1),
        "gurultu": 0.031,
        "karanlik_oran": round(float((L < 50).mean()), 2),
        "entropi": 5.9,
    }


def enhance(img, mode: str = "auto", methods=None, params=None):
    once = analyze(img)
    out = cv2.convertScaleAbs(img, alpha=1.8, beta=30)  # sahte "iyileştirme"
    sonra = analyze(out)
    neden = "Kullanıcı seçimi" if mode == "manual" else None
    notes = [
        {"sira": 1, "islem": "Gürültü azaltma", "parametre": "h=8",
         "neden": neden or "Tahmini gürültü 0.031, eşik 0.020 üstünde",
         "once": {"gurultu": 0.031}, "sonra": {"gurultu": 0.012}, "uygulandi": True},
        {"sira": 2, "islem": "Gamma düzeltme", "parametre": "g=0.44",
         "neden": neden or f"Parlaklık {once['parlaklik']}, eşik 80 altında",
         "once": {"parlaklik": once["parlaklik"]}, "sonra": {"parlaklik": sonra["parlaklik"]},
         "uygulandi": True},
        {"sira": 3, "islem": "CLAHE", "parametre": "-",
         "neden": "Gamma sonrası kontrast 38, eşik 35 üstünde",
         "once": {"kontrast": 38.0}, "sonra": {"kontrast": 38.0}, "uygulandi": False},
    ]
    return out, notes


def _fake_boxes(img):
    h, w = img.shape[:2]
    return [
        {"sinif": "person", "guven": 0.81, "kutu": [int(w * .10), int(h * .30), int(w * .25), int(h * .90)]},
        {"sinif": "person", "guven": 0.67, "kutu": [int(w * .50), int(h * .35), int(w * .62), int(h * .88)]},
        {"sinif": "car", "guven": 0.74, "kutu": [int(w * .65), int(h * .55), int(w * .95), int(h * .85)]},
    ]


def detect(img, model_name: str, conf: float = 0.25) -> dict:
    vis = img.copy()
    objs = [o for o in _fake_boxes(img) if o["guven"] >= conf]
    for o in objs:
        x1, y1, x2, y2 = o["kutu"]
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(vis, f"{o['sinif']} {o['guven']:.2f}", (x1, max(y1 - 5, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    ort = np.mean([o["guven"] for o in objs]) if objs else 0
    return {"gorsel": vis, "nesneler": objs,
            "ozet": f"{len(objs)} nesne bulundu, ortalama güven {ort:.2f} (SAHTE)"}


def segment(img, model_name: str, conf: float = 0.25) -> dict:
    res = detect(img, model_name, conf)
    h, w = img.shape[:2]
    overlay = img.copy()
    for o in res["nesneler"]:
        x1, y1, x2, y2 = o["kutu"]
        mask = np.zeros((h, w), dtype=bool)
        cv2.ellipse(mask.view(np.uint8), ((x1 + x2) // 2, (y1 + y2) // 2),
                    ((x2 - x1) // 2, (y2 - y1) // 2), 0, 0, 360, 1, -1)
        o["maske"] = mask
        overlay[mask] = (0.5 * overlay[mask] + 0.5 * np.array([255, 0, 255])).astype(np.uint8)
    res["gorsel"] = overlay
    return res


def quality(reference, img):
    if reference is None:
        return None
    return {"psnr": 18.4, "ssim": 0.61}


def load_results() -> dict:
    versions = ["orijinal", "gamma", "clahe", "denoise", "combo", "auto"]
    rng = np.random.default_rng(42)
    det = pd.DataFrame([
        {"dataset": d, "model": m, "version": v,
         "mAP50": round(rng.uniform(.4, .9), 3), "mAP50_95": round(rng.uniform(.2, .6), 3),
         "precision": round(rng.uniform(.5, .9), 3), "recall": round(rng.uniform(.4, .9), 3),
         "n_images": 1000}
        for d, m in [("LLVIP", "Hazır YOLOv8s"), ("LLVIP", "LLVIP eğitimli"),
                     ("ExDark", "Hazır YOLOv8s"), ("ExDark", "ExDark eğitimli")]
        for v in versions])
    seg = pd.DataFrame([
        {"level": lv, "model": m, "version": v,
         "box_mAP50_95": round(rng.uniform(.2, .5), 3), "mask_mAP50_95": round(rng.uniform(.15, .45), 3),
         "mask_iou": round(rng.uniform(.5, .8), 3), "boundary_f1": round(rng.uniform(.3, .7), 3),
         "psnr": round(rng.uniform(10, 25), 2), "ssim": round(rng.uniform(.3, .8), 3)}
        for m in ["Hazır YOLOv8n-seg", "Karanlık COCO eğitimli"]
        for lv in ["hafif", "orta", "agir"] for v in versions])
    return {"detection": det, "segmentation": seg,
            "per_image": pd.DataFrame(), "correlation": pd.DataFrame()}


def failure_cases(dataset: str, k: int = 12) -> list:
    out = []
    for i in range(min(k, 4)):
        img = np.full((240, 320, 3), 30 + i * 10, dtype=np.uint8)
        out.append({"orijinal": img, "iyilestirilmis": cv2.convertScaleAbs(img, alpha=2.5),
                    "yontem": "clahe", "f1_once": 0.8, "f1_sonra": 0.5,
                    "aciklama": "SAHTE örnek: gürültü büyüdü, sahte kenarlar oluştu"})
    return out
