"""GERÇEK backend: arayüzün çağırdığı TEK dosya (Elif Su).

Fonksiyon imzaları mock_backend.py ile birebir aynıdır ve değiştirilmez.
Tüm fonksiyonlar gerçek.
Model ağırlıkları: models/weights/ (M1.pt, M2.pt, M3.pt, M4.pt). Sonuç tabloları: experiments/results/.
"""
import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from kornokta.enhance.features import measure
from kornokta.enhance.methods import gamma, clahe, denoise
from kornokta.enhance.auto import decide, load_thresholds

ROOT = Path(__file__).resolve().parents[1]          # depo kök klasörü
T = load_thresholds(str(ROOT / "configs" / "auto_thresholds.json"))
P = json.load(open(ROOT / "configs" / "methods.json"))

ISIM = {"denoise": "Gürültü azaltma", "gamma": "Gamma düzeltme", "clahe": "CLAHE"}
OLCU = {"denoise": "gurultu", "gamma": "parlaklik", "clahe": "kontrast"}   # her adımın etkilediği ölçü


WEIGHTS = ROOT / "models" / "weights"
RESULTS = ROOT / "experiments" / "results"

# Arayüzde görünen ad -> ağırlık dosyası (hazır modeller Ultralytics tarafından otomatik indirilir)
DET_MODELS = {"Hazır YOLOv8s": "yolov8s.pt", "LLVIP eğitimli": WEIGHTS / "M1.pt",
              "ExDark eğitimli": WEIGHTS / "M2.pt", "LLVIP-AUTO eğitimli": WEIGHTS / "M4.pt"}
SEG_MODELS = {"Hazır YOLOv8n-seg": "yolov8n-seg.pt", "Karanlık COCO eğitimli": WEIGHTS / "M3.pt"}
# Deney tablolarındaki model adları -> arayüz adları
CSV_ADI = {"Hazir YOLOv8s": "Hazır YOLOv8s", "M1 (LLVIP)": "LLVIP eğitimli", "M2 (ExDark)": "ExDark eğitimli",
           "M4 (LLVIP-AUTO)": "LLVIP-AUTO eğitimli", "Hazir YOLOv8n-seg": "Hazır YOLOv8n-seg",
           "M3 (karanlik COCO)": "Karanlık COCO eğitimli"}


def _var(w):
    return isinstance(w, str) or Path(w).exists()


def list_models() -> dict:
    """Sadece ağırlık dosyası bulunan modelleri listeler."""
    return {"detection": [k for k, w in DET_MODELS.items() if _var(w)],
            "segmentation": [k for k, w in SEG_MODELS.items() if _var(w)]}


@lru_cache(maxsize=6)
def _model(model_name):
    from ultralytics import YOLO          # ağır kütüphane, sadece gerekince yüklenir
    w = DET_MODELS.get(model_name) or SEG_MODELS.get(model_name)
    if w is None or not _var(w):
        raise ValueError(f"Model bulunamadı: {model_name}")
    return YOLO(str(w))


def _renk(c):
    rng = np.random.default_rng(int(c) * 7 + 3)
    return tuple(int(x) for x in rng.integers(60, 256, 3))


def analyze(img) -> dict:
    f = measure(img)
    return {"parlaklik": round(f["brightness"], 1), "kontrast": round(f["contrast"], 1),
            "gurultu": round(f["noise"], 4), "karanlik_oran": round(f["dark_ratio"], 2),
            "entropi": round(f["entropy"], 2)}


def _uygula(img, adim, prm):
    if adim == "denoise":
        return denoise(img, int(prm["h"]))
    if adim == "gamma":
        return gamma(img, float(prm["g"]))
    return clahe(img, float(prm["clip"]), int(prm.get("tile", 8)))


def enhance(img, mode: str = "auto", methods=None, params=None):
    """mode='auto': sistem kendi karar verir. mode='manual': methods listesindeki adımlar
    (sıra her zaman denoise -> gamma -> clahe) params ile uygulanır.
    Döndürür: (iyileştirilmiş görüntü, notlar listesi)."""
    params = params or {}
    if mode == "auto":
        plan = decide(measure(img), T)
    else:
        methods = methods or []
        varsayilan = {"denoise": {"h": P["denoise_h"]}, "gamma": {"g": P["gamma_g"]},
                      "clahe": {"clip": P["clahe_clip"], "tile": P["clahe_tile"]}}
        plan = []
        for adim in ["denoise", "gamma", "clahe"]:
            prm = {**varsayilan[adim], **params.get(adim, {})}
            plan.append({"adim": adim, "uygulandi": adim in methods,
                         "parametre": ", ".join(f"{k}={v}" for k, v in prm.items()) if adim in methods else "-",
                         "neden": "Kullanıcı seçimi" if adim in methods else "Kullanıcı seçmedi", **prm})

    out, notes = img, []
    for i, s in enumerate(plan, 1):
        olcu = OLCU[s["adim"]]
        once = analyze(out)[olcu]
        if s["uygulandi"]:
            out = _uygula(out, s["adim"], s)
        sonra = analyze(out)[olcu] if s["uygulandi"] else once
        notes.append({"sira": i, "islem": ISIM[s["adim"]], "parametre": s["parametre"],
                      "neden": s["neden"], "once": {olcu: once}, "sonra": {olcu: sonra},
                      "uygulandi": bool(s["uygulandi"])})
    return out, notes


def _tahmin(img, model_name, conf):
    r = _model(model_name).predict(img, conf=conf, verbose=False)[0]
    objs = []
    for i, (b, c, p) in enumerate(zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int),
                                      r.boxes.conf.cpu().numpy())):
        objs.append({"sinif": r.names[c], "guven": round(float(p), 2),
                     "kutu": [int(v) for v in b], "_c": c, "_i": i})
    return r, objs


def _ciz(vis, objs):
    for o in objs:
        x1, y1, x2, y2 = o["kutu"]
        col = _renk(o["_c"])
        cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
        cv2.putText(vis, f"{o['sinif']} {o['guven']:.2f}", (x1, max(y1 - 5, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)


def _ozet(objs):
    if not objs:
        return "Nesne bulunamadı"
    sayim = pd.Series([o["sinif"] for o in objs]).value_counts()
    liste = ", ".join(f"{n} {k}" for k, n in sayim.items())
    return f"{len(objs)} nesne bulundu ({liste}), ortalama güven {np.mean([o['guven'] for o in objs]):.2f}"


def _temizle(objs):
    for o in objs:
        o.pop("_c", None); o.pop("_i", None)
    return objs


def detect(img, model_name: str, conf: float = 0.25) -> dict:
    _, objs = _tahmin(img, model_name, conf)
    vis = img.copy()
    _ciz(vis, objs)
    return {"gorsel": vis, "nesneler": _temizle(objs), "ozet": _ozet(objs)}


def segment(img, model_name: str, conf: float = 0.25) -> dict:
    r, objs = _tahmin(img, model_name, conf)
    h, w = img.shape[:2]
    overlay = img.copy()
    polys = r.masks.xy if r.masks is not None else []
    for o in objs:
        m = np.zeros((h, w), np.uint8)
        if o["_i"] < len(polys) and len(polys[o["_i"]]) >= 3:
            cv2.fillPoly(m, [polys[o["_i"]].astype(np.int32)], 1)
        mask = m.astype(bool)
        o["maske"] = mask
        overlay[mask] = (0.5 * overlay[mask] + 0.5 * np.array(_renk(o["_c"]))).astype(np.uint8)
    _ciz(overlay, objs)
    return {"gorsel": overlay, "nesneler": _temizle(objs), "ozet": _ozet(objs)}


def quality(reference, img):
    """Referans (temiz) görüntü varsa PSNR ve SSIM; yoksa None (gerçek gece fotoğraflarında referans yok)."""
    if reference is None:
        return None
    if reference.shape != img.shape:
        return None
    psnr = peak_signal_noise_ratio(reference, img, data_range=255)
    ssim = structural_similarity(reference, img, channel_axis=2, data_range=255)
    return {"psnr": round(float(psnr), 2), "ssim": round(float(ssim), 3)}


def _oku(*adlar):
    parcalar = [pd.read_csv(RESULTS / a) for a in adlar if (RESULTS / a).exists()]
    if not parcalar:
        return pd.DataFrame()
    df = pd.concat(parcalar, ignore_index=True)
    if "model" in df:
        df["model"] = df["model"].replace(CSV_ADI)
    return df


def load_results() -> dict:
    """Deney tablolarını okur. Dosyası olmayan tablo boş DataFrame döner."""
    return {"detection": _oku("detection_results_llvip.csv", "detection_results_exdark.csv",
                              "detection_results_m4.csv"),
            "segmentation": _oku("segmentation_results.csv"),
            "per_image": _oku("per_image.csv"),
            "auto_decisions": _oku("auto_decisions_llvip.csv", "auto_decisions_exdark.csv"),
            "calibration": _oku("auto_calibration.csv"),
            "correlation": _oku("correlation.csv")}


FAILURES = ROOT / "experiments" / "failure_cases"


def failure_cases(dataset: str, k: int = 12) -> list:
    """İyileştirmenin tespiti en çok bozduğu örnekler (analiz notebook'u üretir).
    dataset: 'LLVIP' veya 'ExDark'. Klasör yoksa boş liste döner."""
    d = FAILURES / dataset
    if not (d / "meta.csv").exists():
        return []
    out = []
    for r in pd.read_csv(d / "meta.csv").head(k).itertuples():
        once = cv2.imread(str(d / f"{r.sira:02d}_orijinal.jpg"))
        sonra = cv2.imread(str(d / f"{r.sira:02d}_iyilestirilmis.jpg"))
        if once is None or sonra is None:
            continue
        out.append({"orijinal": once, "iyilestirilmis": sonra, "yontem": r.yontem,
                    "f1_once": float(r.f1_once), "f1_sonra": float(r.f1_sonra), "aciklama": r.aciklama})
    return out
