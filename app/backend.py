"""GERÇEK backend: arayüzün çağırdığı TEK dosya (Elif Su).

Fonksiyon imzaları mock_backend.py ile birebir aynıdır ve değiştirilmez.
Hazır olanlar: analyze, enhance, quality. Diğerleri 3. ve 5. günde yazılacak.
"""
import json
from pathlib import Path

import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from kornokta.enhance.features import measure
from kornokta.enhance.methods import gamma, clahe, denoise
from kornokta.enhance.auto import decide, load_thresholds

ROOT = Path(__file__).resolve().parents[1]          # depo kök klasörü
T = load_thresholds(str(ROOT / "configs" / "auto_thresholds.json"))
P = json.load(open(ROOT / "configs" / "methods.json"))

ISIM = {"denoise": "Gürültü azaltma", "gamma": "Gamma düzeltme", "clahe": "CLAHE"}
OLCU = {"denoise": "gurultu", "gamma": "parlaklik", "clahe": "kontrast"}   # her adımın etkilediği ölçü


def list_models() -> dict:
    raise NotImplementedError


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


def detect(img, model_name: str, conf: float = 0.25) -> dict:
    raise NotImplementedError


def segment(img, model_name: str, conf: float = 0.25) -> dict:
    raise NotImplementedError


def quality(reference, img):
    """Referans (temiz) görüntü varsa PSNR ve SSIM; yoksa None (gerçek gece fotoğraflarında referans yok)."""
    if reference is None:
        return None
    if reference.shape != img.shape:
        return None
    psnr = peak_signal_noise_ratio(reference, img, data_range=255)
    ssim = structural_similarity(reference, img, channel_axis=2, data_range=255)
    return {"psnr": round(float(psnr), 2), "ssim": round(float(ssim), 3)}


def load_results() -> dict:
    raise NotImplementedError


def failure_cases(dataset: str, k: int = 12) -> list:
    raise NotImplementedError
