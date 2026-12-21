"""Kör Nokta - deney sürümleri: aynı görüntünün 6 hali ve AUTO karar kaydı.
Sürümler: orijinal, gamma, clahe, denoise, combo, auto (varsayılanlar configs/methods.json)."""
import os
import glob
import shutil
import cv2
try:
    from .methods import gamma, clahe, denoise, combo
    from .auto import auto_enhance, load_thresholds
except ImportError:
    from methods import gamma, clahe, denoise, combo
    from auto import auto_enhance, load_thresholds

VERSIONS = ["orijinal", "gamma", "clahe", "denoise", "combo", "auto"]
P = {"gamma_g": 0.6, "clahe_clip": 2.0, "clahe_tile": 8, "denoise_h": 8}


def apply_version(img, version, T=None):
    """Döndürür: (görüntü, notlar veya None, önce ölçüm veya None, sonra ölçüm veya None)."""
    if version == "orijinal":
        return img, None, None, None
    if version == "gamma":
        return gamma(img, P["gamma_g"]), None, None, None
    if version == "clahe":
        return clahe(img, P["clahe_clip"], P["clahe_tile"]), None, None, None
    if version == "denoise":
        return denoise(img, P["denoise_h"]), None, None, None
    if version == "combo":
        return combo(img, P["denoise_h"], P["clahe_clip"], P["clahe_tile"]), None, None, None
    if version == "auto":
        return auto_enhance(img, T)
    raise ValueError(version)


def decision_row(dataset, name, notes, before, after):
    """auto_decisions.csv için tek satır."""
    row = {"dataset": dataset, "image": name}
    row.update({f"once_{k}": v for k, v in before.items()})
    row.update({f"sonra_{k}": v for k, v in after.items()})
    for n in notes:
        if n["adim"] in ("denoise", "gamma", "clahe"):
            row[n["adim"]] = int(n["uygulandi"])
            row[f"{n['adim']}_param"] = n["parametre"]
    row["adim_sayisi"] = row["denoise"] + row["gamma"] + row["clahe"]
    return row


def make_versions(img_dir, lbl_dir, out_root, dataset, versions=VERSIONS, T=None, pre=None):
    """img_dir içindeki her görüntünün sürümlerini out_root/{surum}/images/test altına yazar,
    etiketleri out_root/{surum}/labels/test altına kopyalar. pre: (img, ad) -> img (ör. COCO karartma).
    Döndürür: AUTO karar satırları (liste)."""
    T = T or load_thresholds()
    rows = []
    for v in versions:
        os.makedirs(f"{out_root}/{v}/images/test", exist_ok=True)
        shutil.copytree(lbl_dir, f"{out_root}/{v}/labels/test", dirs_exist_ok=True)
    for f in sorted(glob.glob(f"{img_dir}/*")):
        name = os.path.basename(f)
        img = cv2.imread(f)
        if pre is not None:
            img = pre(img, name)
        for v in versions:
            out, notes, before, after = apply_version(img, v, T)
            cv2.imwrite(f"{out_root}/{v}/images/test/{name}", out)
            if v == "auto":
                rows.append(decision_row(dataset, name, notes, before, after))
    return rows
