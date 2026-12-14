"""Kör Nokta - AUTO: görüntüye bakıp hangi iyileştirmenin uygulanacağına kendi karar veren sistem.
Sıra: ölç -> gürültü giderme -> gamma -> CLAHE -> tekrar ölç. Her karar bir not olarak kaydedilir."""
import json
import math
import os
try:   # depoda paket olarak: kornokta.enhance.auto
    from .features import measure
    from .methods import gamma, clahe, denoise
except ImportError:   # Kaggle'da tek dosya olarak
    from features import measure
    from methods import gamma, clahe, denoise

DEFAULT_T = {"T_karanlik": 80, "T_kontrast": 35, "T_gurultu": 0.02}


def load_thresholds(path="configs/auto_thresholds.json"):
    if os.path.exists(path):
        return {**DEFAULT_T, **json.load(open(path))}
    return dict(DEFAULT_T)


def decide(f, T):
    """f: measure() çıktısı. Hangi adımların hangi parametreyle uygulanacağını döndürür (görüntüye dokunmaz)."""
    plan = []
    # 1) Gürültü: önce temizlenir, yoksa gamma ve CLAHE gürültüyü de büyütür
    if f["noise"] > T["T_gurultu"]:
        h = int(min(15, max(3, round(f["noise"] * 255))))
        plan.append({"adim": "denoise", "uygulandi": True, "parametre": f"h={h}",
                     "neden": f"gürültü {f['noise']:.4f} > eşik {T['T_gurultu']}", "h": h})
    else:
        plan.append({"adim": "denoise", "uygulandi": False, "parametre": "-",
                     "neden": f"gürültü {f['noise']:.4f} ≤ eşik {T['T_gurultu']}, gerek yok"})
    # 2) Karanlık: gamma, ortalama parlaklığı ~%45 seviyesine çekecek şekilde uyarlanır
    if f["brightness"] < T["T_karanlik"]:
        m = max(f["brightness"], 1.0) / 255.0
        g = round(min(1.0, max(0.35, math.log(0.45) / math.log(m))), 2)
        plan.append({"adim": "gamma", "uygulandi": True, "parametre": f"g={g}",
                     "neden": f"parlaklık {f['brightness']:.1f} < eşik {T['T_karanlik']}", "g": g})
    else:
        plan.append({"adim": "gamma", "uygulandi": False, "parametre": "-",
                     "neden": f"parlaklık {f['brightness']:.1f} ≥ eşik {T['T_karanlik']}, yeterince aydınlık"})
    # 3) Düşük kontrast: CLAHE, kontrast çok düşükse daha güçlü
    if f["contrast"] < T["T_kontrast"]:
        clip = 3.0 if f["contrast"] < 20 else 2.0
        plan.append({"adim": "clahe", "uygulandi": True, "parametre": f"clip={clip}, tile=8",
                     "neden": f"kontrast {f['contrast']:.1f} < eşik {T['T_kontrast']}", "clip": clip})
    else:
        plan.append({"adim": "clahe", "uygulandi": False, "parametre": "-",
                     "neden": f"kontrast {f['contrast']:.1f} ≥ eşik {T['T_kontrast']}, yeterli"})
    return plan


def auto_enhance(img, T=None):
    """Döndürür: (iyileştirilmiş görüntü, notlar, önce ölçümleri, sonra ölçümleri)."""
    T = T or load_thresholds()
    before = measure(img)
    plan = decide(before, T)
    out = img
    for step in plan:
        if not step["uygulandi"]:
            continue
        if step["adim"] == "denoise":
            out = denoise(out, step["h"])
        elif step["adim"] == "gamma":
            out = gamma(out, step["g"])
        elif step["adim"] == "clahe":
            out = clahe(out, step["clip"], 8)
    after = measure(out)
    notes = [{k: s[k] for k in ("adim", "uygulandi", "parametre", "neden")} for s in plan]
    if not any(s["uygulandi"] for s in plan):
        notes.append({"adim": "sonuç", "uygulandi": False, "parametre": "-",
                      "neden": "görüntü iyi durumda, değişiklik yapılmadı"})
    return out, notes, before, after


def notes_text(notes, before, after):
    """Arayüzdeki not paneli için okunur metin."""
    lines = []
    for n in notes:
        isaret = "✓" if n["uygulandi"] else "–"
        lines.append(f"{isaret} {n['adim']}: {n['neden']}" + (f" ({n['parametre']})" if n["uygulandi"] else ""))
    lines.append(f"Parlaklık {before['brightness']:.0f} → {after['brightness']:.0f}, "
                 f"kontrast {before['contrast']:.0f} → {after['contrast']:.0f}")
    return "\n".join(lines)
