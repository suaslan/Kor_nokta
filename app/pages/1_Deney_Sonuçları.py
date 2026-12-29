import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from app.ayar import backend, USE_MOCK

st.set_page_config(page_title="Deney Sonuçları", layout="wide")
st.title("Deney Sonuçları")

if USE_MOCK:
    st.warning("Şu an SAHTE veri gösteriliyor (mock). Sayılar gerçek değil.")

SURUMLER = ["orijinal", "gamma", "clahe", "denoise", "combo", "auto"]


@st.cache_data
def sonuclari_yukle():
    return backend.load_results()


def renk(v):
    if pd.isna(v) or v == 0:
        return ""
    return "color: #2e9e5b" if v > 0 else "color: #d64545"


def sirala_ve_fark(d, metrik):
    d = d.copy()
    ref = d[d["version"] == "orijinal"].set_index("model")[metrik]
    d["Δ " + metrik] = d[metrik] - d["model"].map(ref)
    d["_s"] = d["version"].map(SURUMLER.index)
    return d.sort_values(["model", "_s"]).drop(columns="_s")


def tablo(d, fark_sutunlari, atla=()):
    bicim = {c: "{:.3f}" for c in d.select_dtypes("float").columns}
    for c in fark_sutunlari:
        bicim[c] = "{:+.3f}"
    st.dataframe(d.drop(columns=list(atla)).style.map(renk, subset=fark_sutunlari).format(bicim),
                 hide_index=True, width="stretch")


def grafik(d, metrik):
    st.bar_chart(d.pivot(index="version", columns="model", values=metrik).reindex(SURUMLER),
                 stack=False, sort=False)


sonuc = sonuclari_yukle()
det, seg = sonuc["detection"], sonuc["segmentation"]
if det.empty and seg.empty:
    st.warning("Henüz sonuç dosyası yok.")
    st.stop()

sek_tespit, sek_seg, sek_egitim, sek_auto = st.tabs(
    ["Tespit", "Segmentasyon", "Eğitim etkisi", "AUTO"])

with sek_tespit:
    veri_seti = st.selectbox("Veri seti", sorted(det["dataset"].unique()))
    d = sirala_ve_fark(det[det["dataset"] == veri_seti], "mAP50")
    tablo(d, ["Δ mAP50"], atla=["dataset"])
    st.caption("Δ mAP50: aynı modelin orijinal görüntüdeki mAP50 değerine göre fark.")
    grafik(d, "mAP50")

with sek_seg:
    seviye = st.selectbox("Karartma seviyesi", ["hafif", "orta", "agir"])
    s = sirala_ve_fark(seg[seg["level"] == seviye], "mask_mAP50_95")
    tablo(s, ["Δ mask_mAP50_95"], atla=["level"])
    st.caption("PSNR ve SSIM, iyileştirilmiş görüntünün temiz görüntüye benzerliğini gösterir.")
    grafik(s, "mask_mAP50_95")

with sek_egitim:
    st.write("Eğitimli model, hazır modele göre ne kadar kazanıyor? "
             "Orijinal satırı eğitimin tek başına etkisini gösterir.")
    e = det[det["model"] != "LLVIP-AUTO eğitimli"].copy()
    e["tur"] = e["model"].str.startswith("Hazır").map({True: "Hazır", False: "Eğitimli"})
    t = e.pivot_table(index=["dataset", "version"], columns="tur", values="mAP50").reset_index()
    t.columns.name = None
    t["Eğitim kazancı"] = t["Eğitimli"] - t["Hazır"]
    t["_s"] = t["version"].map(SURUMLER.index)
    t = t.sort_values(["dataset", "_s"]).drop(columns="_s")
    tablo(t, ["Eğitim kazancı"])

with sek_auto:
    st.write("AUTO sürümü, en iyi sabit yöntemle ve orijinalle karşılaştırılıyor.")
    sabit = ["gamma", "clahe", "denoise", "combo"]
    satirlar = []
    for (ds, m), g in det.groupby(["dataset", "model"]):
        g = g.set_index("version")["mAP50"]
        if not set(sabit) <= set(g.index):
            continue
        en_iyi = g[sabit].idxmax()
        satirlar.append({"dataset": ds, "model": m, "orijinal": g["orijinal"],
                         "AUTO": g["auto"], "en iyi sabit": en_iyi,
                         "en iyi sabit mAP50": g[en_iyi],
                         "AUTO − en iyi sabit": g["auto"] - g[en_iyi],
                         "AUTO − orijinal": g["auto"] - g["orijinal"]})
    if satirlar:
        tablo(pd.DataFrame(satirlar), ["AUTO − en iyi sabit", "AUTO − orijinal"])
    else:
        st.info("AUTO karşılaştırması için tüm sabit sürümleri olan model bulunamadı.")