import sys
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.ayar import backend

st.set_page_config(page_title="Kör Nokta", layout="wide")
st.title("Kör Nokta")

# --- Kenar çubuğu ---
with st.sidebar:
    st.header("Ayarlar")
    mod = st.radio("Mod", ["Otomatik", "Manuel"])

    # Manuel modda yöntem kutucukları ve kaydırıcılar
    yontemler, params = [], {}
    if mod == "Manuel":
        st.subheader("Yöntemler")
        if st.checkbox("Gürültü azaltma"):
            yontemler.append("denoise")
            params["denoise"] = {"h": st.slider("h (güç)", 3, 15, 8)}
        if st.checkbox("Gamma düzeltme"):
            yontemler.append("gamma")
            params["gamma"] = {"g": st.slider("g (küçüldükçe parlar)", 0.3, 1.0, 0.6, 0.05)}
        if st.checkbox("CLAHE"):
            yontemler.append("clahe")
            params["clahe"] = {"clip": st.slider("clip", 1.0, 4.0, 2.0, 0.5),
                               "tile": st.select_slider("tile", options=[4, 8, 16], value=8)}

    st.divider()
    gorev = st.radio("Görev", ["Tespit", "Segmentasyon"])
    modeller = backend.list_models()
    anahtar = "detection" if gorev == "Tespit" else "segmentation"
    model = st.selectbox("Model", modeller[anahtar])
    conf = st.slider("Güven eşiği", 0.1, 0.9, 0.25, 0.05)

    st.divider()
    yuklenen = st.file_uploader("Fotoğraf yükle", type=["jpg", "jpeg", "png"])
    ornekler = sorted((ROOT / "app" / "samples").glob("*.jpg"))
    ornek = st.selectbox("veya örnek seç", [None] + ornekler,
                         format_func=lambda p: "—" if p is None else p.name)

# --- Görüntüyü oku (BGR) ---
img = None
if yuklenen is not None:
    veri = np.frombuffer(yuklenen.getvalue(), np.uint8)
    img = cv2.imdecode(veri, cv2.IMREAD_COLOR)
    if img is None:
        st.error("Bu dosya görüntü olarak okunamadı. Başka bir JPG/PNG dene.")
        st.stop()
elif ornek is not None:
    img = cv2.imread(str(ornek))

if img is None:
    st.info("Soldan bir fotoğraf yükle veya örnek seç.")
    st.stop()

# --- İyileştirme ---
if mod == "Manuel" and not yontemler:
    st.info("Manuel modda soldan en az bir yöntem seç.")

mod_kodu = "auto" if mod == "Otomatik" else "manual"
islenmis, notlar = backend.enhance(img, mode=mod_kodu, methods=yontemler, params=params)

# --- Yan yana gösterim ---
sol, sag = st.columns(2)
sol.subheader("Orijinal")
sol.image(img[:, :, ::-1])
sag.subheader("İşlenmiş")
sag.image(islenmis[:, :, ::-1])

# --- Ölçüm kartları (işlenmiş değer, orijinale göre fark) ---
once = backend.analyze(img)
sonra = backend.analyze(islenmis)
k1, k2, k3 = st.columns(3)
k1.metric("Parlaklık", sonra["parlaklik"], round(sonra["parlaklik"] - once["parlaklik"], 1))
k2.metric("Kontrast", sonra["kontrast"], round(sonra["kontrast"] - once["kontrast"], 1))
k3.metric("Gürültü", sonra["gurultu"], round(sonra["gurultu"] - once["gurultu"], 4),
          delta_color="inverse")   # gürültü azalırsa yeşil

# --- Uygulanan işlemler paneli ---
st.subheader(f"Uygulanan işlemler ({mod} mod)")
ozet = (f"Görüntü ölçümleri: parlaklık {once['parlaklik']} / 255, "
        f"kontrast {once['kontrast']}, gürültü {once['gurultu']}")
st.caption(ozet)

satirlar = [f"Uygulanan işlemler ({mod} mod)", ozet, ""]
for n in notlar:
    isaret = "✅" if n["uygulandi"] else "⚪"
    durum = "uygulandı" if n["uygulandi"] else "uygulanmadı"
    st.markdown(f"**{n['sira']}. {n['islem']} {durum}** {isaret}  \n"
                f"Parametre: {n['parametre']} · Neden: {n['neden']}")
    for olcu, deger in n["once"].items():
        st.caption(f"{olcu}: {deger} → {n['sonra'][olcu]}")
    satirlar.append(f"{n['sira']}. {n['islem']} {durum} ({n['parametre']}). "
                    f"Neden: {n['neden']}.")

# --- İndirme düğmeleri ---
d1, d2 = st.columns(2)
d1.download_button("Notları indir (.txt)", "\n".join(satirlar).encode("utf-8"),
                   file_name="notlar.txt", mime="text/plain")
ok, png = cv2.imencode(".png", islenmis)
d2.download_button("İşlenmiş görüntüyü indir (.png)", png.tobytes(),
                   file_name="islenmis.png", mime="image/png")