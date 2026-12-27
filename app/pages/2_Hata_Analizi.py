import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from app.ayar import backend, USE_MOCK

st.set_page_config(page_title="Hata Analizi", layout="wide")
st.title("Hata Analizi")
st.write("İyileştirmenin model başarısını en çok düşürdüğü ve en çok artırdığı örnekler. "
         "F1, görüntü bazında ölçülür.")

if USE_MOCK:
    st.warning("Şu an SAHTE veri gösteriliyor (mock). Görüntüler ve sayılar gerçek değil.")


@st.cache_data
def ornekleri_yukle(veri_seti, k):
    return backend.failure_cases(veri_seti, k)


def kart(o):
    fark = o["f1_sonra"] - o["f1_once"]
    with st.container(border=True):
        a, b = st.columns(2)
        a.image(o["orijinal"][:, :, ::-1], caption="Orijinal")
        b.image(o["iyilestirilmis"][:, :, ::-1], caption=f"İşlenmiş ({o['yontem']})")
        st.markdown(f"**F1: {o['f1_once']:.2f} → {o['f1_sonra']:.2f}** ({fark:+.2f})")
        if o.get("kategori"):
            st.markdown(f"Hata kategorisi: **{o['kategori']}**")
        st.caption(o["aciklama"])


def galeri(liste):
    for i in range(0, len(liste), 2):
        for sutun, o in zip(st.columns(2), liste[i:i + 2]):
            with sutun:
                kart(o)


c1, c2 = st.columns(2)
veri_seti = c1.selectbox("Veri seti", ["LLVIP", "ExDark"],
                         help="Hangi test kümesindeki örnekler gösterilsin.")
k = c2.slider("Örnek sayısı", 4, 24, 12, 4,
              help="F1 farkı en büyük kaç örnek getirilsin.")

ornekler = ornekleri_yukle(veri_seti, k)
if not ornekler:
    st.info("Bu veri seti için henüz örnek yok.")
    st.stop()

yontemler = sorted({o["yontem"] for o in ornekler})
secili = st.multiselect("Yöntem", yontemler, default=yontemler,
                        help="Sadece seçilen iyileştirme yöntemlerinin örneklerini göster.")
ornekler = [o for o in ornekler if o["yontem"] in secili]

zarar = sorted([o for o in ornekler if o["f1_sonra"] < o["f1_once"]],
               key=lambda o: o["f1_sonra"] - o["f1_once"])
iyilesen = sorted([o for o in ornekler if o["f1_sonra"] > o["f1_once"]],
                  key=lambda o: o["f1_once"] - o["f1_sonra"])

sek_zarar, sek_iyi, sek_kat = st.tabs(
    [f"Zarar gören ({len(zarar)})", f"İyileşen ({len(iyilesen)})", "Kategori × yöntem"])

with sek_zarar:
    if zarar:
        galeri(zarar)
    else:
        st.info("Seçili filtrelerde zarar gören örnek yok.")

with sek_iyi:
    if iyilesen:
        galeri(iyilesen)
    else:
        st.info("Seçili filtrelerde iyileşen örnek yok. Backend'in örnek listesi "
                "iyileşenleri içermiyorsa bu sekme boş kalır.")

with sek_kat:
    kategorili = [o for o in zarar if o.get("kategori")]
    if not kategorili:
        st.info("Hata kategorileri henüz yok. Gerçek hata analizi sonuçları geldiğinde "
                "burada kategori × yöntem tablosu görünecek.")
    else:
        df = pd.DataFrame([{"kategori": o["kategori"], "yöntem": o["yontem"]} for o in kategorili])
        tablo = pd.crosstab(df["kategori"], df["yöntem"])
        en_cok = max(int(tablo.to_numpy().max()), 1)

        def isi(v):
            return f"background-color: rgba(214,69,69,{0.15 + 0.7 * v / en_cok:.2f})" if v > 0 else ""

        st.write("Zarar gören örneklerde hata kategorisi sayıları (koyu kırmızı = daha çok).")
        st.dataframe(tablo.style.map(isi), width="stretch")