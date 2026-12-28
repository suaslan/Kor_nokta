import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.ayar import backend

st.set_page_config(page_title="Kör Nokta", layout="wide")
st.title("Kör Nokta")

RENKLER = [(255, 0, 255), (0, 200, 255), (255, 160, 0), (0, 220, 120), (60, 60, 255), (255, 255, 0)]
MAKS_KENAR = 1920   # bundan büyük görüntüler bu boyuta küçültülür (hız için)


def kucult(goruntu):
    """En uzun kenarı MAKS_KENAR'a indirir. (görüntü, küçültüldü_mü) döndürür."""
    h, w = goruntu.shape[:2]
    en_buyuk = max(h, w)
    if en_buyuk <= MAKS_KENAR:
        return goruntu, False
    olcek = MAKS_KENAR / en_buyuk
    yeni = cv2.resize(goruntu, (max(1, round(w * olcek)), max(1, round(h * olcek))),
                      interpolation=cv2.INTER_AREA)
    return yeni, True


def oku(dosya):
    """Yüklenen dosyayı OpenCV (BGR) görüntüsüne çevirir; okunamazsa None."""
    veri = np.frombuffer(dosya.getvalue(), np.uint8)
    return cv2.imdecode(veri, cv2.IMREAD_COLOR)


# --- Kenar çubuğu ---
with st.sidebar:
    st.header("Ayarlar")
    mod = st.radio("Mod", ["Otomatik", "Manuel"],
                   help="Otomatik: sistem görüntüyü ölçüp hangi iyileştirmenin uygulanacağına "
                        "kendisi karar verir. Manuel: yöntemleri sen seçersin.")

    # Manuel modda yöntem kutucukları ve kaydırıcılar
    yontemler, params = [], {}
    if mod == "Manuel":
        st.subheader("Yöntemler")
        if st.checkbox("Gürültü azaltma", help="Görüntüdeki karıncalanmayı temizler."):
            yontemler.append("denoise")
            params["denoise"] = {"h": st.slider("h (güç)", 3, 15, 8,
                                                help="Büyüdükçe gürültü daha çok temizlenir, detay kaybı artar.")}
        if st.checkbox("Gamma düzeltme", help="Karanlık bölgeleri açar."):
            yontemler.append("gamma")
            params["gamma"] = {"g": st.slider("g (küçüldükçe parlar)", 0.3, 1.0, 0.6, 0.05,
                                              help="1.0 değişiklik yapmaz. Küçüldükçe görüntü parlar.")}
        if st.checkbox("CLAHE", help="Yerel kontrastı artırır."):
            yontemler.append("clahe")
            params["clahe"] = {"clip": st.slider("clip", 1.0, 4.0, 2.0, 0.5,
                                                 help="Kontrast sınırı. Büyüdükçe kontrast artar, gürültü de artabilir."),
                               "tile": st.select_slider("tile", options=[4, 8, 16], value=8,
                                                        help="Görüntünün kaç parçaya bölünüp ayrı ayrı işleneceği.")}

    st.divider()
    gorev = st.radio("Görev", ["Tespit", "Segmentasyon"],
                     help="Tespit: nesnelerin etrafına kutu çizer. Segmentasyon: nesnelerin şeklini maskeler.")
    modeller = backend.list_models()
    anahtar = "detection" if gorev == "Tespit" else "segmentation"
    model = st.selectbox("Model", modeller[anahtar],
                         help="Hazır model genel amaçlıdır. Eğitimli modeller karanlık görüntülerle ince ayar yapılmıştır.")
    conf = st.slider("Güven eşiği", 0.1, 0.9, 0.25, 0.05,
                     help="Modelin bu değerin altında emin olduğu nesneler gösterilmez.")
    karsilastir = st.checkbox("İyileştirme etkisini göster",
                              help="Model hem orijinal hem işlenmiş görüntüde çalışır, iki sonuç yan yana gösterilir.")
    kutu_goster, maske_goster = True, True
    if gorev == "Segmentasyon":
        kutu_goster = st.checkbox("Kutuları göster", value=True)
        maske_goster = st.checkbox("Maskeleri göster", value=True)
        with st.expander("Referans görüntü (isteğe bağlı)"):
            ref_yuklenen = st.file_uploader("Temiz referans", type=["jpg", "jpeg", "png"], key="ref",
                                            help="Aynı boyutta temiz bir görüntü yüklersen PSNR ve SSIM hesaplanır.")
    else:
        ref_yuklenen = None

    st.divider()
    yuklenen = st.file_uploader("Fotoğraf yükle", type=["jpg", "jpeg", "png"])
    ornekler = sorted((ROOT / "app" / "samples").glob("*.jpg"))
    ornek = st.selectbox("veya örnek seç", [None] + ornekler,
                         format_func=lambda p: "—" if p is None else p.name)

# --- Görüntüyü oku (BGR) ---
img, kucultuldu, ilk_boyut = None, False, None
with st.spinner("Görüntü okunuyor..."):
    if yuklenen is not None:
        img = oku(yuklenen)
        if img is None:
            st.error("Bu dosya görüntü olarak okunamadı. Başka bir JPG/PNG dene.")
            st.stop()
    elif ornek is not None:
        img = cv2.imread(str(ornek))
    if img is not None:
        ilk_boyut = img.shape[:2]
        img, kucultuldu = kucult(img)

if img is None:
    st.info("Soldan bir fotoğraf yükle veya örnek seç.")
    st.stop()

if kucultuldu:
    st.caption(f"Görüntü {ilk_boyut[1]}×{ilk_boyut[0]} pikseldi, hız için "
               f"{img.shape[1]}×{img.shape[0]} piksele küçültüldü.")

# --- İyileştirme ---
if mod == "Manuel" and not yontemler:
    st.info("Manuel modda soldan en az bir yöntem seç.")


@st.cache_data(show_spinner="Görüntü iyileştiriliyor...")
def iyilestir(goruntu, mod_kodu, yontemler, params):
    return backend.enhance(goruntu, mode=mod_kodu, methods=list(yontemler), params=params)


mod_kodu = "auto" if mod == "Otomatik" else "manual"
islenmis, notlar = iyilestir(img, mod_kodu, tuple(yontemler), params)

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


# --- Model sonucu ---
@st.cache_data(show_spinner="Model çalışıyor...")
def model_calistir(gorev, model, conf, goruntu):
    fonk = backend.detect if gorev == "Tespit" else backend.segment
    return fonk(goruntu, model, conf)


def sayim(nesneler):
    """[{'sinif': 'person'}, ...] -> '2 person, 1 car'"""
    if not nesneler:
        return "yok"
    return ", ".join(f"{n} {s}" for s, n in Counter(o["sinif"] for o in nesneler).most_common())


def segmentasyon_ciz(goruntu, nesneler):
    cikis = goruntu.copy()
    if maske_goster:
        for i, o in enumerate(nesneler):
            m = o.get("maske")
            if m is not None:
                renk = np.array(RENKLER[i % len(RENKLER)], np.float32)
                cikis[m] = (0.5 * cikis[m] + 0.5 * renk).astype(np.uint8)
    if kutu_goster:
        for i, o in enumerate(nesneler):
            x1, y1, x2, y2 = o["kutu"]
            renk = RENKLER[i % len(RENKLER)]
            cv2.rectangle(cikis, (x1, y1), (x2, y2), renk, 2)
            cv2.putText(cikis, f"{o['sinif']} {o['guven']:.2f}", (x1, max(y1 - 5, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, renk, 1)
    return cikis


def sonuc_goster(res, goruntu):
    gorsel = segmentasyon_ciz(goruntu, res["nesneler"]) if gorev == "Segmentasyon" else res["gorsel"]
    st.image(gorsel[:, :, ::-1])
    st.caption(res["ozet"])
    if res["nesneler"]:
        st.dataframe(pd.DataFrame([{"Sınıf": o["sinif"], "Güven": o["guven"]} for o in res["nesneler"]]),
                     hide_index=True, width="stretch")
    else:
        st.caption("Hiç nesne bulunamadı.")


st.subheader(f"Model sonucu: {gorev} ({model})")
karsilastirma = None
if karsilastir:
    on_res = model_calistir(gorev, model, conf, img)
    son_res = model_calistir(gorev, model, conf, islenmis)
    ks, kd = st.columns(2)
    with ks:
        st.markdown("**Orijinalde**")
        sonuc_goster(on_res, img)
    with kd:
        st.markdown("**İşlenmişte**")
        sonuc_goster(son_res, islenmis)
    karsilastirma = (f"İyileştirme etkisi, bulunan nesneler. Öncesi: {sayim(on_res['nesneler'])}. "
                     f"Sonrası: {sayim(son_res['nesneler'])}.")
    st.info(karsilastirma)
else:
    son_res = model_calistir(gorev, model, conf, islenmis)
    sonuc_goster(son_res, islenmis)

# --- Segmentasyonda PSNR / SSIM (referans varsa) ---
if gorev == "Segmentasyon" and ref_yuklenen is not None:
    ref = oku(ref_yuklenen)
    if ref is None:
        st.error("Referans dosyası görüntü olarak okunamadı.")
    else:
        ref, _ = kucult(ref)
        q_once, q_sonra = backend.quality(ref, img), backend.quality(ref, islenmis)
        if q_once is None or q_sonra is None:
            st.info("Referans görüntünün boyutu fotoğrafla aynı olmalı. PSNR ve SSIM hesaplanamadı.")
        else:
            q1, q2 = st.columns(2)
            q1.metric("PSNR (dB)", q_sonra["psnr"], round(q_sonra["psnr"] - q_once["psnr"], 2),
                      help="Yüksek olması temiz görüntüye daha yakın demektir. Fark, orijinale göre değişimdir.")
            q2.metric("SSIM", q_sonra["ssim"], round(q_sonra["ssim"] - q_once["ssim"], 3),
                      help="1'e yaklaştıkça yapı olarak temiz görüntüye benzer.")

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

# Not panelinin en alt satırı: model sonucu
model_satiri = f"Model sonucu ({model}): {son_res['ozet']}"
st.markdown(f"**{model_satiri}**")
satirlar.append(model_satiri)
if karsilastirma:
    st.markdown(f"**{karsilastirma}**")
    satirlar.append(karsilastirma)

# --- İndirme düğmeleri ---
d1, d2 = st.columns(2)
d1.download_button("Notları indir (.txt)", "\n".join(satirlar).encode("utf-8"),
                   file_name="notlar.txt", mime="text/plain")
ok, png = cv2.imencode(".png", islenmis)
d2.download_button("İşlenmiş görüntüyü indir (.png)", png.tobytes(),
                   file_name="islenmis.png", mime="image/png")