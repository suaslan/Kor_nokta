import streamlit as st

st.set_page_config(page_title="Hakkında", layout="wide")
st.title("Hakkında")

st.header("Proje")
st.write("**Kör Nokta**, karanlık ve düşük ışıklı fotoğraflarda nesne tespiti ve segmentasyonun "
         "önceden yapılan görüntü iyileştirmesinden nasıl etkilendiğini ölçer. Kullanıcı bir "
         "fotoğraf yükler, sistem hangi iyileştirmenin neden uygulandığını adım adım açıklar.")

st.header("Araştırma sorusu")
st.write("Karanlık görüntüleri model çalışmadan önce iyileştirmek, tespit ve segmentasyon "
         "başarısını artırıyor mu? Görsel kalitedeki artış (PSNR, SSIM) model başarısındaki "
         "artışı öngörüyor mu?")

st.header("Veri setleri")
st.markdown(
    "- **LLVIP:** gece sokak sahneleri, yaya tespiti.\n"
    "- **ExDark:** çok sınıflı, farklı düşük ışık koşulları.\n"
    "- **Karartılmış COCO:** üç karartma seviyesiyle (hafif, orta, ağır) yapay olarak "
    "karartılmış görüntüler, segmentasyon için.")

st.header("İyileştirme yöntemleri")
st.markdown(
    "Yöntemler her zaman şu sırayla uygulanır: gürültü azaltma, Gamma, CLAHE.\n\n"
    "- **Gürültü azaltma (Denoising):** görüntüdeki karıncalanmayı temizler. Aydınlatma "
    "gürültüyü de büyüttüğü için ilk adımdır.\n"
    "- **Gamma düzeltme:** karanlık bölgeleri açar. Gamma değeri küçüldükçe görüntü parlar.\n"
    "- **CLAHE:** yerel kontrastı artırır. Yerel kontrastı yükselttiği için son adımdır.\n"
    "- **AUTO:** görüntünün gürültüsünü, parlaklığını ve kontrastını ölçer, yukarıdaki "
    "adımlardan hangilerinin uygulanacağına eşiklere bakarak kendisi karar verir.")

st.header("Modeller")
st.markdown(
    "Hazır YOLOv8 modelleriyle birlikte, bu veri setlerinde ince ayar yapılmış modeller de "
    "karşılaştırılır: LLVIP ve ExDark için tespit, karartılmış COCO için segmentasyon.")

