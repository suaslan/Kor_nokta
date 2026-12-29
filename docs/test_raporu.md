# Arayüz Uçtan Uca Test Raporu (S5.3)

Test tarihi: 2026-12-29
Tester: Sudenaz
Mod: gerçek (`MOD = "gercek"`)
Çalıştırma: `py -m streamlit run app/app.py`

## Nasıl doldurulur

- **Sonuç** sütununa yalnızca **Geçti**, **Kaldı** ya da **Belirsiz** yazılır. Emin olunmayan senaryo "Belirsiz" olur, Geçti varsayılmaz.
- **Not** sütununa gözlem yazılır: ne görüldü, ne beklenirdi, hangi adımda sorun çıktı.
- **Ekran görüntüsü** sütunundaki dosya `docs/ekran_goruntuleri/` klasörüne kaydedilir.
- Kalan senaryolar için GitHub Issue açılır. Hata bulunsa bile uygulama kodu bu dosyadan düzeltilmez, sadece rapora yazılır.

## Senaryolar

| # | Senaryo | Adımlar | Beklenen sonuç | Sonuç | Not | Ekran görüntüsü |
|---|---|---|---|---|---|---|
| 1 | Otomatik mod, karanlık LLVIP | Örnek LLVIP görüntüsü seç, Mod: Otomatik | Not panelinde 3 adım var. Gamma uygulandı (parlaklık 80'in altında). Parlaklık kartı artıyor. Model sonucu geliyor. | Geçti | `190002.jpg` seçildi. Not panelinde 3 adım var: Gürültü azaltma ⚪, Gamma düzeltme ✅ (`g=0.54`, parlaklık `58.5 < 80`), CLAHE ⚪. Parlaklık kartı `106.7` (`+48.2`). Model sonucu (`Hazır YOLOv8s`) 7 nesne ve tablo ile geldi. | `ekran_goruntuleri/senaryo_01.png` |
| 2 | Otomatik mod, aydınlık görüntü | Normal aydınlıkta (gündüz, aşırı pozlanmamış) bir fotoğraf yükle, Mod: Otomatik | Üç işlem de "uygulanmadı", görüntü değişmiyor. Not: aşırı pozlanmış ya da tamamen beyaz görüntüde CLAHE uygulanabilir, bu bilinen bir gözlem ve bu senaryoda aranmaz. | Geçti | `bus.jpg` (gündüz fotoğrafı) yüklendi. Parlaklık `122.1 / 255`, kontrast `69.4`, gürültü `0.0147`. Üç adım da "uygulanmadı ⚪", tüm kart farkları `0.0`, görüntü değişmedi. | `ekran_goruntuleri/senaryo_02.png` |
| 3 | Manuel, tek yöntem | Mod: Manuel, yalnızca Gamma, g = 0,4 | Sadece Gamma ✅, diğerleri ⚪. Kaydırıcıyı değiştirince görüntü değişiyor. | Geçti | `190002.jpg` üzerinde sadece Gamma ✅ (`g=0.4`), diğerleri ⚪. `g=0.40` iken Parlaklık `131.8` (`+73.3`); `g=0.80` yapıldığında Parlaklık `74.1` (`+15.6`) oldu ve görüntü değişti. | `ekran_goruntuleri/senaryo_03.png` |
| 4 | Manuel, üç yöntem | Mod: Manuel, üç kutucuğu da işaretle | Notlarda sıra: gürültü azaltma, Gamma, CLAHE. Üçü de ✅. | Geçti | `190002.jpg` üzerinde üç kutucuk da işaretlendi. Not sırası doğru: `1. Gürültü azaltma ✅` (`h=8`), `2. Gamma düzeltme ✅` (`g=0.4`), `3. CLAHE ✅` (`clip=2.0, tile=8`). | `ekran_goruntuleri/senaryo_04.png` |
| 5 | Her model | Görev: Tespit. Model listesindeki her modeli tek tek seç | Her modelde hata yok. Sonuç görüntüsü ve tablo geliyor. "Model sonucu (...)" satırı doğru model adını gösteriyor. | Geçti | 4 tespit modeli (`Hazır YOLOv8s`, `LLVIP eğitimli`, `ExDark eğitimli`, `LLVIP-AUTO eğitimli`) `190002.jpg` ile tek tek denendi. Hata yok, her birinde sonuç görüntüsü, tablo ve doğru `Model sonucu (...)` satırı geldi. | `ekran_goruntuleri/senaryo_05.png` |
| 6 | Segmentasyon | Görev: Segmentasyon. Her iki segmentasyon modelini dene. Kutu ve maske anahtarlarını aç kapa. Aynı boyutta temiz bir referans yükle, sonra farklı boyutta bir referans yükle. | Maskeler yarı saydam görünüyor, anahtarlar çalışıyor. Aynı boyutta referansla PSNR ve SSIM kartları geliyor, farklı boyutta uyarı çıkıyor. | Geçti | `Hazır YOLOv8n-seg` ve `Karanlık COCO eğitimli` hatasız çalıştı; maskeler yarı saydam, kutu ve maske anahtarları görüntüyü güncelliyor. Aynı boyutta referans (`190004.jpg`, yalnızca ekran doğrulaması için) ile `PSNR (dB): 13.68 (-2.24)` ve `SSIM: 0.509 (-0.156)` kartları geldi; farklı boyutta referans (`bus.jpg`) ile boyut uyarısı çıktı ve kartlar gizlendi. | `ekran_goruntuleri/senaryo_06.png` |
| 7 | Öncesi ve sonrası | "İyileştirme etkisini göster" seçeneğini işaretle (hem Tespit hem Segmentasyon) | İki sonuç yan yana. Altında "Öncesi: ... Sonrası: ..." satırı var. | Geçti | Hem Tespit hem Segmentasyon görevinde "Orijinalde" ve "İşlenmişte" sonuçları yan yana geldi; altında ve not panelinde `İyileştirme etkisi, bulunan nesneler. Öncesi: ... Sonrası: ...` satırı göründü (Tespit: 9→7 nesne, Segmentasyon: 5→4 nesne). | `ekran_goruntuleri/senaryo_07.png` |
| 8 | İndirme düğmeleri | "Notları indir" ve "İşlenmiş görüntüyü indir" düğmelerine bas, iki dosyayı da aç | `notlar.txt` Türkçe karakterlerle okunuyor ve model sonucu satırını içeriyor. `islenmis.png` ekranda sağdaki görüntüyle aynı. | Geçti | `notlar.txt` UTF-8 Türkçe karakterlerle sorunsuz açıldı; 3 işlem adımı ve `Model sonucu (Hazır YOLOv8s): 7 nesne bulundu ...` satırını içeriyor. `islenmis.png` (1024×1280) ekranda sağdaki İşlenmiş görüntüyle aynı (ortalama piksel farkı 0.90, önizleme JPEG sıkıştırmasından). | `ekran_goruntuleri/senaryo_08.png` |
| 9 | Deney Sonuçları filtreleri | Deney Sonuçları sayfası: Veri seti (LLVIP, ExDark), karartma seviyesi (hafif, orta, agir), dört sekmenin hepsi | Hata yok. "SAHTE veri" uyarısı yok. Grafikte mAP değerleri 1'i geçmiyor. Çubuklar yan yana. Δ renkleri doğru (artış yeşil, düşüş kırmızı). | Geçti | 4 sekme ve tüm filtrelerde (LLVIP, ExDark; hafif, orta, agir) hata ve "SAHTE veri" uyarısı yok. Grafiklerde mAP ≤ 1 ve çubuklar yan yana. Negatif Δ değerleri kırmızı, pozitif artışlar (`Eğitim etkisi` sekmesinde) yeşil. Küçük not: çubuk grafik X ekseninde sürümler alfabetik (`auto..orijinal`) sıralanıyor. | `ekran_goruntuleri/senaryo_09.png` |
| 10 | Hata Analizi galerisi | Hata Analizi sayfası: veri seti, örnek sayısı, yöntem filtresi. "Zarar gören", "İyileşen" ve "Kategori × yöntem" sekmeleri. | Kartlarda orijinal, işlenmiş, F1 öncesi ve sonrası ve açıklama var. Filtreler çalışıyor. Boş kalan sekmede açıklayıcı uyarı çıkıyor. | Geçti | LLVIP ve ExDark için kartlarda Orijinal, İşlenmiş, `F1: 1.00 → 0.00 (-1.00)` ve açıklama görünüyor. Örnek sayısı (12→4) ve Yöntem filtresi çalışıyor; filtre boşaltılınca ve boş kalan `İyileşen (0)` ile `Kategori × yöntem` sekmelerinde açıklayıcı uyarı mesajları çıkıyor. | `ekran_goruntuleri/senaryo_10.png` |

## Özet

Geçen: 10 / 10
Kalan: 0
Belirsiz: 0
Açılan GitHub Issue'lar: Yok (kalan senaryo yok)

## Genel gözlemler

- Tüm 10 senaryo gerçek modda (`MOD = "gercek"`) hatasız ve tutarlı çalıştı; hiçbir ekranda Python/Streamlit istisnası veya "SAHTE veri" uyarısı görülmedi.
- Deney Sonuçları sayfasındaki `st.bar_chart` X ekseninde sürüm adları (`auto, clahe, combo, denoise, gamma, orijinal`) alfabetik sıralanıyor; tablodaki sırayı (`orijinal, gamma, clahe, denoise, combo, auto`) takip etmiyor (işlevsel hata değil, görsel gözlem).
- Hata Analizi sayfasında mevcut gerçek veride iyileşen örnek ve hata kategorisi bulunmadığından `İyileşen (0)` ve `Kategori × yöntem` sekmeleri açıklayıcı bilgi mesajıyla boş görünüyor.
- Senaryo 6'da temiz referans çifti bulunmadığından aynı boyutta başka bir LLVIP örneği (`190004.jpg`) ile PSNR/SSIM ekran davranışı doğrulandı.
