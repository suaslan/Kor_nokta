# KÖR NOKTA — Geliştirme Süreci Raporu (Elif Su Aslan)

> Bu belge geliştirme süreci boyunca yapılan işleri, alınan teknik kararları ve gerekçelerini
> kronolojik olarak kaydeder. Proje tesliminde sunulmak üzere hazırlanmıştır.
> Sorumluluk alanı: LLVIP/ExDark veri hazırlığı, OpenCV görüntü iyileştirme modülü,
> YOLOv8 nesne tespiti deneyleri, tespit metrikleri ve hata analizi, arayüze hazır kod tabanı.

---

## Gün 1 — 1 Aralık 2026: Ortam, Mimari ve İyileştirme Modülü

### 1.1 Donanım ve ortam analizi
| Bileşen | Durum | Sonuç / Karar |
|---|---|---|
| İşlemci | Intel i9-13900H, 16 GB RAM | Hazır modelle CPU çıkarımı için yeterli |
| GPU | NVIDIA GPU yok | Model **eğitimi yapılmayacak**; önceden eğitilmiş YOLOv8 ağırlıkları ile çıkarım ve değerlendirme yapılacak. Bu durum zaten araştırma sorusuyla uyumlu: amaç iyileştirmenin *hazır* modele etkisini ölçmek. |
| Disk | C: 10 GB boş, D: 728 GB boş | Veri setleri, sanal ortam ve sonuçlar `D:\KorNokta_work` altında tutulur |
| Kod konumu | OneDrive klasörü | Kod OneDrive'da (yedekli), büyük veri OneDrive dışında (senkronizasyon yükünü önlemek için) |
| Python | 3.12 | Ultralytics, PyTorch ve OpenCV ile uyumlu |

### 1.2 Proje mimarisi
Ön raporda (Bölüm 5.6) tanımlanan 4 modül / 7 adımlık akış şu kod yapısına karşılık gelir:

| Ön rapordaki adım | Kod karşılığı |
|---|---|
| 1. Çoklu veri girişi ve doğrulama | `src/datasets.py`, `scripts/02_*` |
| 2. Orijinal / bozulmuş görüntü hazırlığı | `scripts/03_*` (COCO bozulması Sudenaz'da) |
| 3. Görüntü iyileştirme modülü | `src/enhancement.py` |
| 4. Model çıkarımı | `src/detection.py` |
| 5. Metrik hesaplama | `src/detection.py`, `src/quality.py` |
| 6. Çapraz karşılaştırma ve hata analizi | `scripts/05_*`, `scripts/06_*` |
| 7. Raporlama | `results/` (CSV + grafikler) |

Tüm iyileştirme fonksiyonları `BGR uint8 görüntü alır, aynı formatta görüntü döndürür` sözleşmesine
uyar. Bu sayede aynı fonksiyonlar hem toplu deney scriptlerinde hem de YOLO arayüzünde değişiklik
yapılmadan kullanılır.

### 1.3 Görüntü iyileştirme modülü (`src/enhancement.py`)

| Varyant | Yöntem | Parametreler | Gerekçe |
|---|---|---|---|
| `original` | — | — | Referans (kontrol grubu) |
| `gamma` | Gamma düzeltme, LUT ile | γ = 0.5 | Karanlık pikselleri güçlü, parlak pikselleri az yükseltir (25→80, 200→226) |
| `clahe` | CLAHE, LAB uzayında yalnızca L kanalı | clipLimit = 2.0, 8×8 bölge | Yerel kontrast artışı; renk kanallarına dokunmadığı için renk bozulması olmaz |
| `denoise` | Non-Local Means (`fastNlMeansDenoisingColored`) | h = 7, hColor = 7, şablon 7, arama 21 | Benzer yamaları ortaladığı için kenarları Gauss filtresinden iyi korur |
| `denoise_clahe` | Önce NLM, sonra CLAHE | yukarıdakiler | CLAHE gürültüyü de büyüttüğü için önce gürültü temizlenir |

Parametreler tüm veri setlerinde **sabit** tutulur. Görüntüye göre ayarlanan parametreler
deneyleri karşılaştırılamaz hale getirirdi.

### 1.4 Deney tasarımı kararları
- **Model:** `yolov8s.pt` (COCO üzerinde önceden eğitilmiş, 80 sınıf). CPU'da hız ile doğruluk
  arasında iyi bir denge sunar.
- **Adil karşılaştırma:** 5 varyantın tamamında aynı model, aynı `imgsz=640`, aynı eşikler ve
  aynı görüntü listesi kullanılır. Tek değişken, uygulanan iyileştirme yöntemidir.
- **PSNR/SSIM sınırlılığı:** LLVIP ve ExDark gerçek düşük ışık görüntüleridir ve aynı sahnenin
  "temiz" bir referans görüntüsü yoktur. Bu nedenle bu veri setlerinde PSNR/SSIM hesaplanamaz.
  Bu metrikler, kontrollü karartma uygulanan COCO alt kümesinde ölçülür. LLVIP/ExDark için
  **referanssız** kalite ölçütleri (parlaklık, kontrast, entropi, gürültü tahmini) kullanılır.

### 1.5 Sürüm kontrolü
- Depo: `github.com/suaslan/Kor_nokta`. Ekip düzeninde her üyenin kişisel dalı var (`elif`, `sude`).
  Tamamlanan işler `main` dalına birleştirilir.
- `.gitignore` ile veri setleri, model ağırlıkları (`*.pt`), YOLO çıktıları ve sonuçlar depo dışında
  tutulur. Depoda yalnızca kod ve belgeler bulunur; deneyler kodla yeniden üretilebilir.

### 1.6 Yapılan işler
- [x] Ortam analizi ve klasör mimarisi
- [x] `config.py`, `requirements.txt`, `PLAN.md`
- [x] `src/enhancement.py`: 4 yöntem ve tek giriş noktası `enhance(img, method)`
- [x] `scripts/00_check_env.py`: ortam doğrulama
- [x] `scripts/01_demo_enhancement.py`: 5 varyantın görsel karşılaştırması
- [ ] Sanal ortam kurulumu ve doğrulama çıktısı
- [x] LLVIP indirildi ve doğrulandı (aşağıda)
- [ ] ExDark indirmesi

### 1.7 Veri setlerinin indirilmesi ve doğrulanması
**LLVIP** (`LLVIP.zip`, 3.818 MB; resmi sayfadaki kullanım şartları kabul edilerek Google Drive'dan indirildi)

| Arşivdeki klasör | Dosya | Projede kullanım |
|---|---|---|
| `LLVIP/visible/test/` | 3.463 | ✅ Alt küme bu havuzdan seçilecek |
| `LLVIP/Annotations/` | 15.488 XML | ✅ Yalnızca seçilen görüntülerin etiketleri |
| `LLVIP/visible/train/` | 12.025 | ❌ Eğitim yapılmadığından kullanılmaz |
| `LLVIP/infrared/{train,test}` | 15.488 | ❌ Termal modalite kapsam dışı (ön rapor 4.1: öncelik görünür ışık) |

- Anotasyon formatı: Pascal VOC XML, tek sınıf `person`, kutular `xmin, ymin, xmax, ymax` (piksel).
- Görüntü boyutu: 1280×1024. Test dosya adları `190001.jpg` ile başlar; train ve test aynı XML klasörünü paylaşır.
- Arşiv tamamen açılmaz; yalnızca seçilen alt küme çıkarılır (disk tasarrufu, seçimin izlenebilirliği).

**ExDark** `imageclasslist.txt` (resmi GitHub deposundan):
- 7.363 görüntü, 12 sınıf. Resmi bölünme: eğitim 3.000, doğrulama 1.800, **test 2.563**.
- Test bölümündeki sınıf başına görüntü sayısı: Bicycle 252, Boat 279, Bottle 147, Bus 127, Car 238,
  Cat 335, Chair 248, Cup 119, Dog 401, Motorbike 103, People 209, Table 105. En küçük sınıfta bile
  103 görüntü olduğu için sınıf başına 40 görüntülük dengeli örnekleme yapılabilir.
- Her görüntü için ışık türü (Low, Ambient, Object, Single, Weak, Strong, Screen, Window, Shadow,
  Twilight) ve iç/dış mekân bilgisi mevcut. Bu bilgi, ışık koşuluna göre hata analizinde kullanılacak.
