# KÖR NOKTA — Elif Su Aslan Sıkıştırılmış Çalışma Planı (1–9 Aralık 2026)

> Teslim: **9 Aralık Çarşamba**. Orijinal takvimdeki Elif'e ait 23 Kasım–8 Aralık KÖR NOKTA
> görevleri 7 güne sıkıştırıldı. Kod bitiş tarihi **5 Aralık** (orijinal kural: "2 Aralık kod
> bitişi esnetilmez" → gecikme nedeniyle en geç 5 Aralık'a çekildi).

## Elif'in sorumlulukları (iş planından)
1. LLVIP ve ExDark veri hazırlığı (alt küme seçimi + anotasyon doğrulama)
2. OpenCV görüntü iyileştirme modülü (Gamma, CLAHE, Denoising)
3. YOLOv8 nesne tespiti deneyleri (orijinal ve iyileştirilmiş görüntüler)
4. mAP50-95 / Precision / Recall sonuçlarının CSV'ye dökülmesi, LLVIP ve ExDark çapraz karşılaştırma
5. Başarısız (fail) örneklerin seçilmesi: iyileştirmenin tespiti düşürdüğü durumlar
6. Kodun temizlenmesi, fonksiyonların **arayüze (YOLO arayüzü, Streamlit)** hazır hale getirilmesi
7. Final raporunda: Yöntem, Veri Setleri, Nesne Tespiti bulguları + bütünleştirme
8. Son teslim paketi kontrolü

> Hoca YOLO tabanlı bir arayüz istedi. İş planında Streamlit arayüzü Sudenaz'da, arayüze hazır
> fonksiyonlar Elif'te. Bizim yazacağımız `src/` fonksiyonları arayüzün çekirdeğini oluşturur;
> arayüzü birlikte bitirmek için 5 Aralık'ta Sudenaz ile koordinasyon yapılmalı.

## Klasör düzeni
```
OneDrive\Kor_Nokta\Kor_nokta\        <- KOD (küçük, yedekli)
  config.py                           yol ayarları
  src\enhancement.py                  Gamma / CLAHE / Denoise
  src\datasets.py                     LLVIP/ExDark okuma + YOLO formatına çevirme   (Gün 2)
  src\detection.py                    YOLOv8 çıkarım + değerlendirme              (Gün 3)
  src\quality.py                      referanssız görüntü kalite ölçütleri        (Gün 4)
  scripts\                            sırayla çalıştırılan adımlar (01_, 02_, ...)
  app.py                              Streamlit YOLO arayüzü                       (Gün 5)
  GELISTIRME_RAPORU.md                geliştirme günlüğü (teslimde sunulacak)

D:\KorNokta_work\                     <- BÜYÜK DOSYALAR (OneDrive dışı)
  .venv\                              Python sanal ortamı
  data\raw\                           indirilen orijinal veri setleri
  data\processed\{llvip,exdark}\{original,gamma,clahe,denoise,denoise_clahe}\images|labels
  runs\                               YOLO çıktıları
  results\                            CSV tabloları, grafikler, fail örnekleri
```

## Günlük plan

| Gün | Tarih | İş | Çıktı |
|---|---|---|---|
| 1 | 1 Ara Sal | Ortam kurulumu, veri seti indirmeleri, **iyileştirme modülü** | `src/enhancement.py`, örnek karşılaştırma görseli |
| 2 | 2 Ara Çar | LLVIP ve ExDark **alt küme seçimi**, YOLO formatına çevirme, anotasyon doğrulama görselleri, 5 varyantın üretilmesi | `data/processed/...`, `subset_*.csv` |
| 3 | 3 Ara Per | YOLOv8 tespit deneyleri (2 veri seti × 5 varyant), görüntü bazlı sonuçlar | `results/detection_metrics.csv` |
| 4 | 4 Ara Cum | Çapraz karşılaştırma, ExDark ışık türüne göre analiz, kalite–başarım grafikleri, **fail örnekleri** | grafikler + `results/fail_cases/` |
| 5 | 5 Ara Cmt | **YOLO arayüzü (Streamlit)**, kod temizliği, README çalıştırma adımları | `app.py` çalışır, **KOD BİTER** |
| 6 | 6–7 Ara | Final rapor: Yöntem, Veri Setleri, Nesne Tespiti bulguları; bütünleştirme | rapor taslağı |
| 7 | 8 Ara Sal | Son teslim paketi, sunum provası | teslim klasörü |
| — | 9 Ara Çar | **TESLİM VE SUNUM** | |

## Deney tasarımı (özet; detaylar GELISTIRME_RAPORU.md'de)
- **Model:** Önceden eğitilmiş `yolov8s.pt` (COCO, 80 sınıf). Eğitim yapılmaz, çünkü amaç iyileştirmenin
  *hazır modele* etkisini ölçmek ve GPU yok. Tüm varyantlarda aynı model, aynı `imgsz=640`, `conf=0.001` (mAP için), `iou=0.6` kullanılır.
- **İyileştirme varyantları (5):** `original`, `gamma` (γ=0.5), `clahe` (clip=2.0, 8×8, LAB-L kanalı),
  `denoise` (Non-Local Means), `denoise_clahe` (önce gürültü azaltma, sonra CLAHE).
- **Sınıf eşleme:** LLVIP `person` → COCO `person (0)`; ExDark'ın 12 sınıfı → COCO'daki karşılıkları
  (People→person, Motorbike→motorcycle, Table→dining table ...). Etiketler COCO indeksleriyle yazılır,
  böylece hazır model doğrudan değerlendirilebilir.
- **Metrikler:** mAP50, mAP50-95, Precision, Recall (Ultralytics `val`). Görüntü bazlı fail analizi için
  görüntü başına TP/FP/FN sayıları (IoU≥0.5).
- **PSNR/SSIM:** LLVIP/ExDark'ta "temiz referans görüntü" olmadığından hesaplanamaz (COCO'da Sudenaz yapıyor).
  Bunun yerine **referanssız** ölçütler: ortalama parlaklık, RMS kontrast, entropi, gürültü tahmini.
