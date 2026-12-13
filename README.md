# Kör Nokta

Düşük ışık ve zorlayıcı koşullarda görüntü iyileştirme yöntemlerinin (Gamma, CLAHE, Denoising ve otomatik karar veren AUTO sistemi) YOLOv8 nesne tespiti ve YOLOv8-seg instance segmentation başarımına etkisinin incelenmesi.

Ekip: Elif Su Aslan (arka plan), Sudenaz Akdaş (arayüz)

## Klasör yapısı

- `kornokta/data` – Modül 1: veri hazırlama, karartma, sürüm üretimi
- `kornokta/enhance` – Modül 2: iyileştirme yöntemleri ve AUTO
- `kornokta/models` – Modül 3: eğitim ve çıkarım
- `kornokta/evaluation` – Modül 4: metrikler ve analiz
- `app/` – Streamlit arayüzü (`backend.py` arayüzün çağırdığı tek dosya)
- `experiments/` – tüm deneyleri çalıştıran `run_all.py` ve sonuç CSV'leri
- `configs/` – data yaml dosyaları, eşikler, bölme listeleri

## Kurulum

```
pip install -r requirements.txt
```

Arayüzü çalıştırmak için (depo kök klasöründe):

```
streamlit run app/app.py
```

Veri setleri ve model ağırlıkları Google Drive'da `KorNokta/` klasöründedir, depoya konmaz.
