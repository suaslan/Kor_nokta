# KÖR NOKTA
Proje Ön Raporu

Çeşitlendirilmiş Zorlayıcı ve Düşük Işık Koşulları Altında Görüntü İyileştirme Yöntemlerinin Nesne Tespiti ve Piksel Tabanlı Kontur (Instance Segmentation) Performansına Etkisinin ve Güvenilirliğinin İncelenmesi
- Ders: Sayısal Görüntü İşleme
- Hedef Uygulama Alanı: Askerî Gözetim, Sınır Güvenliği, Kritik Tesis Koruma ve Gelişmiş Hedef Analizi (Savunma Sanayii)
- Geliştirme Ortamı: Python 3.10+ (PyTorch, OpenCV, Ultralytics YOLOv8 / YOLOv8-seg, scikit-image, Albumentations)
- Kullanılacak Veri Setleri: LLVIP, Exclusively Dark (ExDark), COCO Instance Segmentation ve Alternatif Çevresel Bozulma Veri Setleri
- Proje Ekibi: Elif Su ASLAN-Sudenaz AKDAŞ
ÖZET
Dijital görüntülerde yetersiz aydınlatma, düşük kontrast, karanlık, sis ve sensör kaynaklı gürültü gibi etkenler, görüntü içerisindeki nesnelerin belirginliğini azaltarak bilgisayarlı görü sistemlerinin performansını olumsuz etkileyebilmektedir. Kör Nokta projesi, özellikle askerî gözetim ve güvenlik sistemlerinde düşük ışık ve zorlayıcı çevre koşulları kaynaklı görüntü kalite kayıplarının insan, hayvan veya nesne tespit ile segmentasyon performansına etkisini incelemeyi amaçlamaktadır. Klasik nesne tespit yöntemlerinde kullanılan yüzeysel dikdörtgen kutular (bounding box), karmaşık ve zorlayıcı koşullarda arka plan piksellerini de içeri alarak hedef hatlarının kaybolmasına neden olmaktadır. Görüntü iyileştirme yöntemleri bu sorunları azaltmak amacıyla kullanılmasına rağmen, uygulanan işlemlerin nesne tespit ve segmentasyon başarımına etkisi her durumda olumlu olmayabilir.

Bu çalışmada, tek bir veri setine bağlı kalmaksızın farklı zorluk derecelerine ve anotasyon yapılarına sahip çoklu veri setleri (LLVIP, ExDark ve COCO Instance Segmentation) kullanılacaktır. Çalışmada Gamma düzeltme, CLAHE ve gürültü azaltma (Denoising) gibi yöntemler değerlendirilecek; orijinal ve iyileştirilmiş görüntüler aynı değerlendirme koşulları altında karşılaştırılacaktır. Gerçek düşük ışık görüntülerinde nesne tespit performansının incelenmesi amacıyla LLVIP (düşük ışık / termal-RGB eşleşmeli) ve ExDark (geniş tabanlı karanlık/loş ortam) veri setleri kullanılırken; piksel tabanlı segmentasyon deneyleri uygun maske anotasyonlarına sahip COCO veri setinin ilgili bir alt kümesi ve kontrollü bozulma senaryoları üzerinde yürütülecektir.

Projenin temel yeniliği; görüntü iyileştirme algoritmalarının hem nesne tespit başarımına hem de piksel bazlı kontur/maske çıkarımı (Instance Segmentation) üzerindeki gerçek etkisini ölçmek ve "Görsel iyileştirme her zaman tespit ve segmentasyon başarısını artırır mı?" araştırma sorusuna sayısal sonuçlar ve görsel analizlerle desteklenmiş ampirik bir yanıt aramaktır.
1. GİRİŞ
Sayısal görüntü işleme, dijital görüntülerin belirli algoritmalar aracılığıyla analiz edilmesini, dönüştürülmesini ve iyileştirilmesini sağlayan bir alandır. Görüntülerin elde edildiği çevresel

koşullar, görüntü kalitesini ve bu görüntüler üzerinde gerçekleştirilen otomatik analizlerin başarısını doğrudan etkileyebilir. Özellikle düşük ışık koşullarında ve zorlayıcı sahalarda elde edilen görüntülerde parlaklık ve kontrast yetersizliği, gürültü artışı ve ayrıntı kaybı görülebilmektedir. Bu durum, nesne sınırlarının belirlenmesini ve hedeflerin arka plandan ayrılmasını zorlaştırabilir.

Görüntü iyileştirme yöntemleri, görüntülerin belirli özelliklerini düzenleyerek bu sorunları azaltmayı amaçlar. Ancak bir görüntünün insan gözüne daha net veya daha aydınlık görünmesi, bilgisayarlı görü modelinin aynı görüntüde daha başarılı olacağı anlamına gelmez. Bazı işlemler ayrıntıları belirginleştirirken gürültüyü de artırabilir veya yapay kenarlar oluşturabilir. Bu nedenle görüntü iyileştirme yöntemlerinin yalnızca görsel sonuçlarına göre değil, görüntüler üzerinde çalışan nesne tespit ve segmentasyon algoritmalarının performansına göre de değerlendirilmesi kritik önem taşımaktadır.
2. PROJENİN AMACI VE PROBLEM TANIMI
2.1. Problem Tanımı
Askerî gözetim, sınır güvenliği ve kritik tesis koruma sistemlerinde gece izleme veya zorlayıcı hava/çevre koşulları en büyük engellerden biridir. Düşük ışıklı görüntülerde nesnelerin görünürlüğünün azalması, tespit sistemlerinin yanlış veya eksik sonuçlar üretmesine neden olabilir. Standart bilgisayarlı görü sistemleri genellikle temiz ve aydınlık ortamlarda eğitilmiş hazır modellere dayanır. Bu modeller karanlık, düşük kontrast, gürültü veya atmosferik bozulmalarla karşılaştığında iki temel sorun yaşar:
- Kutu Yanılgısı (Bounding Box Sınırlılığı): Nesnenin veya insanın etrafına çizilen kaba dikdörtgenler, anatomik ve geometrik sınırları (vücut hatları, kol, bacak vb.) yansıtmaz; arka plan gürültüsünü de kapsar.
- İyileştirme Paradoksu: Görüntüyü netleştirmek veya aydınlatmak için kullanılan geleneksel filtreler (histogram eşitleme, keskinleştirme vb.) görsel olarak görüntüyü insan gözüne daha hoş kılsa da, derin öğrenme tabanlı tespit ve segmentasyon modelleri için yapay kenarlar ve gürültü üreterek model ve maske başarısını düşürebilir. Her yöntemin etkisi görüntünün özelliklerine ve uygulanan algoritmaya göre değişebilir.
Projenin temel problemi, görüntü iyileştirme işlemlerinin nesne tespit ve piksel tabanlı segmentasyon başarımına nasıl yansıdığının kontrollü deneylerle ortaya konulmasıdır.
2.2. Projenin Amacı ve Savunma Sanayisindeki Hedefi
Bu projenin temel amacı; çoklu ve zorlayıcı veri setleri üzerinden farklı görüntü iyileştirme aşamalarının düşük ışık koşullarında nesne tespiti ve piksel hassasiyetli kontur çıkarımı (Instance Segmentation) üzerindeki etkilerini çapraz testlerle karşılaştırmalı olarak analiz etmek ve hangi koşullarda iyileştirmenin modele zarar verdiğini haritalandıran deneysel bir değerlendirme altyapısı kurmaktır. Çalışma, kontrollü veri seti deneyleriyle sınırlı olup savunma sanayii ve güvenlik uygulamaları için teorik ve deneysel bir Ar-Ge altyapısı sunmayı hedefler.

Bu doğrultuda aşağıdaki çalışmaların gerçekleştirilmesi planlanmaktadır:
- Düşük ışık ve zorlayıcı koşullarda elde edilmiş görüntülerin incelenmesi.
- Farklı görüntü iyileştirme yöntemlerinin (Gamma düzeltme, CLAHE, gürültü azaltma) uygulanması.
- Orijinal ve iyileştirilmiş görüntülerde nesne tespit performansının karşılaştırılması.
- Uygun maske anotasyonlarına sahip görüntüler üzerinde piksel tabanlı segmentasyon başarımının değerlendirilmesi.
- Görüntü iyileştirme işlemlerinin başarılı ve başarısız olduğu durumların (iyileştirme-segmentasyon etkileşiminin) analiz edilmesi.
2.3. Araştırma Sorusu
"Görüntü iyileştirme yöntemleri, düşük ışık ve zorlayıcı çevre koşullarında nesne tespiti ve piksel tabanlı segmentasyon performansını hangi koşullarda artırmakta veya azaltmaktadır? Görsel iyileştirme her zaman model başarısını artırır mı?"

Çalışmada görüntü iyileştirme yöntemlerinin etkisinin görüntü özelliklerine, bozulma türüne ve kullanılan algoritmalara bağlı olarak değişebileceği varsayımı incelenecektir.
3. PROJENİN ÖZGÜN DEĞERİ VE DİĞER PROJELERDEN FARKI (NEDEN FARKLI?) Görüntü iyileştirme, nesne tespiti ve segmentasyon alanlarında çok sayıda çalışma bulunmaktadır. Pek çok öğrenci projesi tek bir veri setini alır, hazır bir model (örneğin standart YOLO) çalıştırıp yalnızca dikdörtgen kutularla sonuç üretir. Kör Nokta projesinin özgünlüğü, bu yöntemlerin ilk kez kullanıldığı iddiasına değil; klasik yaklaşımdan ayrılarak oluşturulan kapsamlı deney düzenine ve elde edilecek karşılaştırmalı Ar-Ge sonuçlarına dayandırılmaktadır:
1. Tek Veri Seti Yerine Çoklu Veri Seti ve Çapraz Değerlendirme: Sadece tek bir senaryoya bağımlı kalmak yerine, farklı karakteristiklere sahip LLVIP (gece/termal odaklı), ExDark (geniş karanlık/loş ortam nesne dağılımlı) ve COCO (referans maske odaklı) veri setleri test havuzuna dahil edilecektir. Böylece geliştirilen iş akışının (boru hattının) farklı bozulma türlerindeki genellenebilirliği test edilecek ve sonuçlar ayrı ayrı/karşılaştırmalı olarak değerlendirilecektir.
2. Dikdörtgen Kutu Yanında Piksel Hassasiyetli Kontur (Instance Segmentation): Hedefler sadece kutu içine alınmayacak; uygun maske etiketleri kullanılarak vücut hatları, anatomik kıvrımlar ve nesne sınırları piksel bazlı maskelerle (YOLOv8-seg veya Mask R-CNN yaklaşımıyla) çıkarılarak ayrıca ölçülecektir.
3. İyileştirme-Segmentasyon ve Tespit Etkileşim Analizi: Birden fazla görüntü iyileştirme yönteminin aynı değerlendirme protokolü içerisinde karşılaştırılması sağlanacaktır. Görüntü iyileştirme yöntemlerinin (PSNR/SSIM gibi standart görsel kalite metriklerini artırırken) nesne tespiti (mAP) ve piksel bazlı maske doğruluğunu (Mask IoU ve Boundary F1-Score / Accuracy) ne ölçüde desteklediği veya manipüle ettiği bilimsel bir soru olarak ele alınacaktır.
4. Kapsamlı Hata Analizi: İyileştirme yöntemlerinin performansı artırdığı ve düşürdüğü örnekler hem görsel hem de sayısal olarak analiz edilecektir. Literatür taraması sonucunda benzer çalışmalarla karşılaştırma yapılarak projenin özgün katkısı netleştirilecektir.
4. KULLANILACAK VERİ KAYNAKLARI VE TEKNOLOJİ STACKİ
4.1. Çoklu Veri Seti Stratejisi
- LLVIP Veri Seti: Düşük ışık koşullarında elde edilmiş görünür ışık (RGB) ve kızılötesi (termal) görüntü çiftlerini içeren bir veri setidir. Karanlıkta insan tespiti ve modalite entegrasyonu için temel referans noktasıdır. Projede öncelikle görünür ışık görüntülerinin kullanılması planlanmaktadır. Veri setine erişim koşulları ve mevcut sınırlayıcı kutu anotasyon yapısı ilk aşamada nesne tespit deneyleri için doğrulanacaktır.
- Exclusively Dark (ExDark) Veri Seti: Farklı düşük ışık koşullarında (gece, loş sokaklar, ev içi karanlık) çekilmiş, 7.363 görüntü ve 12 nesne sınıfı (insanlar ve farklı nesne kategorileri) içeren geniş bir veri setidir. Görüntülerde nesne sınıfları ve sınırlayıcı kutu anotasyonları bulunmaktadır. Farklı aydınlatma koşullarında görüntü iyileştirme yöntemlerinin nesne tespit performansına etkisini incelemek amacıyla kullanılacaktır.
- COCO Instance Segmentation Veri Seti: Nesne tespiti ve instance segmentation gibi farklı bilgisayarlı görü görevleri için piksel tabanlı gerçek nesne maskeleri sağlayan bir veri setidir. LLVIP ve ExDark veri setlerindeki sınırlayıcı kutu anotasyonları doğrudan gerçek nesne maskesi olarak kullanılmayacağından, projede piksel tabanlı segmentasyon aşaması için COCO veri setinin uygun bir alt kümesi kullanılacaktır. İlk olarak küçük bir örneklem üzerinde veri yükleme, maske okuma ve model çalıştırma işlemleri doğrulanacaktır. Bu veri setinde kontrollü karartma ve bozulma simülasyonları uygulanarak aynı görüntünün orijinal, bozulmuş ve iyileştirilmiş sürümleri karşılaştırılacak; referans maskeler korunarak segmentasyon performansındaki değişim ölçülecektir.
- Çapraz Test ve Raporlama Modeli: LLVIP üzerinde optimize edilen görüntü iyileştirme ve tespit akışı ExDark üzerinde de test edilerek sistemin farklı ortamlardaki kırılganlık sınırları karşılaştırılacaktır. LLVIP ve ExDark veri setlerinin sınıf ve anotasyon farklılıkları dikkate alınacak; sonuçlar doğrudan karşılaştırılabilir olmayan durumlarda ayrı raporlanacaktır.
4.2. Geliştirme Ortamı ve Kütüphaneler
- Dil: Python 3.10+
- Derin Öğrenme / Görüntü İşleme: PyTorch, Ultralytics YOLO (YOLOv8 ve YOLOv8-seg), OpenCV, scikit-image, Albumentations (kontrollü karartma, bozulma ve iyileştirme simülasyonları için).
- Değerlendirme Metrikleri: mAP (mAP50-95 Tespit ve Segmentasyon), Precision, Recall, Mask Intersection over Union (Mask IoU), Boundary Accuracy / Boundary F1-Score, PSNR ve SSIM.
5. ÖNERİLEN YÖNTEM, SİSTEM MİMARİSİ VE ÇALIŞMA AKIŞI
5.1. Veri Ön İşleme
Seçilen görüntüler kullanılan algoritmaların gereksinimlerine göre standardize edilerek hazırlanacaktır. Görüntü boyutları ve renk uzayları düzenlenecek, anotasyonların görüntülerle eşleşmesi ve hizalama protokolleri kontrol edilecektir. Deneylerde aynı görüntünün orijinal ve iyileştirilmiş sürümlerinin aynı değerlendirme koşullarında kullanılması sağlanacak; eğitim ve test verilerinin birbirine karışmamasına dikkat edilecektir.
5.2. Görüntü İyileştirme Modülü (Image Enhancement)
Projede aydınlatma düzeltme, kontrast optimizasyonu ve gürültü azaltma amacıyla aşağıdaki yöntemlerin uygulanması planlanmaktadır:
- Gamma Düzeltme: Görüntünün parlaklık dağılımını değiştirmek ve karanlık bölgelerin görünürlüğünü artırmak amacıyla kullanılacaktır.
- CLAHE (Contrast Limited Adaptive Histogram Equalization): Yerel kontrastı artırmak ve görüntünün farklı bölgelerindeki ayrıntıları belirginleştirmek amacıyla uygulanacaktır.
- Gürültü Azaltma (Denoising): Görüntüdeki sensör veya düşük ışık kaynaklı istenmeyen gürültü bileşenlerini azaltmak amacıyla uygun filtreler kullanılacaktır.
Bu yöntemler ayrı ayrı değerlendirilecek ve gerektiğinde sınırlı sayıda birleşik işlem (bozulma/iyileştirme matrisi) de incelenecektir.
5.3. Nesne Tespiti (Object Detection)
Nesne tespiti aşamasında uygun bir hazır YOLO modeli kullanılacaktır. Aynı model, LLVIP ve ExDark üzerindeki orijinal ve iyileştirilmiş görüntüler üzerinde çalıştırılarak sonuçlar karşılaştırılacaktır. Modelin mevcut ağırlıklarla kullanılması veya sınırlı bir eğitim sürecinden geçirilmesi, veri setlerinin uygunluğuna ve donanım olanaklarına göre belirlenecektir. Performans değerlendirmesinde mAP, Precision ve Recall ölçütleri kullanılacaktır.
5.4. Piksel Tabanlı Kontur Çıkarma (Instance Segmentation)
Segmentasyon aşamasında nesne başına piksel bazlı maske üretebilen Ultralytics YOLOv8-seg modelleri değerlendirilecektir. Öncelikle COCO veri setinin uygun bir alt kümesi üzerinde modelin çalışması ve referans maskelerin doğru biçimde okunması doğrulanacaktır. Ardından iyileştirilmiş ve iyileştirilmemiş görüntüler aynı segmentasyon modeline verilerek üretilen piksel bazlı maskeler karşılaştırılacaktır. Segmentasyon başarımı, uygun referans maskeler mevcut olduğunda Mask IoU, Boundary Accuracy (F1-Score) ve Segmentasyon mAP (mAP50-95) ölçütleriyle değerlendirilecektir.
5.5. Performans Değerlendirmesi ve Çapraz Hata Analizi
Deneylerde aşağıdaki ölçütler kullanılarak istatistiksel ve görsel raporlama yapılacaktır:
- mAP (mAP50-95): Nesne tespit veya segmentasyon performansını genel olarak değerlendirmek için.
- Precision (Kesinlik): Modelin ürettiği pozitif tahminlerin ne kadarının doğru olduğunu incelemek için.
- Recall (Duyarlılık): Gerçek hedeflerin/nesnelerin ne kadarının tespit edilebildiğini değerlendirmek için.
- Mask IoU & Boundary Accuracy: Tahmin edilen piksel maskeleri ve nesne sınırları ile referans maskeler arasındaki örtüşmeyi ölçmek için.
- PSNR ve SSIM: Uygun referans görüntüler bulunduğunda görüntü kalitesindeki değişimi değerlendirmek için.
Sonuçlar tablo, grafik ve örnek görüntülerle sunulacaktır. Görüntü kalitesi artışının (PSNR/SSIM) tespit ve maske başarısına (mAP / Mask IoU) yansıma oranı incelenerek, görsel iyileşme ile model başarımı arasındaki ilişkinin her durumda aynı olup olmadığı analiz edilecektir.
5.6. Sistemin Genel Çalışma Akışı
Bu yapı, görüntü işleme ve değerlendirme adımlarının birbirinden ayrıldığı 4 ana modül ve 7 sıralı adımdan oluşan modüler bir Python uygulaması olarak geliştirilecektir:
1. Çoklu Veri Kaynağı Girişi ve Doğrulama: LLVIP, ExDark ve COCO veri setlerinin yüklenmesi, standardize edilmiş test setlerinin seçilmesi ve anotasyonların kontrol edilmesi.
2. Orijinal ve Kontrollü Bozulmuş Görüntü Hazırlığı: Görüntülerin orijinal hâllerinin ve COCO için kontrollü karartılmış sürümlerinin hazırlanması.
3. Görüntü İyileştirme Modülü Uygulaması: Gamma düzeltme, CLAHE ve gürültü azaltma filtrelerinin uygulanması.
4. Model Çıkarımı (Inference): Orijinal ve iyileştirilmiş görüntülerin aynı nesne tespit ve segmentasyon (YOLOv8 / YOLOv8-seg) modelleriyle değerlendirilmesi.
5. Metrik Hesaplama: Nesne tespit (mAP, Precision, Recall), segmentasyon (Mask IoU, Boundary Accuracy) ve görüntü kalitesi (PSNR, SSIM) metriklerinin hesaplanması.
6. Çapraz Karşılaştırma ve Hata Analizi: Sonuçların karşılaştırılması, iyileştirmenin performansı düşürdüğü başarısız örneklerin incelenmesi.
7. Raporlama: Deney sonuçlarının istatistiksel ve görsel olarak raporlanması.
6. DÖRT HAFTALIK ÇALIŞMA PLANI VE TAKVİMİ
Süre	Aşama Başlığı	Planlanan Çalışma ve Görev Detayları
1. Hafta	Veri Setleri ve Ortamın Hazırlanması	Python ortamının kurulması, gerekli kütüphanelerin yüklenmesi, LLVIP, ExDark ve COCO veri setlerine erişimin sağlanması ve anotasyon yapılarının incelenmesi. Veri ön işleme ve hizalama protokollerinin hazırlanması. COCO üzerinde küçük bir segmentasyon denemesi gerçekleştirilerek temel iş akışının çalışabilirliğinin kontrol edilmesi.
2. Hafta	Görüntü İyileştirme Modülünün Geliştirilmesi	OpenCV/Python tabanlı görüntü iyileştirme modüllerinin (Gamma düzeltme, CLAHE ve gürültü azaltma yöntemleri) kodlanması. Bozulma/iyileştirme matrisinin oluşturulması; orijinal ve işlenmiş görüntüler üretilerek temel görsel ve kalite (PSNR/SSIM) karşılaştırmalarının yapılması.
3. Hafta	Model Çalıştırma, Entegrasyon ve İlk Testler	Nesne tespit ve piksel bazlı segmentasyon modellerinin (YOLOv8 / YOLOv8-seg) sisteme entegre edilmesi. COCO alt kümesi ile veri ve donanım olanaklarının elverdiği ölçüde LLVIP ve ExDark üzerindeki gerçek düşük ışık tespit ve segmentasyon testlerinin iyileştirme öncesi ve sonrası için koşulması.
4. Hafta	Sonuçların Analizi, Çapraz Değerlendirme ve Raporlama	Mask IoU, sınır doğruluğu (Boundary Accuracy) ve mAP metriklerinin hesaplanması. Çapraz test sonuçlarının tablolaştırılması, örnek sonuçların görselleştirilmesi ve görüntü iyileştirme yöntemlerinin performansa etkisinin hata analiziyle değerlendirilmesi. Final raporunun ve proje sunumunun hazırlanması.


7. BEKLENEN ÇIKTILAR
Proje sonunda aşağıdaki somut çıktıların elde edilmesi hedeflenmektedir:
- Farklı zorluk derecelerine sahip çoklu veri setleri üzerinde çalışan, görüntü iyileştirme yöntemlerini uygulayan modüler bir Python kod tabanı ve uygulaması.
- Orijinal ve iyileştirilmiş görüntüler için karşılaştırmalı nesne tespit sonuçları.
- Uygun referans maskelerle desteklenen, görüntü iyileştirme algoritmalarının piksel bazlı segmentasyon doğruluğuna etkisini gösteren karşılaştırmalı başarım matrisleri, sonuç tabloları ve maske görselleştirmeleri.
- Karanlık ve zorlayıcı koşullarda standart kutu tespiti (bounding box) ile piksel tabanlı kontur çıkarma (instance segmentation) arasındaki başarı farkını ve iyileştirme yöntemlerinin başarılı/başarısız olduğu örnekleri ortaya koyan kapsamlı bir hata analizi.
- Kullanılan yöntemleri, deney koşullarını ve sınırlılıkları açıklayan, Ar-Ge niteliğinde teknik final raporu.
8. SINIRLILIKLAR
- Proje dört haftalık bir ders çalışması olarak planlandığından, öncelik temel görüntü iyileştirme, nesne tespiti ve kontrollü segmentasyon deneylerine verilecektir.
- Farklı veri setlerinin anotasyon yapıları ve sınıf dağılımları birbirinden farklıdır. Bu nedenle veri setleri arasındaki çapraz karşılaştırmalar, etiket ve değerlendirme protokolü uyumlu olduğu ölçüde gerçekleştirilecek; doğrudan karşılaştırılabilir olmayan durumlar ayrı raporlanacaktır.
- Piksel tabanlı segmentasyon deneyleri, uygun referans maskelerin kullanılabilirliğine ve hesaplama kaynaklarına bağlıdır. LLVIP ve ExDark veri setlerinde yalnızca sınırlayıcı kutu etiketleri bulunduğundan, bu veri setleri üzerinde doğrudan nicel segmentasyon ölçümü yapılabilmesi için ayrıca uygun maske anotasyonları gerekecektir; bu nedenle nicel segmentasyon ölçümleri referans maskelere sahip COCO alt kümesi üzerinden yürütülecektir.
- Görüntü iyileştirme yöntemlerinin bütün koşullarda performansı artıracağı varsayılmamaktadır. Çalışmanın amacı, yöntemlerin etkilerini deneysel olarak incelemek ve sınırlılıklarını ortaya koymaktır.
9. SONUÇ
KÖR NOKTA projesinde, askerî gözetim, güvenlik ve genel bilgisayarlı görü uygulamalarında kritik bir sorun olan düşük ışık ve zorlayıcı çevre koşullarında elde edilen görüntülere uygulanan görüntü iyileştirme yöntemlerinin nesne tespiti ve piksel tabanlı segmentasyon performansına etkisinin incelenmesi amaçlanmaktadır.

Farklı iyileştirme yöntemlerinin aynı deney düzeninde değerlendirilmesi, gerçek düşük ışık veri setlerinde (LLVIP ve ExDark) nesne tespit performansının incelenmesi ve uygun referans maskelerle (COCO) piksel bazlı segmentasyon başarımının ölçülmesi planlanmaktadır. Bu rapor ve çalışma, sıradan bir kod tekrarından arındırılmış olup; görüntü iyileştirme yöntemlerinin yalnızca insan gözüne hitap eden görsel etkilerini değil, otomatik analiz sistemlerinin başarımı üzerindeki gerçek etkilerini de ortaya koyan özgün ve deneysel bir Ar-Ge değerlendirme çerçevesi sunmaktadır.
10. KAYNAKÇA
1. LLVIP Dataset — Low-light Visible-Infrared Paired Dataset. https://bupt-ai-cz.github.io/LLVIP/
2. ExDark Dataset — Exclusively Dark Image Dataset. https://github.com/cs-chan/Exclusively-Dark-Image-Dataset
3. COCO Dataset — Common Objects in Context. https://cocodataset.org/
4. Ultralytics Documentation — Instance Segmentation. https://docs.ultralytics.com/tasks/segment/
5. Jia, X. ve diğerleri. “LLVIP: A Visible-infrared Paired Dataset for Low-light Vision.” ICCV, 2021.
6. Loh, Y. P. ve Chan, C. S. “Getting to Know Low-light Images with the Exclusively Dark Dataset.” Computer Vision and Image Understanding, 2019.
7. Lin, T. Y. ve diğerleri. “Microsoft COCO: Common Objects in Context.” ECCV, 2014.
