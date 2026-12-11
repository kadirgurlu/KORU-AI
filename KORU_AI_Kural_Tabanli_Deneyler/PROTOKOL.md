# Deney Protokolü — Dondurulmuş Eski TEST'e Dokunmadan

## Araştırma sorusu

Görüntü kalitesi için açıkça tanımlanan deterministik kurallar, sabit ön işleme/işlemsiz P0'a göre **VAL üzerinde keşifsel** olarak farklı hata geçişleri üretmekte midir? Gelişmiş seçicinin bağımsız üstünlük testi bu paket kapsamında **yapılmamaktadır**.

## Veri

- HAM10000: train 6.981, validation 1.532, grup `lesion_id`; 7 sınıf.
- DeepDRiD: train 952, validation 237, grup `patient_id`; 5 sıralı DR evresi.
- Test manifesti / görüntüsü / Stage9 tahminleri / model checkpoint'i: **erişilmiyor**.

## Hipotezler (sonuca bakmadan önce kayıt)

- H1: Genişletilmiş K2, değişen tahmin sayısını artırabilir; bu hem olumlu hem olumsuz geçişlere yol açabilir.
- H2: Çoklu bayrakları koruyucu ele alan K3, agresif ön işleme kaynaklı hata dönüşümlerini azaltabilir; fakat yeni doğruya dönüşleri de azaltabilir.
- H3: Retina için tek rotanın alternatifi K1/K2, bazı DR sınıflarında duyarlılığı artırabilir; özellikle Moderate+ ile Severe+ duyarlılıkları ayrı raporlanmalıdır.
- H4: HAM için Macro F1 artışı varsa bunun melanom recall zararına oluşup oluşmadığı ayrıca incelenecektir.

Bu hipotezler **önceden belirlenen deney tasarımı adaylarıdır**; daha önceki test sonuçları bilindiği için bu belge bütünüyle prospektif değildir.

## Ölçütler

| Veri seti | Ana ölçüt | Kritik ek ölçüt |
|---|---|---|
| HAM10000 | Macro F1 | Accuracy, Balanced Accuracy, melanom recall, kaçırılan melanom |
| DeepDRiD | QWK | Accuracy, Macro F1, Moderate+ recall, Severe+ recall, ≥2 evre hata oranı |

Her politika için `n_models_routed`, `review_rate`, doğru→yanlış ve yanlış→doğru geçişleri ayrıca kayıt altına alınır. İsteğe bağlı 1.000 tekrarlı eşleştirilmiş **lezyon/hasta grubu** bootstrap farkları sadece keşifsel belirsizlik ölçümü olarak raporlanır; yeniden kullanılmış VAL üzerinde üstünlük kanıtı değildir. Sınıflar arası çoklu karşılaştırmalar sonradan seçilip resmi üstünlük olarak sunulmaz.

## Riskleri azaltma

1. Yeni eşikler yalnız TRAIN ölçümleri üzerinden üretilir.
2. Aynı görüntünün orijinal etiketleri değiştirilmez; yeni model eğitilmez.
3. Yalnız mevcut Stage6/7 **VAL** tahminleri üzerinden tek model seçilir.
4. Eski `results/` dosyaları değiştirilmez; yeni sonuçlar `results/koru_deterministic_rules/<dataset>` içine yazılır.
5. Model tahmini eksikse o politika sessizce P0'a dönmez; deneyi durdurur.
6. K2/K3 parlama/ROI sinyallerinde `review` üretir. Bu klinik uzman incelemesinin yapılmış olduğu anlamına gelmez.
7. Bu VAL daha önce model seçimi için kullanılmıştır. Nihai sonuçlar için baştan tanımlanmış yeni grup-bazlı geliştirme-değerlendirme veya gerçekten bağımsız veri gereklidir.

## Sürümleme

- Kod `koru_rules.py` version 1.0.0.
- Çıktı klasörü sabit ve **üzerine yazmaya kapalıdır**. Farklı karar politikaları denemek için önce yeni protokol ve yeni çıktı klasörü oluşturulmalıdır.
- Her veri setinin `train_only_thresholds_v1.json` ve `policy_evaluation_scope.json` dosyasında ilgili kaynak SHA-256 bilgileri bulunur.
