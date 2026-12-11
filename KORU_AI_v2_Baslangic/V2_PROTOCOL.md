# KORU-AI v2 — Ön Kayıt Taslağı (07.12.2026)

**Kod hazır, deneyler başlatılmadı.** Bu metin yeni deneyler için önerilen ön-kayıt taslağıdır; geçmiş Aşama 9.1-9.3 protokollerinin yerine geçmez.

## Hipotez

H1: MobileNetV2'dan EfficientNet-B0'ya geçiş, diğer geliştirme koşulları sabit tutulduğunda, HAM10000 iç doğrulama Macro F1'de farklılık yaratır.

H2: Aynı mimari karşılaştırması DeepDRiD iç doğrulama QWK için incelenecektir. Dönem başlangıcında garantili artış varsayılmıyor.

## Kayıtlı koşullar

- Veri kümesi: HAM10000 ve DeepDRiD, başka veri seti yok.
- Split: önceden mevcut train ve val manifestleri. Train/val grup disjoint.
- Protokol: Stage 6 weighted CE + 3 head / 12 fine-tune + son 3 blok + patience 4, AdamW.
- Sınıflar: HAM10000 `akiec,bcc,bkl,df,mel,nv,vasc`; DeepDRiD 0–4.
- Başlangıç: Torchvision ImageNet pretrained weights (MobileNetV2 V2, EfficientNetB0 V1); bu farklı ön eğitimler raporlanır.
- Primary: HAM10000 Macro F1; DeepDRiD QWK.
- Secondary: Accuracy, balanced accuracy; HAM melanom recall; DeepDRiD sınıf bazlı recall, grade error.
- Pilot seed: 42. Daha sonra 123 ve 2026 seed'leri iki mimariye **simetrik** olarak uygulanır (protokol sabitlenirse).
- Şu aşamada test: **yasak / açılmayacak**.

## Durdurma ölçütleri

- Manifest/görsel yolu uyumsuzluğu, grup sızıntısı, CUDA eksikliği, OOM, beklenmeyen sınıf etiketleri -> analiz durur.
- Bellek nedeniyle giriş çözünürlüğü veya batch değişecekse tüm karşılaştırma kollarında eşit koşul uygulanır; yeni koşu etiketi oluşturulur.
- F1 / QWK yüksek diye test veya önceki Aşama 9.2 politikası yeniden açılmaz.

## Ana sınırlılık

v1'de aynı validation bölümü daha önce çeşitli model/parametre seçimi için kullanıldığı için v2 validation başarıları da seçilim yanlılığına açık; karşılaştırmalar keşifsel iç geliştirme düzeyindedir. v1 test skoru artık görülmüş olduğundan v2 yeni bir tamamen kör test iddiası üretemez. Gerekirse yeni bağımsız klinik/doğrulama kaynağıyla dış değerlendirme ayrıca planlanır.
