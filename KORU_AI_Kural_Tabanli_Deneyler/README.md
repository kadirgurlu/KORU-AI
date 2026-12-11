# KORU-AI — Deterministik Kalite Bayrakları / Yeni Deney Paketi

**Tarih:** 11 Aralık 2026  
**Hedef:** Danışman önerisi doğrultusunda ML olmayan kalite-seçici kurallarını güçlendirmek ve iki veri setinde **ayrı ayrı, doğrulama (VAL) düzeyinde keşifsel** karşılaştırmak.

**Bu paket yeni MobileNet/EfficientNet eğitimi yapmaz.** Şimdilik KORU-AI v2 model deneyleri durduruldu. Önceden eğitilmiş Aşama 6 modellerinin `val_predictions.csv` dosyaları okunarak, kaliteye bağlı **tek model/tek ön işleme rotası** kuralı denenir. Bu nedenle yeni sonuçlar **yeni test başarısı** değildir.

## Kurulum

ZIP arşivindeki `KORU_AI_Kural_Tabanli_Deneyler` klasörünü şu klasöre çıkartın:

```text
C:\path\to\KORU-AI\
  splits\baseline_prepared\
    ham10000_train_manifest.csv
    ham10000_val_manifest.csv
    deepdrid_train_manifest.csv
    deepdrid_val_manifest.csv
  results\stage6_*\...\val_predictions.csv
  results\stage7_quality\{ham10000,deepdrid}\p0_baseline_val_predictions.csv
  KORU_AI_Kural_Tabanli_Deneyler\
    00_KORU_Kural_Deneyleri.ipynb
    koru_rules.py
    README.md
    PROTOKOL.md
    KALITE_BAYRAKLARI.md
```

VS Code'da `00_KORU_Kural_Deneyleri.ipynb` açın, eski projede çalışan **Python 3.13.14** kernel'ini seçin. Önce **1. ön kontrol hücresini** çalıştırın. Bu adım asıl görüntüleri işlemez, model dosyalarının kayıtlı VAL tahminlerinin mevcut olup olmadığını gösterir.

Gerekli kütüphaneler: `numpy`, `pandas`, `opencv-python`, `scikit-learn`, `ipykernel`. **PyTorch ve GPU bu aşamada gerekmez**; CPU ile görüntü özellikleri çıkarılır. Mevcut ortamda bunların çoğu zaten kuruludur.

## Deney sırası

| Sıra | Görev (`--task`) | Ne yapar? | Test açılır mı? |
|---|---|---|---|
| 1 | `inventory` | Train/val ayrım ve kayıtlı modellerin VAL tahmin dosyalarını kontrol eder. | Hayır |
| 2 | `extract` | Train + val görüntülerinden teknik ölçümleri çıkarır. | Hayır |
| 3 | `thresholds` | **Yalnız TRAIN** ölçümlerinden yeni eşikleri hesaplar. | Hayır |
| 4 | `flags` | Train + val bayrakları, çakışmalar ve özet CSV'leri üretir. | Hayır |
| 5 | `qc` (isteğe bağlı) | Bayraklara örnek görseller ve çakışma ısı haritası üretir. | Hayır |
| 6 | `evaluate` | Kaydedilmiş VAL tahminleriyle beş kural politikasını karşılaştırır. | Hayır |
| 7 | `bootstrap` (isteğe bağlı) | Lezyon/hasta bazlı 1.000 tekrarlı eşleştirilmiş VAL belirsizlik analizi. | Hayır |

**Sıralamayı veri seti başına ayrı uygulayın**; önce HAM10000 1–7, ardından DeepDRiD 1–7. Notebook hücreleri ilk açılışta kapalıdır; her adımı ayrı etkinleştirin. Script çıktılarını **üzerine yazmayı engeller**, eski kayıtlara dokunmaz.

PowerShell'de proje kök dizinindeyken örnek:

```powershell
python "KORU_AI_Kural_Tabanli_Deneyler\koru_rules.py" --project-root "C:\path\to\KORU-AI" --dataset ham10000 --task inventory
python "KORU_AI_Kural_Tabanli_Deneyler\koru_rules.py" --project-root "C:\path\to\KORU-AI" --dataset ham10000 --task extract
python "KORU_AI_Kural_Tabanli_Deneyler\koru_rules.py" --project-root "C:\path\to\KORU-AI" --dataset ham10000 --task thresholds
python "KORU_AI_Kural_Tabanli_Deneyler\koru_rules.py" --project-root "C:\path\to\KORU-AI" --dataset ham10000 --task flags
python "KORU_AI_Kural_Tabanli_Deneyler\koru_rules.py" --project-root "C:\path\to\KORU-AI" --dataset ham10000 --task evaluate
```

DeepDRiD için yalnızca `--dataset deepdrid` yazın.

## Eski beş bayrağın kontrolü

Mevcut kullanıcı tablosundaki referans eşikler:

| Bayrak | HAM10000 | DeepDRiD |
|---|---:|---:|
| Düşük kontrast | ≤36 | ≤64 |
| Karanlık | ≤153 | ≤84,2 |
| Düzensiz aydınlatma | ≥51,34 | ≥88,25 |
| Bulanıklık adayı | ≤414,44 | ≤122,33 |
| Eski gürültü adayı | ≥3 | ≥1 |

Bu eski sayılar **otomatik olarak yeni filtre kurallarına kopyalanmaz**. Program hem eski değerleri hem aynı hesaplama çerçevesiyle TRAIN'den çıkarılan yeni eşikleri `legacy_vs_new_thresholds.csv` içinde yan yana verir. Gürültünün float32 ölçümü eski 8-bit gürültü skoruyla **sayısal olarak eşdeğer değildir**.

`tile_contrast_p25` lokal kontrast ölçümü de ileride kullanılmak üzere kaydedilir, fakat bu sürümde bir yönlendirme bayrağı olarak kullanılmaz.

Kullanılan eğitim nicelikleri: kontrast/parlaklık/bulanıklık alt %20, düzensiz aydınlatma/gürültü üst %20; nadir parlama/renk sapması üst %10, ROI kesilmesi alt/üst %10. Karar dizilerindeki öncelikler **hipotezdir**, klinik olarak seçilmiş yöntem değildir.

## Beş politika: TEST DEĞİL, keşifsel VAL

- **K0_P0:** hiç ön işleme uygulanmayan eski baseline modelinin kayıtlı VAL tahmini.
- **K0_Fixed:** HAM10000 Color Normalization P1, DeepDRiD CLAHE P2 sabit modelinin kayıtlı VAL tahmini.
- **K1_ThreeRoutes:** her iki veri seti için karanlık→Illumination P1, düşük kontrast→CLAHE P1/P2, diğerleri→Fixed. **Bu, eski dondurulmuş policy'nin birebir yeniden üretimi değildir; yeni ölçüm eşikleriyle kurulmuş bir hipotezdir.**
- **K2_Extended:** ROI/parlama kalite uyarısı ve sonra öncelik sırasıyla aşırı parlaklık→Gamma D1, gürültü→Median P1, düzensiz/karanlık→Illumination P1, düşük kontrast→CLAHE P1/P2, bulanıklık→Sharpening P1, renk sapması→Color Normalization P1/P2. Çakışma olduğunda ilk etkin bayrak kullanılır; birden fazla filtre **üst üste uygulanmaz**. Başka sorunu olmayan HAM görüntü P0'a, DR görüntü Fixed'e gider.
- **K3_Conservative:** ROI/parlama uyarısında veya birden fazla bayrak etkinse P0'a döner ve inceleme işareti oluşturur. Yalnız bir kalite bayrağı etkinse karşılık gelen tek yöntemi seçer. Bu bir **güvenlilik garantisi değildir**.

Mevcut kayıtlı model tahmini eksik olduğunda program **başka modelle sessizce değiştirmez**, eksik dosyanın adını açıkça yazar ve durur. Özellikle P0 VAL dosyası yoksa eski Aşama 7.1 not defterindeki `p0_baseline_val_predictions.csv` adımını, yalnız VAL için, tamamlamak gerekir.

## Çıktılar

```text
KORU-AI/results/koru_deterministic_rules/ham10000/
KORU-AI/results/koru_deterministic_rules/deepdrid/
```

Her veri seti için:
- `train_quality_features.csv`, `val_quality_features.csv` — teknik özellikler
- `train_only_thresholds_v1.json`, `legacy_vs_new_thresholds.csv` — eşikler ve kaynak izi
- `train_quality_flags.csv`, `val_quality_flags.csv` — bayraklar
- `val_flag_overlap_counts.csv`, `val_flag_summary.csv` — kalite bayrağı çakışmaları
- `quality_flag_examples_val.png`, `quality_flag_overlap_val.png` — isteğe bağlı (`qc`) görsel teknik kontrol
- `policy_routes_val.csv`, `policy_route_counts_val.csv` — görüntü bazlı karar yolu
- `policy_metrics_val.csv`, `policy_pair_transitions_val.csv` — Accuracy, Macro F1, HAM melanom recall, DR QWK/Moderate+/Severe+ ve düzeltilen/bozulan görüntüler
- `policy_classwise_val.csv`, `policy_flag_subgroups_val.csv` — sınıf ve kalite bayrağı alt grubu analizleri (keşifsel)
- `policy_cluster_bootstrap_val.csv` — isteğe bağlı (`bootstrap`) eşleştirilmiş grup bootstrap farkları (keşifsel)
- `policy_evaluation_scope.json` — deney kanıt dosyalarının SHA-256 özetleri

## Bilimsel sınırlar ve kalite güvenliği

1. **VAL daha önce Aşama 6 model seçiminde kullanılmıştır.** Burada farklı kural kombinasyonları denemek yalnızca araştırma hipotezi oluşturur. `policy_metrics_val.csv` içindeki en yüksek değere bakıp aynı VAL üzerinden nihai üstünlük ilan edilmez.
2. **Eski Aşama 9 TEST kesinlikle okunmaz.** Sonradan karar değiştirip aynı testte iyileşme ölçmek tamamen kör test değildir. Bağımsız yeni değerlendirme için ayrı, gelecekte oluşturulmuş grup-bazlı değerlendirme veya uygun yeni veri gerekir.
3. Ölçümler (Laplasyen, LAB, gürültü artığı, HSV parlama, ROI) **teknik görüntü vekilleridir**; pigment ağı, mikroanevrizma, retinal kanama veya göz dibi anatomisinin klinik korunmasını doğrulamaz. Parlama dedektörü retina optik diskini yanlış işaretleyebilir. ROI kırpılma sinyali anatomik bütünlüğün güvenilir tanısı değildir.
4. Kurallar bazı görüntüler için `review` bayrağı üretir, ancak hesaplamada P0 tahmini kullanılır. Bu *tıbbi inceleme tamamlandı* anlamına gelmez; klinik güvenlilik/etkinlik iddiası taşımaz.
5. Eşikler orijinal görüntülerin Stage7 için 256 px'e indirgenmiş sürümünden hesaplanır; 224/512 boyutlu sınıflandırıcı girdi çözünürlüğü ile **aynı değildir**. İşlemden önce görüntü özellikleri çıkarılır; seçilen model kendi eğitimindeki ön işlemeyi uygular. Yeni Python kodu ön işlemeyi yeniden uygulamaz, kayıtlı model VAL tahminini seçer.
6. `image_id`/`target` uyuşmazlığı, train/val grup sızıntısı veya eksik model tahminleri deneyin durmasına neden olur.

## Sorun çözümü

- `ModuleNotFoundError`: eski Python 3.13 kernel'inizde eksik kütüphaneleri `python -m pip install numpy pandas opencv-python scikit-learn ipykernel` ile kurun.
- `FileExistsError`: Önceki deney çıktıları korunuyor. Yeniden koşmak için eski klasörü silmeyin; kod ve protokol sürüm numarasını değiştirip yeni bir çıktı klasörü açın.
- `P0 val_predictions.csv eksik`: Aşama 7.1 notebook'unda P0 VAL çıkarımı üretildiyse yeri `results/stage7_quality/<dataset>/p0_baseline_val_predictions.csv`.
- **Aşama 9.1–9.3 `results/stage9_*` dosyalarına dokunulmaz.**
