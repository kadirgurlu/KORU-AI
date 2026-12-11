# KORU-AI v2 — Kontrollü Model Mimarisi Karşılaştırması

**Tarih:** 07.12.2026  
**Durum:** Hazırlık ve çalıştırılabilir deney kodu; **yeni model eğitimi yapılmadı, yeni başarı sonucu üretilmedi.**

## İlk hedef

Aynı **P0 / işlemsiz görüntüler** ve aynı eğitim-doğrulama ayrımlarıyla:
1. MobileNetV2 — v2 içinde yeniden eğitim (kontrol koşusu)
2. EfficientNet-B0 — aynı v2 protokolüyle eğitim

Karşılaştırmada **yalnızca mimari/pretrained ağırlık seti** değiştirilir. Pretrained ağırlık setleri mimariye özgü olduğu için bu, birebir yalnızca mimarinin etkisini izole eden bir deney değil, **model ailesi + ön eğitim** karşılaştırmasıdır. Eğitim metrikleri bunlardan tek başına nedensellik çıkarmaz.

**Önemli düzeltme:** KORU-AI Aşama 6'da zaten `sqrt(N/(C*n_class))` sınıf ağırlıklı Cross-EntropyLoss uygulanmıştı. Dolayısıyla bu pakette weighted CE yeni bir yenilik değildir. Aşama 6 düzeni korunur.

## Klasör yerleşimi (Windows / VS Code)

Arşivi **KORU-AI kök klasörüne** açın; sonuç bu olmalı:

```text
KORU-AI/
  splits/baseline_prepared/
    ham10000_train_manifest.csv
    ham10000_val_manifest.csv
    deepdrid_train_manifest.csv
    deepdrid_val_manifest.csv
  KORU_AI_v2_Baslangic/
    00_KORU_AI_v2_Baslangic.ipynb
    koru_v2_core.py
    README.md
    V2_PROTOCOL.md
```

Kodun varsayılan proje kökü, önceki notebook'ta kullanılan `C:\path\to\KORU-AI` yoludur. Farklıysa yalnızca notebook'un ilk hücresindeki `PROJECT_ROOT` değişkenini düzenleyin.

## Başlama (önerilen)

1. `00_KORU_AI_v2_Baslangic.ipynb` dosyasını VS Code'da açın. Eski proje için kullandığınız ve PyTorch/CUDA çalışan Python kernel'ini seçin.
2. **Yalnızca ön kontrol hücrelerini çalıştırın.** Çıktıda `status: PASS`, sınıf/split sayıları ve GPU bilgileri görünmeli.
3. Ön kontrol çıktısını birlikte yorumlayalım; sonra notebook'ta kapalı olan eğitim hücrelerini açıp sırasıyla önce MobileNetV2'yi, ardından EfficientNet-B0'ı başlatabiliriz.

### Terminalden alternatif ön kontrol

PowerShell'de `KORU_AI_v2_Baslangic` klasörüne geçtikten sonra:

```powershell
python koru_v2_core.py --project-root "C:\path\to\KORU-AI" --dataset ham10000 --task preflight
python koru_v2_core.py --project-root "C:\path\to\KORU-AI" --dataset deepdrid --task preflight
```

### Eğitim komutları (ön kontrol sonrasında)

```powershell
python koru_v2_core.py --project-root "C:\path\to\KORU-AI" --dataset ham10000 --task train --model mobilenet_v2 --seed 42
python koru_v2_core.py --project-root "C:\path\to\KORU-AI" --dataset ham10000 --task train --model efficientnet_b0 --seed 42
```

DeepDRiD'ye ancak HAM10000 deneyleri teknik olarak çalıştığında geçin. 4 GB GPU için deneysel seçenek:

```powershell
python koru_v2_core.py --project-root "C:\path\to\KORU-AI" --dataset deepdrid --task train --model efficientnet_b0 --seed 42 --batch-size 1 --accum-steps 2
```

*Not:* Batch 1 + gradient accumulation 2, batch 2 ile tam olarak eşdeğer **değildir** (özellikle BatchNorm davranışı). Karşılaştırma için DeepDRiD v2 MobileNetV2 kontrol koşusunu da **aynı** batch/accum ayarıyla eğitin. 512 px yine GPU belleğine sığmazsa kodu zorlayarak test çalıştırmayın; önce deney protokolünü iki model için 384 px olarak birlikte güncelleyin ve ayrı etiketleyin.

## Orijinal Aşama 6 ile korunmuş ortak parametreler

| Parametre | HAM10000 | DeepDRiD |
|---|---|---|
| Veri | Eski train/val manifestleri | Eski train/val manifestleri |
| Giriş | 224×224 | 512×512 |
| Etiket | `dx`: 7 sınıf | `label`: 5 sınıf |
| Gruplama | `lesion_id` | `patient_id` |
| Varsayılan batch | 8 | 2 |
| Head-only | 3 epoch | 3 epoch |
| Son 3 blok fine-tune | Maks. 12 epoch | Maks. 12 epoch |
| Head LR | 1e-3 | 1e-3 |
| Fine-tune LR | 1e-4 | 1e-4 |
| AdamW weight decay | 1e-4 | 1e-4 |
| Early stopping | 4 | 4 |
| Loss | sqrt sınıf ağırlıklı Cross-Entropy | sqrt sınıf ağırlıklı Cross-Entropy |
| Seçim metriği | Validation Macro F1 | Validation QWK |
| Veri artırma | Yok | Yok |
| Görüntü dönüşümü | Letterbox + ImageNet normalizasyonu | Letterbox + ImageNet normalizasyonu |

## Çıktıların yeri

- `results/koru_v2/preflight/{dataset}_preflight.json`
- `results/koru_v2/{dataset}/{model}_size..._batch..._acc..._seed.../config.json`
- Aynı yerde `training_history.csv`, `val_metrics.json`, `val_predictions.csv`, `val_classification_report.csv`, `val_confusion_matrix.csv`
- `models/koru_v2/{dataset}/{model}_size..._batch..._acc..._seed..._best.pt`

Tekrarlanan aynı deney koşusuna üzerine yazma engeli konulmuştur. Aynı koşuyu tekrar çalıştırmak isterseniz **yeni seed** veya farklı isimlendirilmiş koşu kullanın; saklanmış çıktıları koruyun.

## Yöntemsel uyarılar

- Kod **test** CSV'lerini, test görüntülerini ve Aşama 9.2 sonuçlarını **hiç okumaz**.
- Önceki test skorları zaten biliniyor. O nedenle yeni v2 deneylerinin ileride aynı test üzerinde raporlanması **bağımsız, tamamen kör değerlendirme** sayılamaz; daha sağlam sonuç için yeni dış doğrulama/kaynak veya daha önceden tanımlı sınanabilir protokol gerekir.
- Bu aşama **tek seed pilot karşılaştırmasıdır**. İyileşme iddiası için çoklu seed / grup bazlı çapraz doğrulama, sınıf bazlı recall, kalibrasyon ve uzman değerlendirmesi gereklidir.
- İmajnet ağırlıklarını ilk çalıştırmada `torchvision` internetten indirebilir.
- Mevcut Python kernel'inde PyTorch, torchvision, numpy, pandas, scikit-learn, Pillow ve Jupyter bulunmalı. GPU desteği yoksa **rastgele PyTorch yeniden kurmayın**; önce `preflight` çıktılarını değerlendirin.

## Sonraki aşamalar (henüz uygulanmadı)

1. Aynı iki modelin adil kontrollü karşılaştırması; farklı seed'lerle tekrarı.
2. HAM10000 için focal loss / balanced sampler **ayrı ablation**; iki müdahaleyi aynı anda değiştirmeden.
3. DeepDRiD için ordinal maliyet ve Moderate+/Severe+ hata analizi.
4. KORU-AI yönlendirme için yalnızca geliştirme verisinden eğitilen/calibre edilen seçici; sıfır yeni test bazlı ayar.
