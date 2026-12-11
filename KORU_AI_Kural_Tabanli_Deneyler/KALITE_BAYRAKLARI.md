# KORU-AI — Kalite Bayrağı Sözlüğü ve Denenecek Kararlar

Bu liste **deney protokolü adayları**dır. Doğru tanı, doktor düzeyi karar veya istatistiksel üstünlük iddiası değildir. Sayısal eşikler yalnız eğitimden hesaplanır; mevcut beş eski eşik kontrol çıktısında yan yana gösterilir.

| Bayrak | Ölçüm/koşul (ROI üzerinde) | Eşik kaynağı | K2'daki deterministik karar |
|---|---|---|---|
| Düşük kontrast | LAB L'de P90−P10 ≤ train P20 | TRAIN, P20 | HAM CLAHE P1; DR CLAHE P2 |
| Karanlık | LAB L medyanı ≤ train P20 | TRAIN, P20 | Illumination P1 |
| Düzensiz aydınlatma | ROI normalize sigma=18 Gaussian L haritasında P90−P10 ≥ train P80 | TRAIN, P80 | Illumination P1 |
| Bulanıklık adayı | Gri Laplasyen varyansı ≤ train P20 | TRAIN, P20 | Sharpening P1 adayı, veri kaybını geri getirmez |
| Gürültü adayı | Float32 gri 3×3 median artığı (düşük gradyan ROI'de) P75 ≥ train P80 | TRAIN, P80 | Median P1 adayı |
| Aşırı parlak | LAB L P95 ≥ train P80 **ve** L≥245 oranı ≥ train P80, oran sıfırdan büyük | TRAIN, P80 | Gamma D1 karartma adayı |
| Lokal parlama | HSV V≥245, S≤38 bağlantılı bölgeler ≥ 0.04% ROI ve oran ≥ train P90 | TRAIN, P90 | P0 + kalite incelemesi |
| Renk sapması | Görüntü LAB a,b medyanının TRAIN medyan referansından Öklid uzaklığı ≥ P90 | TRAIN, P90 | HAM Color Norm P1; DR Color Norm P2 |
| ROI/kadraj | DR ROI oranı ≤ train P10 veya kenar teması ≥ train P90; HAM siyah dış kenar oranı ≥ train P90 | TRAIN, P10/P90 | P0 + kalite incelemesi |
| Çoklu bayrak | En az iki teknik bayrak etkin | Mantıksal `n_flags≥2` | K2: tek rota için öncelik kuralı; K3: P0 + inceleme |

**K2 öncelik:** (ROI veya parlama) → aşırı parlak → gürültü → düzensiz aydınlatma → karanlık → düşük kontrast → bulanıklık → renk sapması → varsayılan. 

**K3:** ROI/parlama veya çoklu bayrak → P0 ve `review`. Tek bayrakta tek model. Bayraksız → P0.

**DeepDRiD için 'görüntü' ve 'hasta' ayrımı:** Kalite bayrakları görüntü düzeyinde; eğitim/doğrulama ayrımı `patient_id` düzeyinde. DR sınıf skoru yalnız 0–4 sıralı evrelere göre hesaplanır.

**Teknik dikkat:** ROI alanı HAM'de önceki gibi ortadaki %90'lık dikdörtgen olarak alınır; HAM ROI oranının kendisi bu nedenle kalite ölçütü sayılmaz. Retina ROI'si en büyük fundus bileşeninden çıkartılır; hatalı ROI sonucu kalite incelemesi gerektirir. Gürültü ve parlama ölçümleri gerçek lezyon/retina patolojileriyle karışabilir, bu yüzden klinik anotasyon değildir.
