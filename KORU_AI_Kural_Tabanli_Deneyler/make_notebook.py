from pathlib import Path
import nbformat as nbf

out=Path(__file__).resolve().parent/'00_KORU_Kural_Deneyleri.ipynb'
nb=nbf.v4.new_notebook()
c=[]
def md(s): c.append(nbf.v4.new_markdown_cell(s))
def code(s): c.append(nbf.v4.new_code_cell(s))
md('''# KORU-AI — Deterministik kalite bayrakları / Aşama K1

**Danışman önerisi:** Mevcut 5 kalite ölçümünü sağlamlaştır, aşırı parlaklık, lokal parlama, renk sapması, ROI/kadraj ve çoklu bayrak kararlarını ekle. HAM10000 ve DeepDRiD'yi ayrı değerlendir.

**Kapsam:** Train+VAL teknik ölçüm ve yalnız önceden kaydedilmiş **VAL** sınıflandırıcı tahminlerini kullanarak keşifsel kural karşılaştırması. **Yeni model eğitimi, GPU çıkarımı ve TEST kullanımı yoktur.**

**Başlamadan önce:** Eski model eğitimi hücrelerini kapalı tutun. Önce *envanter* hücrelerini çalıştırın. Sonraki hücrelerde `RUN = True` yalnız tek görev için açılır. Eski sonuçların hiçbirinin üzerine yazılmayacak.
''')
code(r'''from pathlib import Path
import sys, subprocess
from IPython.display import display, Image

PROJECT_ROOT = Path(r"C:\path\to\KORU-AI")
SCRIPT = PROJECT_ROOT / "KORU_AI_Kural_Tabanli_Deneyler" / "koru_rules.py"
assert PROJECT_ROOT.is_dir(), f"Proje klasörü yok: {PROJECT_ROOT}"
assert SCRIPT.is_file(), f"Deney scripti yok: {SCRIPT}"
print("Python:", sys.version.split()[0], "| Script:", SCRIPT)

def run(dataset, task):
    cmd = [sys.executable, '-u', str(SCRIPT), '--project-root', str(PROJECT_ROOT),
           '--dataset', dataset, '--task', task]
    print('\n>>>', ' '.join(cmd), flush=True)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, errors='replace', bufsize=1)
    for line in p.stdout:
        print(line.rstrip(), flush=True)
    rc = p.wait()
    if rc: raise RuntimeError(f'{dataset}/{task}: çalışma hatası (exit={rc})')
    print('TAMAM:',dataset,task)
''')
md('## 1 — Ön kontroller (eğitim yok, görüntü işleme yok)\nHAM10000 ve DeepDRiD için ayrımlar ile daha önce kaydedilmiş VAL tahminlerini kontrol eder.')
code("run('ham10000', 'inventory')")
code("run('deepdrid', 'inventory')")
md('## 2 — HAM10000: 6.981 TRAIN + 1.532 VAL kalite özellikleri\nBu işlem tüm görüntüleri **yalnız 256 px teknik ölçüm** amacıyla okur. Test açılmaz. CPU ile çalışır.')
code("RUN = False  # İlk iki envanter kontrolünü gördükten sonra True yapın.\nif RUN: run('ham10000','extract')\nelse: print('HAM10000 özellik çıkarımı kapalı.')")
md('### HAM10000: yalnız TRAIN üzerinden eşikler (eski tabloyla karşılaştırma)')
code("RUN = False\nif RUN: run('ham10000','thresholds')\nelse: print('HAM10000 eşik çıkarımı kapalı.')")
md('### HAM10000: kalite bayrakları ve çakışmalar')
code("RUN = False\nif RUN: run('ham10000','flags')\nelse: print('HAM10000 kalite bayrağı hesabı kapalı.')")
md('### HAM10000: örnek görüntüler ve ROI teknik kontrol (isteğe bağlı)')
code("RUN = False\nif RUN:\n    run('ham10000','qc')\n    fp=PROJECT_ROOT/'results/koru_deterministic_rules/ham10000/quality_flag_examples_val.png'\n    display(Image(filename=str(fp), width=850))\nelse: print('HAM10000 QC paneli kapalı.')")
md('### HAM10000: K0–K3 VAL politika karşılaştırması\nModel eğitilmez. Eski Stage6 ve Stage7 **val_predictions.csv** dosyalarındaki kayıtlı tahminler kullanılır. Önceden seçilmiş modellerin aynı VAL ile araştırılması bağımsız doğrulama değildir.')
code("RUN = False\nif RUN: run('ham10000','evaluate')\nelse: print('HAM10000 politika analizi kapalı.')")
md('### HAM10000: eşleştirilmiş lezyon-grup bootstrap (isteğe bağlı)\nBu istatistiksel aralıklar, VAL daha önce model seçiminde kullanıldığı için yalnız **keşifsel** yorumlanır.')
code("RUN = False\nif RUN: run('ham10000','bootstrap')\nelse: print('HAM10000 bootstrap kapalı.')")
md('## 3 — DeepDRiD: 952 TRAIN + 237 VAL teknik ölçüm\nHAM10000 işlemleri bittikten sonra ilerleyin. DR retina görüntüleri için ROI ve hasta bazlı ayrım farklıdır.')
code("RUN = False\nif RUN: run('deepdrid','extract')\nelse: print('DeepDRiD özellik çıkarımı kapalı.')")
md('### DeepDRiD: train-only kalite eşikleri')
code("RUN = False\nif RUN: run('deepdrid','thresholds')\nelse: print('DeepDRiD eşik çıkarımı kapalı.')")
md('### DeepDRiD: bayrak dağılımları ve çakışma analizi')
code("RUN = False\nif RUN: run('deepdrid','flags')\nelse: print('DeepDRiD bayrak üretimi kapalı.')")
md('### DeepDRiD: ROI ve kalite örnekleri (isteğe bağlı)')
code("RUN = False\nif RUN:\n    run('deepdrid','qc')\n    fp=PROJECT_ROOT/'results/koru_deterministic_rules/deepdrid/quality_flag_examples_val.png'\n    display(Image(filename=str(fp), width=850))\nelse: print('DeepDRiD QC paneli kapalı.')")
md('### DeepDRiD: K0–K3 VAL politika karşılaştırması')
code("RUN = False\nif RUN: run('deepdrid','evaluate')\nelse: print('DeepDRiD politika analizi kapalı.')")
md('### DeepDRiD: eşleştirilmiş hasta-grup bootstrap (isteğe bağlı)')
code("RUN = False\nif RUN: run('deepdrid','bootstrap')\nelse: print('DeepDRiD bootstrap kapalı.')")
md('## 4 — Sonuçları yan yana aç\nHer iki veri setinde `evaluate` tamamlandıktan sonra bu hücreyi çalıştırın.')
code('''import pandas as pd
for ds in ['ham10000','deepdrid']:
    fp=PROJECT_ROOT/'results'/'koru_deterministic_rules'/ds/'policy_metrics_val.csv'
    if fp.is_file():
        print('\\n###',ds.upper(),'— VAL (TEST DEĞİL)')
        display(pd.read_csv(fp).round(4))
    else:
        print(ds,': Henüz policy_metrics_val.csv oluşturulmadı.')
''')
md('''## 5 — Nasıl yorumlamalıyız?

- **İlk kontrol:** 5 bayrak için yeni TRAIN eşikleri önceki değerlere yakın mı? Gürültü float32 sürümünün eski 8-bit sınırıyla **aynı sayı olması gerekmez**.
- **İkinci kontrol:** Bayrakların VAL görülme oranları ve çakışmaları ne kadar? `flag_multiple` yüksekse K2 ve K3 farkı önem kazanır.
- **Üçüncü kontrol:** HAM Macro F1 + melanom recall, DR QWK + Moderate+/Severe+ recall birlikte değişiyor mu? `wrong_to_correct` kadar `correct_to_wrong` da kritik.
- **Dördüncü kontrol:** Kalite uyarısı oranları (`review_rate`) çok yüksek mi? Bu oran klinik kalite tanısı değil, teknik uyarıdır.
- **Sınır:** Val daha önce model/parametre seçimi için kullanılmıştır; burada çıkan sonuçlar *keşifseldir*, başarı/üstünlük doğrulaması değildir. Eski test setine yeniden bakarak yeni karar seçmeyin.
''')
nb.cells=c
nb.metadata={'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'},
             'language_info':{'name':'python','pygments_lexer':'ipython3'}}
nbf.write(nb,out)
print('notebook generated:',out,'cells:',len(c))
