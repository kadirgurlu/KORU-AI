#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""KORU-AI | Deterministik kalite bayrakları ve VAL-only politika deneyleri.

Bu betik ASLA test manifesti, test resmi, eski Stage9 dosyası veya model checkpoint'i okumaz.
Eski stage6/stage7 val_predictions.csv dosyalarini salt-okunur kullanir.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import platform
from pathlib import Path
from datetime import datetime, timezone

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             cohen_kappa_score, confusion_matrix, recall_score)

VERSION = "1.0.0"
CLASSES = {
    'ham10000': ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc'],
    'deepdrid': [0, 1, 2, 3, 4],
}
GROUPS = {'ham10000': 'lesion_id', 'deepdrid': 'patient_id'}
LABELS = {'ham10000': 'dx', 'deepdrid': 'label'}
EXPECTED = {'ham10000': (6981, 1532), 'deepdrid': (952, 237)}
# Sadece önceki kullanici tablosu ile karşılaştırma içindir, yeni kurallara uygulanmaz.
LEGACY_USER = {
    'ham10000': {'contrast_low': 36, 'dark_low': 153, 'uneven_high': 51.34, 'blur_low': 414.44, 'noise_high': 3},
    'deepdrid': {'contrast_low': 64, 'dark_low': 84.2, 'uneven_high': 88.25, 'blur_low': 122.33, 'noise_high': 1},
}
FEATURE_KEYS = ['brightness', 'contrast', 'illumination_spread', 'sharpness', 'noise_float',
                'p95_L', 'highlight_fraction', 'glare_ratio', 'lab_a_median',
                'lab_b_median', 'tile_contrast_p25', 'roi_fraction',
                'border_dark_fraction', 'roi_border_touch_fraction']
FLAG_NAMES = ['low_contrast', 'dark', 'uneven', 'blur', 'noise',
              'overexposed', 'glare', 'color_shift', 'roi_issue']


def now():
    return datetime.now(timezone.utc).isoformat()


def hash_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def dump_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def paths(root: Path, dataset: str):
    out = root / 'results' / 'koru_deterministic_rules' / dataset
    return {'manifest': root / 'splits' / 'baseline_prepared', 'output': out,
            'train_features': out / 'train_quality_features.csv',
            'val_features': out / 'val_quality_features.csv',
            'thresholds': out / 'train_only_thresholds_v1.json',
            'train_flags': out / 'train_quality_flags.csv',
            'val_flags': out / 'val_quality_flags.csv'}


def manifest(root, dataset, split):
    assert split in ('train','val'), 'TEST erişimi bu kodda yasaktır.'
    fp = root / 'splits' / 'baseline_prepared' / f'{dataset}_{split}_manifest.csv'
    if not fp.is_file():
        raise FileNotFoundError(f'Manifest bulunamadı: {fp}')
    df = pd.read_csv(fp, dtype={'image_id': str, GROUPS[dataset]: str})
    needed = {'image_id', 'image_path', LABELS[dataset], GROUPS[dataset]}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f'{fp.name}: eksik sütunlar: {missing}')
    if df.image_id.isna().any() or df.image_id.duplicated().any():
        raise ValueError(f'{split}: image_id boş veya tekrarlı.')
    if df[GROUPS[dataset]].isna().any():
        raise ValueError(f'{split}: grup kimliği boş.')
    allowed = CLASSES[dataset]
    if dataset == 'ham10000':
        if not df.dx.isin(allowed).all(): raise ValueError('HAM10000 dx etiketi tanımsız.')
        df['target'] = df.dx.map({x:i for i,x in enumerate(allowed)}).astype(int)
    else:
        df['target'] = pd.to_numeric(df.label, errors='raise').astype(int)
        if not df.target.isin(allowed).all(): raise ValueError('DeepDRiD label beklenen 0..4 dışında.')
    return df, fp


def check_splits(root, dataset):
    train, tp = manifest(root, dataset, 'train')
    val, vp = manifest(root, dataset, 'val')
    common = set(train[GROUPS[dataset]]) & set(val[GROUPS[dataset]])
    if common: raise ValueError(f'GRUP SIZINTISI: Train/val grupları ortak: {list(common)[:5]}')
    if set(train.image_id) & set(val.image_id): raise ValueError('Görüntü ID sızıntısı var.')
    expected_train, expected_val = EXPECTED[dataset]
    if (len(train), len(val)) != (expected_train, expected_val):
        raise ValueError(f'Beklenen split {(expected_train, expected_val)}, mevcut {(len(train),len(val))}. Devam edilmedi.')
    return train, val, {'train_manifest_sha256': hash_file(tp), 'val_manifest_sha256': hash_file(vp),
                        'train_images': len(train), 'val_images': len(val),
                        'train_groups': int(train[GROUPS[dataset]].nunique()),
                        'val_groups': int(val[GROUPS[dataset]].nunique())}


def image_file(root: Path, value: str):
    v = Path(str(value))
    if v.is_file(): return v
    if not v.is_absolute():
        q = root / v
        if q.is_file(): return q
    raise FileNotFoundError(f'Görüntü bulunamadı: {v}')


def read_image(path: Path, max_size=256):
    # IMREAD_REDUCED_COLOR_4 orijinal Aşama 7 kalite ön işleme dizisine uyumludur.
    raw = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(raw, cv2.IMREAD_REDUCED_COLOR_4)
    if img is None: img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if img is None: raise OSError(f'Açılamayan görüntü: {path}')
    h, w = img.shape[:2]
    factor = min(1., max_size / max(h,w))
    if factor < 1:
        img = cv2.resize(img, (max(16,int(w*factor)), max(16,int(h*factor))),
                         interpolation=cv2.INTER_AREA)
    return img


def roi_mask(img, dataset):
    h,w = img.shape[:2]
    if dataset == 'ham10000':
        # Orijinal Stage7 merkezi %90 ROI: koyu lezyonu yanlışlıkla dışlamaz.
        mask = np.zeros((h,w), dtype=bool)
        mask[int(h*.05):max(int(h*.95),int(h*.05)+1),
             int(w*.05):max(int(w*.95),int(w*.05)+1)] = True
        return mask, mask.copy(), True
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    fg = (gray > 15).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9))
    fg = cv2.morphologyEx(fg,cv2.MORPH_CLOSE,k)
    count, lab, stats, _ = cv2.connectedComponentsWithStats(fg, 8)
    if count > 1:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        fg = (lab == largest).astype(np.uint8)
    raw_roi = fg.astype(bool)
    fg = cv2.erode(fg,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7)))
    mask = fg.astype(bool)
    valid = int(mask.sum()) >= .12*h*w
    return mask, raw_roi, valid


def feature_vector(img, dataset):
    h,w = img.shape[:2]
    mask, raw_roi, valid = roi_mask(img, dataset)
    if not valid or mask.sum() < 100:
        return {'roi_valid':False, **{k:float('nan') for k in FEATURE_KEYS}}
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    L = lab[:,:,0].astype(np.float32)
    A = lab[:,:,1].astype(np.float32)
    B = lab[:,:,2].astype(np.float32)
    gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY).astype(np.float32)
    contrast = float(np.percentile(L[mask],90)-np.percentile(L[mask],10))
    brightness = float(np.median(L[mask]))
    sharpness = float(np.var(cv2.Laplacian(gray,cv2.CV_32F,ksize=3)[mask]))
    # Kaynak Stage7: mask-normalized Gaussian illumination map; sigma=18.
    v = mask.astype(np.float32)
    lm = cv2.GaussianBlur(L*v,(0,0),sigmaX=18)
    wt = cv2.GaussianBlur(v,(0,0),sigmaX=18)
    local_l = lm / np.maximum(wt, .02)
    spread = float(np.percentile(local_l[mask],90)-np.percentile(local_l[mask],10))
    # v2 continuous float residual: kuantalama ve patoloji ile karışma uyarısı README'de.
    gray_float = cv2.cvtColor(img.astype(np.float32),cv2.COLOR_BGR2GRAY)
    med = cv2.medianBlur(gray_float, 3)
    residual = np.abs(gray_float-med)
    gx = cv2.Sobel(gray_float, cv2.CV_32F, 1,0,ksize=3)
    gy = cv2.Sobel(gray_float, cv2.CV_32F, 0,1,ksize=3)
    grad = cv2.magnitude(gx,gy)
    quiet = mask & (grad <= np.percentile(grad[mask],60))
    nv = residual[quiet] if int(quiet.sum())>30 else residual[mask]
    noise = float(np.percentile(nv,75))
    # Yeni teknik bayrakların ölçümleri (tıbbî anotasyon değildir).
    p95_l = float(np.percentile(L[mask],95))
    highlight_frac = float(np.mean(L[mask]>=245))
    hsv = cv2.cvtColor(img,cv2.COLOR_BGR2HSV)
    candidate = ((hsv[:,:,2]>=245)&(hsv[:,:,1]<=38)&mask).astype(np.uint8)
    ncomps, components, stat, _ = cv2.connectedComponentsWithStats(candidate,8)
    glare_pixels = 0
    min_area = max(6,int(mask.sum()*.0004))
    for j in range(1,ncomps):
        if stat[j,cv2.CC_STAT_AREA] >= min_area:
            glare_pixels += int(stat[j,cv2.CC_STAT_AREA])
    glare_ratio = float(glare_pixels/max(1,mask.sum()))
    # Lokal kontrast: küçük hücrelerin P25 kontrastı (4x4), dış kadraj hariç.
    local = []
    for yy in np.array_split(np.arange(h),4):
        for xx in np.array_split(np.arange(w),4):
            part = L[np.ix_(yy,xx)]
            pm = mask[np.ix_(yy,xx)]
            if pm.sum() >= 30 and pm.mean() >= .35:
                local.append(float(np.percentile(part[pm],90)-np.percentile(part[pm],10)))
    tile_p25 = float(np.percentile(local,25)) if local else float('nan')
    border = np.zeros((h,w),dtype=bool)
    dy,dx = max(1,int(h*.03)),max(1,int(w*.03))
    border[:dy,:]=True; border[-dy:,:]=True
    border[:,:dx]=True; border[:,-dx:]=True
    border_dark = float(np.mean(gray[border]<=5))
    roi_border_touch = float((raw_roi&border).sum()/max(1,int(raw_roi.sum())))
    return {'roi_valid':True, 'brightness':brightness, 'contrast':contrast,
            'illumination_spread':spread, 'sharpness':sharpness, 'noise_float':noise,
            'p95_L':p95_l,'highlight_fraction':highlight_frac,'glare_ratio':glare_ratio,
            'lab_a_median':float(np.median(A[mask])),
            'lab_b_median':float(np.median(B[mask])),
            'tile_contrast_p25':tile_p25,'roi_fraction':float(mask.mean()),
            'border_dark_fraction':border_dark,
            'roi_border_touch_fraction':roi_border_touch}


def extract(root: Path, dataset: str):
    train,val, audit = check_splits(root,dataset)
    ps = paths(root,dataset)
    ps['output'].mkdir(parents=True, exist_ok=True)
    for split, df in [('train',train),('val',val)]:
        outfile = ps[f'{split}_features']
        if outfile.exists(): raise FileExistsError(f'Üzerine yazma engellendi: {outfile}')
        rows = []
        for i, r in enumerate(df.itertuples(index=False),1):
            f = image_file(root,r.image_path)
            data = feature_vector(read_image(f), dataset)
            rows.append({'image_id':str(r.image_id), GROUPS[dataset]:str(getattr(r,GROUPS[dataset])),
                         'target':int(r.target), **data})
            if i%250 == 0 or i == len(df): print(f'{dataset} {split}: {i}/{len(df)}',flush=True)
        pd.DataFrame(rows).to_csv(outfile, index=False)
        print('Kaydedildi:',outfile,flush=True)
    dump_json(ps['output']/'extraction_integrity.json', {'status':'FEATURES_COMPLETE',
        'dataset':dataset,'created_utc':now(),'code_version':VERSION,'resolution_max':256,
        'roi_method':'Stage7 central ROI / Stage7 largest fundus + eroded ROI',
        'uses_test':False,'uses_training_labels_for_threshold':False,
        'cv2':cv2.__version__,'numpy':np.__version__,'python':platform.python_version(),**audit})


def quant(s, q):
    values = pd.to_numeric(s,errors='coerce').to_numpy(dtype=float)
    values=values[np.isfinite(values)]
    if len(values)<10: raise ValueError(f'Eşik için en az 10 geçerli eğitim ölçümü gerekli ({len(values)}).')
    return float(np.quantile(values,q))


def calculate_thresholds(root: Path, dataset: str):
    ps = paths(root,dataset)
    if ps['thresholds'].exists(): raise FileExistsError('Eşik dosyası mevcut: üzerine yazma engeli.')
    if not ps['train_features'].exists() or not ps['val_features'].exists():
        raise FileNotFoundError('Önce extract adımını çalıştırın.')
    train = pd.read_csv(ps['train_features'])
    if (train.roi_valid==True).sum() < 10: raise ValueError('Geçerli ROI ölçümü yetersiz.')
    ab = {'a':float(train.lab_a_median.median()), 'b':float(train.lab_b_median.median())}
    train['color_distance'] = np.hypot(train.lab_a_median-ab['a'],train.lab_b_median-ab['b'])
    t = {
        'contrast_low':quant(train.contrast,.20),
        'dark_low':quant(train.brightness,.20),
        'uneven_high':quant(train.illumination_spread,.80),
        'blur_low':quant(train.sharpness,.20),
        'noise_high':quant(train.noise_float,.80),
        'overbright_p95_high':quant(train.p95_L,.80),
        'overbright_highlight_high':quant(train.highlight_fraction,.80),
        'glare_high':quant(train.glare_ratio,.90),
        'color_shift_high':quant(train.color_distance,.90),
        'local_contrast_low':quant(train.tile_contrast_p25,.20),
        'roi_fraction_low':quant(train.roi_fraction,.10),
        'roi_border_touch_high':quant(train.roi_border_touch_fraction,.90),
        'border_dark_high':quant(train.border_dark_fraction,.90),
    }
    record = {'dataset':dataset,'status':'TRAIN_ONLY_THRESHOLDS','created_utc':now(),
              'thresholds':t,'color_center_LAB_opencv':ab,
              'quantile_policy':{'low':.20,'high':.80,'rare_high':.90,'rare_low':.10},
              'legacy_supplied_for_comparison_only':LEGACY_USER[dataset],
              'noise_warning':'Eski 8bit noise eşiği yeni float32 gürültü özelliğine aktarılmıyor.',
              'metrics_warning':'Kalite vekilleri klinik görüntü kalitesi / tanısal güvenlilik kanıtı değildir.',
              'train_features_sha256':hash_file(ps['train_features']),
              'code_version':VERSION,'test_used':False}
    dump_json(ps['thresholds'],record)
    comp = pd.DataFrame([{'measure':k,'old_user_supplied':LEGACY_USER[dataset].get(k,np.nan),
                          'new_train_only':v,'same_definition':k!='noise_high'} for k,v in t.items()])
    comp.to_csv(ps['output']/'legacy_vs_new_thresholds.csv',index=False)
    print('Eşikler eğitim görüntülerinden hesaplandı:',ps['thresholds'])
    print(comp.to_string(index=False))


def apply_flags(frame:pd.DataFrame, rec:dict, dataset:str):
    df = frame.copy()
    t = rec['thresholds']; ab = rec['color_center_LAB_opencv']
    df['color_distance'] = np.hypot(df.lab_a_median-ab['a'],df.lab_b_median-ab['b'])
    # Sık görülen sıfır eşiği: örn. train'in %90'ında parlama oranı=0 ise
    # hiçbir görüntü 'glare>=0' diye yanlış bayraklanmaz.
    def pos_hi(series, threshold): return (series > 0) & (series >= threshold)
    ok = df.roi_valid.astype(bool)
    df['flag_low_contrast'] = ok & (df.contrast <= t['contrast_low'])
    df['flag_dark'] = ok & (df.brightness <= t['dark_low'])
    df['flag_uneven'] = ok & (df.illumination_spread >= t['uneven_high'])
    df['flag_blur'] = ok & (df.sharpness <= t['blur_low'])
    df['flag_noise'] = ok & pos_hi(df.noise_float, t['noise_high'])
    df['flag_overexposed'] = ok & (df.p95_L >= t['overbright_p95_high']) & pos_hi(df.highlight_fraction,t['overbright_highlight_high'])
    df['flag_glare'] = ok & pos_hi(df.glare_ratio,t['glare_high'])
    df['flag_color_shift'] = ok & pos_hi(df.color_distance, t['color_shift_high'])
    if dataset=='deepdrid':
        df['flag_roi_issue'] = (~ok) | (df.roi_fraction <= t['roi_fraction_low']) | pos_hi(df.roi_border_touch_fraction,t['roi_border_touch_high'])
    else:
        df['flag_roi_issue'] = (~ok) | pos_hi(df.border_dark_fraction,t['border_dark_high'])
    # Tek bir bayrak için birden fazla alt koşul olabilir. Çoklu sayımda sadece bayrak adetleri.
    flagcols = ['flag_'+x for x in FLAG_NAMES]
    df['n_flags'] = df[flagcols].sum(axis=1).astype(int)
    df['flag_multiple'] = df.n_flags>=2
    df['active_flags'] = df[flagcols].apply(lambda row: ','.join(c.removeprefix('flag_') for c in flagcols if bool(row[c])),axis=1)
    return df


def flags(root:Path,dataset:str):
    ps=paths(root,dataset)
    if not ps['thresholds'].is_file(): raise FileNotFoundError('Önce thresholds adımını çalıştırın.')
    rec=json.loads(ps['thresholds'].read_text(encoding='utf-8'))
    source_hash=hash_file(ps['train_features'])
    if source_hash!=rec['train_features_sha256']: raise ValueError('Eşiklerin kaynak eğitim özellikleri değişmiş.')
    for split in ['train','val']:
        outfile=ps[f'{split}_flags']
        if outfile.exists(): raise FileExistsError(f'Üzerine yazma engeli: {outfile}')
        data=apply_flags(pd.read_csv(ps[f'{split}_features'],dtype={'image_id':str,GROUPS[dataset]:str}),rec,dataset)
        data.to_csv(outfile,index=False)
        print(split,'flag dağılımı:',{x:int(data['flag_'+x].sum()) for x in FLAG_NAMES+['multiple']})
    df=pd.read_csv(ps['val_flags'])
    cols=['flag_'+n for n in FLAG_NAMES]
    overlap=df[cols].astype(int).T.dot(df[cols].astype(int))
    overlap.to_csv(ps['output']/'val_flag_overlap_counts.csv')
    summary=pd.DataFrame({'flag':FLAG_NAMES,
                          'n_val':[int(df['flag_'+n].sum()) for n in FLAG_NAMES]})
    summary['pct_val']=summary.n_val/len(df)*100
    summary.to_csv(ps['output']/'val_flag_summary.csv',index=False)
    print('Kaydedildi:', ps['val_flags'])


def model_registry(root,dataset):
    # Aşama 7.1 P0 val kaydı ve Aşama 6 belirli model val tahminleri.
    out=root/'results'
    def p(method,level): return out/f'stage6_{method}'/dataset/level.lower()/'val_predictions.csv'
    registry={
        'p0': out/'stage7_quality'/dataset/'p0_baseline_val_predictions.csv',
        'clahe_p1':p('clahe','p1'),
        'clahe_p2':p('clahe','p2'),
        'illum_p1':p('illumination','p1'),
        'median_p1':p('median','p1'),
        'sharpen_p1':p('sharpening','p1'),
        'gamma_d1':p('gamma','d1'),
        'color_p1':p('color_normalization','p1'),
        'color_p2':p('color_normalization','p2'),
    }
    return registry


def inventory(root:Path,dataset:str):
    train,val,audit=check_splits(root,dataset)
    print('DATA:', dataset,'|',audit)
    print('VAL kaynak tahmin dosyaları (eski Stage 6/7):')
    for name, p in model_registry(root,dataset).items():
        print(f'  {name:15} {"MEVCUT" if p.is_file() else "EKSİK"} {p}')
    print('TEST dosyası KESİNLİKLE okunmadı.')


def selection(row,policy,dataset):
    fixed = 'color_p1' if dataset=='ham10000' else 'clahe_p2'
    contrast = 'clahe_p1' if dataset=='ham10000' else 'clahe_p2'
    color='color_p1' if dataset=='ham10000' else 'color_p2'
    if policy=='K0_P0': return 'p0','baseline'
    if policy=='K0_Fixed': return fixed,'fixed'
    if policy=='K1_ThreeRoutes':
        if row['flag_dark']: return 'illum_p1','dark'
        if row['flag_low_contrast']: return contrast,'low_contrast'
        return fixed,'global'
    if policy=='K2_Extended':
        # TEK seçim; birden fazla filtre üst üste uygulanmaz.
        if row['flag_roi_issue'] or row['flag_glare']:
            return 'p0','review_roi_or_glare'
        priorities=[('overexposed','gamma_d1'), ('noise','median_p1'),
                    ('uneven','illum_p1'),('dark','illum_p1'),
                    ('low_contrast',contrast),('blur','sharpen_p1'),
                    ('color_shift',color)]
        for f,model in priorities:
            if row['flag_'+f]: return model,f
        return ('p0' if dataset=='ham10000' else fixed),'clean'
    if policy=='K3_Conservative':
        if row['flag_roi_issue'] or row['flag_glare'] or row['flag_multiple']:
            return 'p0','review_or_multiple'
        priorities=[('dark','illum_p1'),('low_contrast',contrast),
                    ('uneven','illum_p1'), ('noise','median_p1'),
                    ('overexposed','gamma_d1'),('blur','sharpen_p1'),
                    ('color_shift',color)]
        for f,model in priorities:
            if row['flag_'+f]: return model,'one_'+f
        return 'p0','clean'
    raise ValueError(f'Politika tanımsız: {policy}')

POLICIES=['K0_P0','K0_Fixed','K1_ThreeRoutes','K2_Extended','K3_Conservative']


def calc_metrics(y,p,dataset):
    labels=list(range(len(CLASSES[dataset])))
    y=np.asarray(y,dtype=int);p=np.asarray(p,dtype=int)
    ret={'n_images':int(len(y)), 'accuracy':float(accuracy_score(y,p)),
         'balanced_accuracy':float(balanced_accuracy_score(y,p)),
         'macro_f1':float(f1_score(y,p,labels=labels,average='macro',zero_division=0))}
    if dataset=='ham10000':
        mel=CLASSES[dataset].index('mel')
        ret['melanoma_recall']=float(recall_score(y==mel,p==mel,zero_division=0))
        ret['melanoma_false_negatives']=int(((y==mel)&(p!=mel)).sum())
    else:
        q=float(cohen_kappa_score(y,p,labels=labels,weights='quadratic'))
        ret['qwk']=q if np.isfinite(q) else None
        ret['moderate_plus_recall']=float(recall_score(y>=2,p>=2,zero_division=0))
        ret['severe_plus_recall']=float(recall_score(y>=3,p>=3,zero_division=0))
        ret['large_grade_error_rate']=float(np.mean(np.abs(y-p)>=2))
    return ret


def load_predictions(fp,truth,dataset):
    pred=pd.read_csv(fp,dtype={'image_id':str})
    if not {'image_id','target','prediction'}.issubset(pred.columns):
        raise ValueError(f'Sütun eksik: {fp}')
    if len(pred)!=len(truth) or pred.image_id.duplicated().any():
        raise ValueError(f'Satır sayısı veya ID tekrarı hatası: {fp}')
    if set(pred.image_id)!=set(truth.image_id):
        raise ValueError(f'VAL görüntü ID seti uyuşmuyor: {fp}')
    joined=truth[['image_id','target']].merge(pred[['image_id','target','prediction']],on='image_id',
                       suffixes=('_ref','_stored'),validate='one_to_one')
    if not (joined.target_ref.astype(int)==joined.target_stored.astype(int)).all():
        raise ValueError(f'GERÇEK ETİKET uyuşmazlığı: {fp}')
    return joined.set_index('image_id').reindex(truth.image_id).prediction.astype(int).to_numpy()


def evaluate(root,dataset):
    train,val,audit=check_splits(root,dataset)
    ps=paths(root,dataset)
    if not ps['val_flags'].is_file(): raise FileNotFoundError('Önce flags adımını çalıştırın.')
    fl=pd.read_csv(ps['val_flags'],dtype={'image_id':str})
    val=val[['image_id',GROUPS[dataset],'target']].merge(fl.drop(columns=['target',GROUPS[dataset]],errors='ignore'),
              on='image_id',validate='one_to_one')
    if len(val)!=audit['val_images'] or val[['image_id','target','roi_valid']+['flag_'+n for n in FLAG_NAMES]].isna().any().any():
        raise ValueError('VAL/flag eşleştirmesinde temel alanlar eksik.')
    rows=[]
    for policy in POLICIES:
        for r in val.to_dict('records'):
            key,why=selection(r,policy,dataset)
            rows.append({'image_id':r['image_id'],'policy':policy,'model_key':key,'route_reason':why})
    route=pd.DataFrame(rows)
    keys=sorted(route.model_key.unique())
    registry=model_registry(root,dataset)
    missing={k:str(registry[k]) for k in keys if not registry[k].is_file()}
    if missing:
        print('Eksik VAL tahminleri:',json.dumps(missing,indent=2,ensure_ascii=False))
        raise FileNotFoundError('Aşama 6/7 doğrulama tahminleri eksik. Eski P0 val dosyasını yeniden elde edin veya ilgili kayıtları kontrol edin; otomatik başka model kullanılmadı.')
    preds={k:load_predictions(registry[k],val,dataset) for k in keys}
    lookup={k:dict(zip(val.image_id,preds[k])) for k in keys}
    route['prediction']=[lookup[k][imgid] for imgid,k in zip(route.image_id,route.model_key)]
    truth=val[['image_id',GROUPS[dataset],'target','n_flags','flag_multiple','active_flags']]
    route=route.merge(truth,on='image_id',validate='many_to_one')
    summary=[]
    for policy,g in route.groupby('policy',sort=False):
        metrics=calc_metrics(g.target,g.prediction,dataset)
        nreview=int(g.route_reason.str.contains('review').sum())
        summary.append({'policy':policy,**metrics,'review_count':nreview,'review_rate':nreview/len(g),
                        'n_models_routed':int(g.model_key.nunique())})
    out=ps['output']
    for name in ('policy_routes_val.csv','policy_metrics_val.csv','policy_pair_transitions_val.csv','policy_route_counts_val.csv','policy_classwise_val.csv','policy_flag_subgroups_val.csv'):
        if (out/name).exists(): raise FileExistsError(f'Üzerine yazma engeli: {out/name}')
    route.to_csv(out/'policy_routes_val.csv',index=False)
    met=pd.DataFrame(summary)
    met.to_csv(out/'policy_metrics_val.csv',index=False)
    counts=route.groupby(['policy','model_key','route_reason'],as_index=False).size()
    counts.to_csv(out/'policy_route_counts_val.csv',index=False)
    # Sınıf bazlı güvenlilik/duyarlılık incelemesi (keşifsel VAL).
    class_rows=[]
    subset_rows=[]
    for policy,g in route.groupby('policy',sort=False):
        cls=CLASSES[dataset]
        cm=confusion_matrix(g.target,g.prediction,labels=list(range(len(cls))))
        for i,name in enumerate(cls):
            tp=int(cm[i,i]);sup=int(cm[i,:].sum());fp=int(cm[:,i].sum()-tp)
            rec=tp/sup if sup else 0.
            prec=tp/(tp+fp) if tp+fp else 0.
            f1=2*rec*prec/(rec+prec) if rec+prec else 0.
            class_rows.append({'policy':policy,'class_index':i,'class_name':str(name),
                              'support':sup,'tp':tp,'fn':sup-tp,'fp':fp,
                              'recall':rec,'precision':prec,'f1':f1})
        groupflags=val[['image_id']+['flag_'+n for n in FLAG_NAMES]].copy()
        j=g.merge(groupflags,on='image_id',validate='one_to_one')
        for flag in FLAG_NAMES:
            sub=j.loc[j['flag_'+flag].astype(bool)]
            if len(sub)==0: continue
            submetrics=calc_metrics(sub.target,sub.prediction,dataset)
            subset_rows.append({'policy':policy,'flag':flag,'n_images':len(sub),
                                'n_present_classes':int(sub.target.nunique()),
                                'eligible_for_description':bool(len(sub)>=30 and sub.target.nunique()>=2),
                                **submetrics})
    pd.DataFrame(class_rows).to_csv(out/'policy_classwise_val.csv',index=False)
    pd.DataFrame(subset_rows).to_csv(out/'policy_flag_subgroups_val.csv',index=False)
    piv=route.pivot(index='image_id',columns='policy',values='prediction').reindex(val.image_id)
    y=val.set_index('image_id').reindex(piv.index).target.to_numpy()
    trans=[]
    for ref in ['K0_P0','K0_Fixed']:
        for cand in ['K1_ThreeRoutes','K2_Extended','K3_Conservative']:
            a=piv[ref].to_numpy();b=piv[cand].to_numpy()
            trans.append({'reference':ref,'candidate':cand,
                'wrong_to_correct':int(((a!=y)&(b==y)).sum()),
                'correct_to_wrong':int(((a==y)&(b!=y)).sum()),
                'prediction_changed':int((a!=b).sum()),
                'net_correct_change':int((b==y).sum()-(a==y).sum())})
    pd.DataFrame(trans).to_csv(out/'policy_pair_transitions_val.csv',index=False)
    dump_json(out/'policy_evaluation_scope.json',{'status':'POST_SELECTION_EXPLORATORY_VAL',
        'dataset':dataset,'uses_test':False,'new_training':False,'new_model_inference':False,
        'limitations':'Stage6 modelleri geçmişte aynı VAL üzerinde seçildi. Bu analiz bağımsız üstünlük/klinik kanıt değildir.',
        'created_utc':now(),'policies':POLICIES,'n_val_images':len(val),
        'prediction_source_sha256':{k:hash_file(registry[k]) for k in keys},
        'thresholds_sha256':hash_file(ps['thresholds']),
        'flag_source_sha256':hash_file(ps['val_flags'])})
    print('\n',dataset,'VAL deney özeti (KESİNLİKLE TEST DEĞİL):')
    print(met.round(4).to_string(index=False))
    print('Karşılaştırmalar kaydedildi:',out)
    print('HİÇBİR YÖNTEM otomatik şampiyon seçilmedi; VAL önceden kullanılmıştır.')


def bootstrap(root,dataset,reps=1000,seed=42):
    """VAL-only paired cluster bootstrap; post-selection descriptive, not confirmatory."""
    ps=paths(root,dataset)
    fp=ps['output']/'policy_routes_val.csv'
    dest=ps['output']/'policy_cluster_bootstrap_val.csv'
    if dest.exists(): raise FileExistsError(f'Üzerine yazma engeli: {dest}')
    if not fp.is_file(): raise FileNotFoundError('Önce evaluate çalıştırın.')
    t=pd.read_csv(fp,dtype={'image_id':str,GROUPS[dataset]:str})
    v=t.pivot(index='image_id',columns='policy',values='prediction')
    truth=t.loc[t.policy==POLICIES[0],['image_id',GROUPS[dataset],'target']].set_index('image_id').reindex(v.index)
    if truth.isna().any().any(): raise ValueError('Bootstrap grup bilgisi eksik.')
    y=truth.target.to_numpy(dtype=int)
    groups=truth[GROUPS[dataset]].astype(str).to_numpy()
    unique=np.unique(groups)
    indices=[np.flatnonzero(groups==g) for g in unique]
    preds={policy:v[policy].to_numpy(dtype=int) for policy in POLICIES}
    primary=['macro_f1','melanoma_recall'] if dataset=='ham10000' else ['qwk','moderate_plus_recall','severe_plus_recall']
    comparisons=[(base,cand) for base in ['K0_P0','K0_Fixed'] for cand in POLICIES[2:]]
    point={p:calc_metrics(y,preds[p],dataset) for p in POLICIES}
    samples={(a,b,k):[] for a,b in comparisons for k in primary}
    rng=np.random.default_rng(seed)
    for r in range(reps):
        take=rng.integers(0,len(unique),size=len(unique))
        use=np.concatenate([indices[i] for i in take])
        metr={p:calc_metrics(y[use],preds[p][use],dataset) for p in POLICIES}
        for a,b in comparisons:
            for k in primary:
                av,bv=metr[a].get(k),metr[b].get(k)
                if av is not None and bv is not None and np.isfinite(av) and np.isfinite(bv):
                    samples[(a,b,k)].append(bv-av)
    rows=[]
    for a,b in comparisons:
        for k in primary:
            arr=np.asarray(samples[(a,b,k)],dtype=float)
            rows.append({'reference':a,'candidate':b,'metric':k,
                         'point_delta':point[b][k]-point[a][k],
                         'ci95_low':float(np.quantile(arr,.025)) if len(arr)>20 else np.nan,
                         'ci95_high':float(np.quantile(arr,.975)) if len(arr)>20 else np.nan,
                         'n_valid_bootstrap':len(arr),'reps_requested':reps,
                         'group_id':GROUPS[dataset],'seed':seed,
                         'scope':'EXPLORATORY_REUSED_VAL_ONLY'})
        print(f'{dataset} {b} compared with {a} bootstrap collected.',flush=True)
    pd.DataFrame(rows).to_csv(dest,index=False)
    print('VAL-only paired group bootstrap kaydedildi:',dest)
    print('UYARI: Aynı VAL üzerinde önceden model/parametre seçildiği için bu CI, bağımsız üstünlük kanıtı değildir.')


def qc_plots(root, dataset):
    """Görüntü kalite bayraklarını sadece val görüntülerinde görsel teknik QA için özetler."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ps=paths(root,dataset)
    if not ps['val_flags'].is_file():
        raise FileNotFoundError('Önce flags adımını tamamlayın.')
    out1=ps['output']/'quality_flag_examples_val.png'
    out2=ps['output']/'quality_flag_overlap_val.png'
    if out1.exists() or out2.exists():
        raise FileExistsError('QC görselleri mevcut, üzerine yazma engeli.')
    val, _=manifest(root,dataset,'val')
    f=pd.read_csv(ps['val_flags'],dtype={'image_id':str})
    lookup=val.set_index('image_id').image_path.to_dict()
    fig,axes=plt.subplots(len(FLAG_NAMES),2,figsize=(10,3*len(FLAG_NAMES)),squeeze=False)
    for i,flag in enumerate(FLAG_NAMES):
        candidates=f.loc[f['flag_'+flag].astype(bool)].sort_values('image_id').head(2)
        for j in range(2):
            ax=axes[i,j];ax.axis('off')
            if j>=len(candidates):
                ax.set_title(f'{flag} | örnek yok',fontsize=9)
                continue
            record=candidates.iloc[j]
            img=read_image(image_file(root,lookup[str(record.image_id)]))
            mask,_,valid=roi_mask(img,dataset)
            display=cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
            if valid:
                contours,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                display=cv2.drawContours(display.copy(),contours,-1,(0,255,0),1)
            ax.imshow(display)
            ax.set_title(f'{flag} | {str(record.image_id)[:36]}',fontsize=9)
    fig.suptitle(f'{dataset} — kalite bayrağı örnekleri (VAL, klinik değerlendirme DEĞİL)',fontsize=13)
    fig.tight_layout(rect=(0,0,1,.985))
    fig.savefig(out1,dpi=120)
    plt.close(fig)
    overlap=pd.read_csv(ps['output']/'val_flag_overlap_counts.csv',index_col=0)
    fig,ax=plt.subplots(figsize=(9,7))
    im=ax.imshow(overlap.values,cmap='Blues')
    ax.set_xticks(range(len(overlap.columns)),[s.replace('flag_','') for s in overlap.columns],rotation=50,ha='right')
    ax.set_yticks(range(len(overlap.index)),[s.replace('flag_','') for s in overlap.index])
    for yy in range(len(overlap.index)):
        for xx in range(len(overlap.columns)):
            ax.text(xx,yy,str(overlap.iat[yy,xx]),ha='center',va='center',fontsize=8,
                    color='white' if overlap.iat[yy,xx] > overlap.values.max()*.55 else 'black')
    fig.colorbar(im,ax=ax,shrink=.7)
    ax.set_title(f'{dataset} — VAL bayrak çakışmaları')
    fig.tight_layout();fig.savefig(out2,dpi=140);plt.close(fig)
    print('QA panelleri:',out1,'ve',out2)
    print('Örnekler klinik anotasyon veya kalite doğrulaması değil, görsel teknik kontroldür.')


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--project-root',required=True,type=Path)
    cli.add_argument('--dataset',required=True,choices=['ham10000','deepdrid'])
    cli.add_argument('--reps',type=int,default=1000,help='Sadece bootstrap için tekrar sayısı')
    cli.add_argument('--task',required=True,choices=['inventory','extract','thresholds','flags','qc','evaluate','bootstrap'])
    args=cli.parse_args()
    root=args.project_root.expanduser().resolve()
    if not root.is_dir(): raise FileNotFoundError(root)
    funcs={'inventory':inventory,'extract':extract,'thresholds':calculate_thresholds,
           'flags':flags,'qc':qc_plots,'evaluate':evaluate,'bootstrap':bootstrap}
    print('KORU-AI deterministik kurallar',VERSION,'|',args.dataset,'|',args.task,flush=True)
    print('Eski Aşama 9 ve test verileri salt korunur; bu betikte hiçbir test okuma yordamı yok.',flush=True)
    if args.task=='bootstrap': funcs['bootstrap'](root,args.dataset,reps=args.reps)
    else: funcs[args.task](root,args.dataset)

if __name__=='__main__':
    main()
