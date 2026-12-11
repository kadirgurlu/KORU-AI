"""KORU-AI / Stage 9.1 — read-only pre-test protocol freeze.

Reads ONLY TRAIN and VAL manifests, previous development artifacts, and trusted checkpoint
metadata. Does not discover, read, evaluate, or hash TEST manifests or images.

Place this file in KORU-AI/notebook together with the 21a/21b notebooks.
"""
from __future__ import annotations
from pathlib import Path
import hashlib
import json
import platform
import sys

import pandas as pd

_DATASETS = {
    "ham10000": {
        "title": "HAM10000", "unit": "lesion_id", "train_n": 6981, "val_n": 1532,
        "n_classes": 7,
        "classes": ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"],
        "default": "color_normalization:P1", "fixed": "color_normalization:P1",
        "expected_rules": {"dark": "illumination:P1", "low_contrast": "clahe:P1"},
        "primary_metric": "macro_f1",
        "other_metrics": ["accuracy", "balanced_accuracy", "macro_f1", "per_class_recall", "confusion_matrix"],
        "critical_metrics": ["melanoma_recall", "melanoma_false_negatives", "melanoma_precision"],
        "evaluation_note": "Lesion-level split does not guarantee independent patients.",
        "fullcheck_status": "REVIEW",
    },
    "deepdrid": {
        "title": "DeepDRiD", "unit": "patient_id", "train_n": 952, "val_n": 237,
        "n_classes": 5, "classes": [0,1,2,3,4],
        "default": "clahe:P2", "fixed": "clahe:P2", "expected_rules": {},
        "primary_metric": "qwk",
        "other_metrics": ["accuracy", "balanced_accuracy", "macro_f1", "mean_abs_grade_error", "confusion_matrix"],
        "critical_metrics": ["dr_any_recall", "moderate_plus_recall", "severe_plus_recall", "severe_plus_false_negatives", "grade_error_ge_2_rate"],
        "evaluation_note": "Multiple fundus images per patient; bootstrap and split by patient.",
        "fullcheck_status": "PASS",
    },
}


class ProtocolStop(RuntimeError):
    """Stops the run without modifying existing protocol files."""


def sha256_file(path: Path) -> str:
    h=hashlib.sha256()
    with path.open('rb') as src:
        for block in iter(lambda: src.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8'))


def require_file(path: Path) -> Path:
    if not path.is_file():
        raise ProtocolStop(f'Gerekli dosya bulunamadı (TEST okunmadı): {path}')
    return path


def json_canonical(obj: dict) -> bytes:
    return json.dumps(obj,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')


def checkpoint_metadata(path: Path, classes: list) -> dict:
    import torch
    # Baseline checkpoint'leri torch.__version__ alanını TorchVersion nesnesi
    # olarak saklayabilir. PyTorch 2.6+ weights_only yüklemesi bu güvenli
    # veri sınıfını varsayılan olarak engeller. Yalnızca gerekli türü bu
    # çağrı süresince izin listesine ekliyoruz; weights_only=True korunur.
    from torch.torch_version import TorchVersion
    try:
        with torch.serialization.safe_globals([TorchVersion]):
            ckpt=torch.load(path,map_location='cpu',weights_only=True)
    except Exception as err:
        raise ProtocolStop(f'Checkpoint metadata okunamadı: {path.name}: {err}') from err
    if not isinstance(ckpt,dict) or 'model_state' not in ckpt or 'classes' not in ckpt:
        raise ProtocolStop(f'Checkpoint modeli veya sınıf listesi bulunamadı: {path.name}')
    actual=list(ckpt['classes'])
    if actual!=classes:
        raise ProtocolStop(f'Checkpoint sınıf sıralaması yanlış: {path.name}: {actual} != {classes}')
    state=ckpt['model_state']
    if not isinstance(state,dict) or not state:
        raise ProtocolStop(f'Model state_dict boş veya geçersiz: {path.name}')
    return {'classes':actual,'state_tensor_count':len(state),
            'config_image_size':ckpt.get('config',{}).get('image_size',None)}


def _validate_labels(df: pd.DataFrame, classes: list, name: str) -> None:
    actual=set(df['label'].dropna().astype(str).unique())
    valid={str(x) for x in classes}
    if actual != valid:
        raise ProtocolStop(f'{name}: beklenmeyen/eksik sınıflar: {sorted(actual)}; {sorted(valid)}')


def freeze_dataset(project_root: str | Path, dataset: str) -> dict:
    """Checks known development artifacts and writes a rerun-stable, sealed 9.1 record.

    Test data paths are deliberately never referenced by any read operation.
    Existing lock mismatch raises an error; no overwrite or silent re-lock.
    """
    root=Path(project_root)
    dk=dataset.lower()
    if dk not in _DATASETS: raise ProtocolStop(f'Bilinmeyen veri seti: {dataset}')
    cfg=_DATASETS[dk]
    if not root.is_dir(): raise ProtocolStop(f'Proje klasörü yok: {root}')

    split_dir=root/'splits'/'baseline_prepared'
    train_path=require_file(split_dir/f'{dk}_train_manifest.csv')
    val_path=require_file(split_dir/f'{dk}_val_manifest.csv')
    quality_path=require_file(root/'results'/'stage7_quality'/dk/'train_only_quality_thresholds.json')
    policy_path=require_file(root/'results'/'stage7_3'/dk/'stage73_frozen_research_policy.json')
    core_path=require_file(root/'notebook'/'koru_stage73_core.py')
    audit_path=require_file(root/'results'/'stage7_3_fullcheck'/dk/'stage73d_full_audit_summary.json')

    train=pd.read_csv(train_path,dtype={'image_id':str,cfg['unit']:str},low_memory=False)
    val=pd.read_csv(val_path,dtype={'image_id':str,cfg['unit']:str},low_memory=False)
    for name,df,n in [('TRAIN',train,cfg['train_n']),('VAL',val,cfg['val_n'])]:
        required={'image_id','image_path','label',cfg['unit']}
        if not required.issubset(df.columns):
            raise ProtocolStop(f'{name}: zorunlu sütun eksik: {sorted(required-set(df.columns))}')
        if len(df)!=n or df['image_id'].duplicated().any():
            raise ProtocolStop(f'{name}: satır sayısı veya image_id benzersizliği yanlış ({len(df)} / {n})')
        if df[list(required)].isna().any().any():
            raise ProtocolStop(f'{name}: eksik etiket, kimlik veya resim yolu var')
        _validate_labels(df,cfg['classes'],name)
    intersect_images=set(train['image_id']) & set(val['image_id'])
    intersect_units=set(train[cfg['unit']]) & set(val[cfg['unit']])
    if intersect_images or intersect_units:
        raise ProtocolStop(f'TRAIN/VAL sızıntısı: görüntü={len(intersect_images)}; grup={len(intersect_units)}')

    policy=read_json(policy_path)
    if policy.get('dataset_key')!=dk or policy.get('status')!='FROZEN_RESEARCH_CANDIDATE_NOT_CLINICAL':
        raise ProtocolStop('Stage 7.3 politika kimliği/durumu beklenen gibi değil')
    if policy.get('default_model')!=cfg['default'] or float(policy.get('alpha',-1))!=0.0:
        raise ProtocolStop('Politikanın varsayılan modeli veya alpha değeri değişmiş!')
    active={g:d['candidate'] for g,d in policy.get('rules',{}).items() if d.get('use_specialist')}
    if active!=cfg['expected_rules']:
        raise ProtocolStop(f'Politika kural seti önceki seçime uymuyor: {active}; beklenen {cfg["expected_rules"]}')
    if dk=='ham10000' and policy.get('strategy')!='fixed_anchor_selective_7.2C':
        raise ProtocolStop('HAM10000 araştırma stratejisi beklenen gibi değil')
    if dk=='deepdrid' and policy.get('strategy')!='retain_stage6_fixed_clahe_P2_after_stage7_2C':
        raise ProtocolStop('DeepDRiD stratejisi beklenen gibi değil')

    quality=read_json(quality_path)
    if quality.get('source')!='TRAIN ONLY':
        raise ProtocolStop('Kalite eşikleri yalnız TRAIN üzerinden belirlenmemiş!')
    if dk=='deepdrid' and quality.get('method')!='descriptive_quality_proxies_v2':
        raise ProtocolStop('DeepDRiD gürültü V2 düzeltmesi eşleşmiyor')
    if not isinstance(quality.get('thresholds'),dict):
        raise ProtocolStop('Kalite eşikleri bulunamadı')

    fullcheck=read_json(audit_path)
    if fullcheck.get('dataset')!=dk or fullcheck.get('status')!=cfg['fullcheck_status']:
        raise ProtocolStop('7.3D denetim dosyası/durumu beklenenden farklı; önce inceleyin')
    if fullcheck.get('test_used') is not False or fullcheck.get('n_validation_images')!=cfg['val_n']:
        raise ProtocolStop('7.3D denetim kapsamı beklenen gibi değil')
    if fullcheck.get('images_with_quality_flag_mismatch')!=0 or fullcheck.get('images_with_route_mismatch')!=0:
        raise ProtocolStop('7.3D yönlendirme / kalite uyuşmazlığı var')
    if fullcheck.get('model_image_pairs_exceeding_probability_threshold')!=0:
        raise ProtocolStop('7.3D olasılık farkı eşiği aşıldı')
    if fullcheck.get('prediction_mismatches')!=(3 if dk=='ham10000' else 0):
        raise ProtocolStop('7.3D sınıf uyuşmazlık sayısı değişti; audit tekrar incelenmeli')
    if float(fullcheck.get('max_probability_absolute_difference',9))>0.01:
        raise ProtocolStop('7.3D maksimum olasılık farkı > 0.01')

    # Validate that the Stage 7.3D provenance fingerprints still match
    # the exact source files used for its earlier reproducibility audit.
    previous_hashes=fullcheck.get('frozen_inputs_sha256',{})
    previous_keys={
        'policy':'results/stage7_3/'+dk+'/stage73_frozen_research_policy.json',
        'thresholds':'results/stage7_quality/'+dk+'/train_only_quality_thresholds.json',
        'core':'notebook/koru_stage73_core.py',
    }
    current_files={'policy':policy_path,'thresholds':quality_path,'core':core_path}
    for label,suffix in previous_keys.items():
        hits=[v for key,v in previous_hashes.items()
              if str(key).replace('\\','/').lower().endswith('/'+suffix.lower())]
        if len(hits)!=1 or hits[0]!=sha256_file(current_files[label]):
            raise ProtocolStop('7.3D sonrası politika/eşik/çekirdek dosyası değişmiş veya önceki SHA doğrulanamıyor: '+label)

    from koru_stage73_core import KoruStage73
    engine=KoruStage73(root,dk,policy_path)
    checkpoint_paths={key:Path(path) for key,path in engine.verify_checkpoints().items()}
    if set(checkpoint_paths) != {cfg['default'],*cfg['expected_rules'].values()}:
        raise ProtocolStop('Kullanılan checkpoint listesi kural seti ile uyuşmuyor')
    baseline_checkpoint=require_file(root/'models'/f'{dk}_mobilenetv2_baseline_best.pt')
    inventory=[]
    for key,fp in [('baseline:P0',baseline_checkpoint),*sorted(checkpoint_paths.items())]:
        meta=checkpoint_metadata(fp,cfg['classes'])
        inventory.append({'model_key':key,'relative_path':fp.relative_to(root).as_posix(),
                          'sha256':sha256_file(fp),'size_bytes':fp.stat().st_size,
                          **meta})

    fingerprint_files={
        'train_manifest':train_path, 'val_manifest':val_path,
        'stage73_policy':policy_path,'train_quality_thresholds':quality_path,
        'inference_core':core_path,'stage73d_audit':audit_path,
        'stage91_audit_core':require_file(root/'notebook'/'koru_stage91_protocol.py'),
    }
    if dk=='ham10000':
        fingerprint_files['train_lab_color_reference']=require_file(root/'results'/'stage6_color_normalization'/'ham10000'/'train_lab_chroma_reference.json')

    source_fingerprints={name:{'relative_path':fp.relative_to(root).as_posix(),
                               'sha256':sha256_file(fp)}
                         for name,fp in sorted(fingerprint_files.items())}
    split_evidence={
        'n_train_images':int(len(train)),'n_val_images':int(len(val)),
        'n_train_units':int(train[cfg['unit']].nunique()),'n_val_units':int(val[cfg['unit']].nunique()),
        'overlapping_train_val_image_ids':0,'overlapping_train_val_units':0,
        'unit':cfg['unit'],
        'test_split_read_or_checked':False,
        'scope_note':'Test manifesti ve testi burada açılmadı; train/val dışı çakışma bu aşamada denetlenmedi.',
    }
    is_duplicate=(dk=='deepdrid')
    registry={
        'stage':'9.1','status':'LOCKED_PRETEST_RESEARCH_PROTOCOL',
        'protocol_date':'2026-12-06','dataset':cfg['title'],'dataset_key':dk,
        'selection_source':'Previously reused VAL; checkpoint and policy choice already exposed to full validation.',
        'test_history':'Prior baseline test results previously examined; not a wholly unseen external test.',
        'clinical_validation_status':'NOT_DONE_8_3_DEFERRED',
        'assessment_type':'Internal held-out comparison with historical baseline exposure; not external clinical validation.',
        'train_val_split_audit':split_evidence,
        'input_definition':{'color_space':'RGB','image_size':224 if dk=='ham10000' else 512,
                            'model_architecture':'MobileNetV2','input_normalization':'ImageNet mean/std',
                            'quality_thresholds':'TRAIN ONLY','policy_source':'Stage 7.3 frozen file'},
        'comparison_arms':[
            {'id':'P0','label':'No additional preprocessing baseline',
             'model_keys':['baseline:P0'],'decision':'Always P0'},
            {'id':'fixed','label':'Best fixed Stage 6 validation preprocessing',
             'model_keys':[cfg['fixed']],'decision':f'Always {cfg["fixed"]}'},
            {'id':'koru_ai','label':'Stage 7.3 frozen research policy',
             'model_keys':engine.used_models(),
             'decision':'Dataset-specific fixed-anchor routing; no re-selection',
             'predictions_identical_to_fixed_by_design':is_duplicate},
        ],
        'primary_metric':cfg['primary_metric'],'secondary_metrics':cfg['other_metrics'],
        'clinical_monitoring_metrics':cfg['critical_metrics'],
        'class_order':cfg['classes'],
        'metric_conventions':{
            'macro_f1':'Labels fixed to all dataset classes; zero_division=0',
            'balanced_accuracy':'Per-class recall mean; state when a class is absent in a resample',
            'qwk':'Quadratic weighted Cohen kappa for ordinal DeepDRiD 0..4; NaN if undefined',
            'severe_plus':'True grade >= 3, threshold based on class predictions',
            'moderate_plus':'True grade >= 2, threshold based on class predictions',
            'melanoma':'HAM10000 mel class index=4',
            'class_probability':'Not a calibrated clinical confidence score',
        },
        'statistics':{
            'resampling_unit':cfg['unit'],'seed':42,'bootstrap_iterations':2000,
            'interval':'paired clustered percentile 95%; descriptive, not independent proof',
            'comparisons':['fixed - P0','koru_ai - fixed','koru_ai - P0'],
            'primary_result':'point estimate + paired delta + 95% cluster bootstrap interval',
            'secondary_result':'per-class confusion matrix, critical-class indicators, group subgroup reports',
            'no_p_hacking':'No post-test threshold, checkpoint, class mapping, split, or policy changes',
            'no_automatic_winner':'Do not choose next model by highest test score',
            'deepdrid_identical_arms_note':
                'If fixed=koru_ai predictions exactly agree by design, present as ONE effective method, not two independent wins.'
        },
        'stage73d_prior_audit':{
            'status':fullcheck['status'],'prediction_mismatches':fullcheck['prediction_mismatches'],
            'quality_flag_mismatches':0,'route_mismatches':0,
            'max_probability_absolute_difference':fullcheck['max_probability_absolute_difference'],
            'ham_unselected_auxiliary_mismatches_documented':dk=='ham10000',
        },
        'limitations':[cfg['evaluation_note'],
                       'Test baseline metrics were inspected earlier; blind-test status is limited.',
                       'Development models/policies were chosen from reused validation data.',
                       'Stage 8.3 clinical expert review is deferred.',
                       'No out-of-hospital or clinical generalization claim is supported.'],
        'frozen_file_sha256':source_fingerprints,
        'checkpoint_inventory':inventory,
        'prohibitions':['Do not open TEST during 9.1','Do not optimize on TEST',
                        'Do not overwrite frozen policy or checkpoints',
                        'Do not claim DeepDRiD fixed and KORU-AI are independent models'],
    }

    core_digest=hashlib.sha256(json_canonical(registry)).hexdigest()
    registry['protocol_fingerprint_sha256']=core_digest
    out=root/'results'/'stage9_protocol'/dk
    out.mkdir(parents=True,exist_ok=True)
    lock=out/'stage91_protocol_LOCKED.json'
    if lock.exists():
        existing=read_json(lock)
        if existing!=registry:
            raise ProtocolStop(f'KİLİT UYUŞMAZLIĞI! Önceki protokol DEĞİŞTİRİLMEYECEK: {lock}')
        state='UNCHANGED_EXISTING_LOCK'
    else:
        lock.write_text(json.dumps(registry,ensure_ascii=False,indent=2),encoding='utf-8')
        state='NEW_LOCK_CREATED'
    pd.DataFrame(inventory).to_csv(out/'stage91_checkpoint_inventory.csv',index=False)
    pd.DataFrame([split_evidence]).to_csv(out/'stage91_train_val_split_audit.csv',index=False)

    try:
        import torch,cv2,numpy
        env={'python':sys.version.split()[0], 'torch':torch.__version__,
             'opencv':cv2.__version__,'numpy':numpy.__version__,'pandas':pd.__version__,
             'cuda_available':bool(torch.cuda.is_available()),'os':platform.platform()}
    except Exception as err:
        env={'environment_error':str(err)}
    diagnostic={'stage':'9.1','dataset':dk,'protocol_status':state,
                'protocol_fingerprint_sha256':core_digest,
                'checkpoint_count':len(inventory),'train_val_overlap_count':0,
                'test_data_read':False,'safety_status':'READY_WITH_DOCUMENTED_LIMITATIONS',
                'prior_fullcheck_status':fullcheck['status'],
                'not_independent_test':True,'environment':env}
    (out/'stage91_readiness_report.json').write_text(json.dumps(diagnostic,ensure_ascii=False,indent=2),encoding='utf-8')
    markdown=f'''# KORU-AI Aşama 9.1 — {cfg['title']}\n\n'''
    markdown+=f'''**Durum:** {state}. **Test verisi okunmadı.**\n\n'''
    markdown+=f'''- **Birincil metrik:** {cfg['primary_metric']}\n- **Bağımsız grup birimi:** {cfg['unit']}\n'''
    markdown+=f'''- **TRAIN / VAL:** {len(train)} / {len(val)}; grup çakışması 0\n'''
    markdown+=f'''- **Sabit yöntem:** {cfg['fixed']}\n- **KORU-AI kuralı:** {active or 'Yönlendirme yok; sabit yöntem'}\n'''
    markdown+=f'''- **7.3D durumu:** {fullcheck['status']}, toplam sınıf uyuşmazlığı {fullcheck['prediction_mismatches']}\n'''
    markdown+=f'''- **SHA-256:** `{core_digest}`\n\n'''
    markdown+='**Sınırlılıklar:** Validation daha önce model/politika seçimi için kullanıldı. Baseline TEST sonuçlarına geçmişte bakıldı. Klinik uzman değerlendirmesi ertelendi. Bu analiz bağımsız dış merkez klinik geçerleme değildir.\n\n'
    markdown+='**9.2 koşulu:** Aynı kilitli SHA-256 ve checkpoint dosyalarıyla yalnızca önceden belirlenen metrikler hesaplanmalı; testten yöntem seçilmemeli.\n'
    (out/'stage91_protocol_summary.md').write_text(markdown,encoding='utf-8')
    print(f'\n===== KORU-AI AŞAMA 9.1 | {cfg["title"]} =====')
    print('Kilit durumu:',state)
    print('TRAIN/VAL:',len(train),'/',len(val),'| grup birimi:',cfg['unit'],'| çakışma: 0')
    print('Model/Checkpoint:',len(inventory),'| önceden sabitlenen modeller:',engine.used_models())
    print('Kritik metrikler:',cfg['critical_metrics'])
    print('7.3D:',fullcheck['status'],'| model-görüntü sınıf uyuşmazlığı:',fullcheck['prediction_mismatches'])
    print('Test verisi açıldı mı? HAYIR')
    print('İnceleme statüsü: READY_WITH_DOCUMENTED_LIMITATIONS')
    print('Çıktı:',out)
    print('Kilit SHA-256:',core_digest)
    print('UYARI: Önceden görülmüş baseline test sonuçları ve VAL seçim yanlılığı açıklanmalıdır.')
    return {'output_dir':str(out),'lock':str(lock),**diagnostic}
