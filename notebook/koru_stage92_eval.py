"""KORU-AI Stage 9.2 — locked-protocol test evaluation (not external/blind validation).

This module reads TEST only after verifying the Stage 9.1 source/checkpoint locks.
It does not train, tune, or choose a new model. Intended to live in KORU-AI/notebook/.
Trusted, user-created PyTorch checkpoints only; weights_only=True is maintained.
"""
from __future__ import annotations
from pathlib import Path
from collections import Counter
import hashlib, json, sys, platform

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             precision_recall_fscore_support, confusion_matrix,
                             cohen_kappa_score)

from koru_stage73_core import (KoruStage73, resolve_image, content_image, add_padding,
                                IMAGENET_MEAN, IMAGENET_STD)

DATASETS = {
    'ham10000': {'classes':['akiec','bcc','bkl','df','mel','nv','vasc'],
                 'size':224, 'unit':'lesion_id','primary':'macro_f1',
                 'fixed':'color_normalization:P1','expected_n':1502},
    'deepdrid': {'classes':[0,1,2,3,4], 'size':512, 'unit':'patient_id',
                'primary':'qwk','fixed':'clahe:P2','expected_n':None},
}

class Stage92Stop(RuntimeError):
    """Explicit safety/integrity failure: do not change frozen artifacts to bypass."""


def file_sha256(path: Path) -> str:
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):
            h.update(b)
    return h.hexdigest()


def canonical_json_bytes(obj):
    return json.dumps(obj,ensure_ascii=False,sort_keys=True,
                      separators=(',',':'),allow_nan=False).encode('utf-8')


def save_json(path,obj):
    Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2,
                          allow_nan=False),encoding='utf-8')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _required_file(path):
    path=Path(path)
    if not path.is_file(): raise Stage92Stop(f'Eksik dosya: {path}')
    return path


def verify_lock(root:Path,dk:str) -> tuple[dict,dict]:
    """No TEST manifest or TEST images are opened here."""
    cfg=DATASETS[dk]
    lock_file=_required_file(root/'results'/'stage9_protocol'/dk/'stage91_protocol_LOCKED.json')
    lock=read_json(lock_file)
    if lock.get('status')!='LOCKED_PRETEST_RESEARCH_PROTOCOL' or lock.get('dataset_key')!=dk:
        raise Stage92Stop('9.1 kilitli protokolün veri seti veya durum bilgisi yanlış')
    expected_fp=lock.get('protocol_fingerprint_sha256')
    payload={key:value for key,value in lock.items() if key!='protocol_fingerprint_sha256'}
    calculated_fp=hashlib.sha256(canonical_json_bytes(payload)).hexdigest()
    if not expected_fp or calculated_fp != expected_fp:
        raise Stage92Stop('9.1 protokol JSON içeriği değiştirilmiş; fingerprint uyuşmuyor!')
    if lock.get('input_definition',{}).get('image_size')!=cfg['size']:
        raise Stage92Stop('Görüntü boyutu 9.1 protokolüne uymuyor')
    if lock.get('class_order')!=cfg['classes'] or lock.get('primary_metric')!=cfg['primary']:
        raise Stage92Stop('Sınıf sırası veya birincil metrik 9.1 ile eşleşmiyor')
    stats=lock.get('statistics',{})
    if stats.get('bootstrap_iterations')!=2000 or stats.get('resampling_unit')!=cfg['unit']:
        raise Stage92Stop('Bootstrap protokolü değişmiş')
    arms={entry['id']:entry for entry in lock.get('comparison_arms',[])}
    if set(arms)!={'P0','fixed','koru_ai'}:
        raise Stage92Stop('9.1 karşılaştırma kolları değişmiş')
    if arms['P0'].get('model_keys')!=['baseline:P0'] or arms['fixed'].get('model_keys')!=[cfg['fixed']]:
        raise Stage92Stop('9.1 P0/sabit model tanımları uyuşmuyor')
    if dk=='deepdrid' and (arms['koru_ai'].get('model_keys')!=[cfg['fixed']] or
                          not arms['koru_ai'].get('predictions_identical_to_fixed_by_design')):
        raise Stage92Stop('DeepDRiD sabit politika tanımı değişmiş')
    for name, info in lock.get('frozen_file_sha256',{}).items():
        f=_required_file(root/info['relative_path'])
        if file_sha256(f)!=info['sha256']:
            raise Stage92Stop(f'9.1 sonrası kaynak değişmiş: {name} ({f})')
    checkpoints={}
    for rec in lock['checkpoint_inventory']:
        f=_required_file(root/rec['relative_path'])
        if file_sha256(f)!=rec['sha256'] or f.stat().st_size!=rec['size_bytes']:
            raise Stage92Stop(f'Checkpoint değişmiş: {rec["model_key"]} ({f})')
        if list(rec['classes'])!=cfg['classes']:
            raise Stage92Stop(f'Checkpoint sınıf sırası kayıtla uyuşmuyor: {rec["model_key"]}')
        checkpoints[rec['model_key']]=f
    expected_models={'baseline:P0', *arms['koru_ai']['model_keys']}
    if set(checkpoints)!=expected_models:
        raise Stage92Stop(f'Checkpoint envanteri: {sorted(checkpoints)} ≠ {sorted(expected_models)}')
    if lock['train_val_split_audit']['overlapping_train_val_units']!=0:
        raise Stage92Stop('9.1 TRAIN/VAL grup çakışması bulunuyor')
    print('Kilit doğrulandı:',expected_fp)
    print('Kaynak dosyaları ve checkpoint SHA-256: UYUMLU')
    return lock,checkpoints


def check_test_split(root,dk,lock):
    """First actual TEST read; verify no group/image overlap with train & VAL."""
    cfg=DATASETS[dk]
    split=root/'splits'/'baseline_prepared'
    records={}
    for name in ['train','val','test']:
        p=_required_file(split/f'{dk}_{name}_manifest.csv')
        df=pd.read_csv(p,dtype={'image_id':str,cfg['unit']:str},low_memory=False)
        needed={'image_id','image_path','label',cfg['unit']}
        if not needed.issubset(df):
            raise Stage92Stop(f'{name}: eksik sütunlar {sorted(needed-set(df))}')
        if df[list(needed)].isna().any().any() or df['image_id'].duplicated().any():
            raise Stage92Stop(f'{name}: eksik alan veya mükerrer image_id')
        if not set(df['label'].astype(str)).issubset({str(k) for k in cfg['classes']}):
            raise Stage92Stop(f'{name}: geçersiz sınıf etiketi')
        records[name]=df
    if cfg['expected_n'] and len(records['test'])!=cfg['expected_n']:
        raise Stage92Stop(f'Test görüntü sayısı beklenenden farklı: {len(records["test"])}')
    overlaps={}
    for a,b in [('train','val'),('train','test'),('val','test')]:
        ids=set(records[a]['image_id']) & set(records[b]['image_id'])
        groups=set(records[a][cfg['unit']]) & set(records[b][cfg['unit']])
        overlaps[f'{a}_{b}_image_ids']=len(ids)
        overlaps[f'{a}_{b}_groups']=len(groups)
    if any(overlaps.values()):
        raise Stage92Stop(f'TRAIN/VAL/TEST arasında sızıntı: {overlaps}')
    for item in ('train','val'):
        if len(records[item])!=lock['train_val_split_audit'][f'n_{item}_images']:
            raise Stage92Stop(f'9.1 ile {item} görüntü sayısı uyuşmuyor')
    # Resolve paths on the current Windows installation; validate the complete TEST manifest.
    resolved=[]
    for row in records['test'].itertuples(index=False):
        path=resolve_image(row.image_path,root)
        if not path.is_file():
            raise Stage92Stop('Eksik test görüntüsü: '+str(row.image_id))
        resolved.append(str(path))
    t=records['test'].copy().reset_index(drop=True)
    t['image_path']=resolved
    t['target']=t['label'].map({k:i for i,k in enumerate(cfg['classes'])}) if dk=='ham10000' else t['label'].astype(int)
    if t['target'].isna().any() or not bool(t['target'].between(0,len(cfg['classes'])-1).all()):
        raise Stage92Stop('Test etiketleri sınıf sırasına eşlenemedi')
    t['target']=t['target'].astype(int)
    print('TEST manifest doğrulandı:',len(t),'görüntü /',t[cfg['unit']].nunique(),cfg['unit'])
    print('Train/Val/Test kimlik ve grup çakışmaları:',overlaps)
    return t,{'overlap':overlaps,'test_manifest_sha256':file_sha256(split/f'{dk}_test_manifest.csv'),
              'n_test_images':len(t),'n_test_groups':int(t[cfg['unit']].nunique()),
              'class_distribution':{str(k):int(v) for k,v in t['target'].value_counts().sort_index().items()}}


def _prob_records(predictions,classes):
    return [float(x) for x in predictions]


def predict_baseline(test,checkpoint_path,size,classes,root,device,progress_every):
    import torch
    from torch import nn
    from torchvision.models import mobilenet_v2
    from torchvision import transforms as T
    from torch.torch_version import TorchVersion
    # This file is a trusted local checkpoint previously validated at 9.1.
    with torch.serialization.safe_globals([TorchVersion]):
        saved=torch.load(checkpoint_path,map_location='cpu',weights_only=True)
    if not isinstance(saved,dict) or list(saved.get('classes',[]))!=list(classes):
        raise Stage92Stop('Baseline checkpoint sınıf sırası uyuşmuyor')
    if int(saved.get('config',{}).get('image_size',size))!=size:
        raise Stage92Stop('Baseline görüntü boyutu 9.1 protokolüne uymuyor')
    model=mobilenet_v2(weights=None)
    model.classifier[1]=nn.Linear(model.last_channel,len(classes))
    model.load_state_dict(saved['model_state'],strict=True)
    model.to(device).eval()
    normalizer=T.Normalize(mean=IMAGENET_MEAN,std=IMAGENET_STD)
    dataset='ham10000' if size==224 else 'deepdrid'
    data=[]
    with torch.inference_mode():
        for index,row in enumerate(test.itertuples(index=False),1):
            with Image.open(row.image_path) as original:
                small=content_image(original,size,dataset)
            im=add_padding(small,size)
            x=normalizer(T.ToTensor()(im)).unsqueeze(0).to(device)
            with torch.autocast(device_type=device.type,enabled=(device.type=='cuda')):
                logits=model(x)
            p=torch.softmax(logits.float(),dim=1).squeeze(0).cpu().numpy()
            data.append(p)
            if index%progress_every==0 or index==len(test):
                print(f'P0: {index}/{len(test)}',flush=True)
    del model
    if device.type=='cuda':torch.cuda.empty_cache()
    return np.asarray(data,dtype=np.float32)


def predict_stage6(engine,test,model_key,progress_every):
    rows=[]
    for n,row in enumerate(test.itertuples(index=False),1):
        p=engine.run_model(row.image_path,model_key)['probabilities']
        rows.append(p)
        if n%progress_every==0 or n==len(test):
            print(f'{model_key}: {n}/{len(test)}',flush=True)
    return np.asarray(rows,dtype=np.float32)


def infer_quality_and_routes(engine,test,progress_every):
    result=[]
    for k,row in enumerate(test.itertuples(index=False),1):
        features,flags=engine.image_quality(row.image_path)
        model_key,route=engine.choose(flags)
        result.append({'image_id':str(row.image_id),'selected_model':model_key,
                       'route_group':route,
                       **{f'flag_{key}':int(value) for key,value in flags.items()},
                       **{f'quality_{key}':float(value) for key,value in features.items()}})
        if k%progress_every==0 or k==len(test):
            print(f'Kalite / yönlendirme: {k}/{len(test)}',flush=True)
    return pd.DataFrame(result)


def _metrics_from_cm(c):
    c=np.asarray(c,dtype=float)
    total=c.sum(axis=(-2,-1))
    tp=np.diagonal(c,axis1=-2,axis2=-1)
    row=c.sum(axis=-1)
    col=c.sum(axis=-2)
    recall=np.divide(tp,row,out=np.zeros_like(tp),where=row>0)
    precision=np.divide(tp,col,out=np.zeros_like(tp),where=col>0)
    f1=np.divide(2*precision*recall,precision+recall,
                 out=np.zeros_like(tp),where=(precision+recall)>0)
    accuracy=np.divide(tp.sum(axis=-1),total,out=np.full_like(total,np.nan),where=total>0)
    balanced=np.divide((recall*(row>0)).sum(axis=-1), (row>0).sum(axis=-1),
                       out=np.full_like(total,np.nan),where=(row>0).sum(axis=-1)>0)
    result={'accuracy':accuracy, 'balanced_accuracy':balanced,'macro_f1':f1.mean(axis=-1)}
    if c.shape[-1]==7:
        i=4
        result['melanoma_recall']=np.divide(tp[...,i],row[...,i],
                     out=np.full_like(total,np.nan),where=row[...,i]>0)
        result['melanoma_precision']=np.divide(tp[...,i],col[...,i],
                     out=np.full_like(total,np.nan),where=col[...,i]>0)
        result['melanoma_false_negatives']=row[...,i]-tp[...,i]
    else:
        k=5
        diff=np.abs(np.arange(k)[:,None]-np.arange(k)[None,:]).astype(float)
        weighted_obs=(c*(diff**2)).sum(axis=(-2,-1))
        row_count=c.sum(axis=-1)
        col_count=c.sum(axis=-2)
        weighted_expected=np.einsum('...i,...j,ij->...',row_count,col_count,diff**2)/np.maximum(total,1)
        result['qwk']=np.divide((weighted_expected-weighted_obs),weighted_expected,
                     out=np.full_like(total,np.nan),where=weighted_expected>0)
        result['mean_abs_grade_error']=np.divide((c*diff).sum(axis=(-2,-1)),total,
                     out=np.full_like(total,np.nan),where=total>0)
        result['grade_error_ge_2_rate']=np.divide((c*(diff>=2)).sum(axis=(-2,-1)),total,
                     out=np.full_like(total,np.nan),where=total>0)
        for threshold,label in [(1,'dr_any'),(2,'moderate_plus'),(3,'severe_plus')]:
            true_positive=c[...,threshold:,threshold:].sum(axis=(-2,-1))
            negatives=c[...,threshold:,:threshold].sum(axis=(-2,-1))
            result[label+'_recall']=np.divide(true_positive,true_positive+negatives,
                         out=np.full_like(total,np.nan),where=(true_positive+negatives)>0)
            if threshold==3:result['severe_plus_false_negatives']=negatives
    return result


def summary_metrics(ytrue,ypred,classes,dk):
    c=confusion_matrix(ytrue,ypred,labels=list(range(len(classes))))
    metrics=_metrics_from_cm(c)
    out={key:(None if not np.isfinite(float(v)) else float(v)) for key,v in metrics.items()}
    out['n_images']=len(ytrue)
    return out,c


def grouped_bootstrap(frame,models,groups,dk,n_boot=2000,seed=42):
    """Exactly the same sampled group frequencies for all arms (paired)."""
    classes=DATASETS[dk]['classes'];k=len(classes)
    unique,groups_id=np.unique(np.asarray(groups,dtype=str),return_inverse=True)
    n_units=len(unique)
    rng=np.random.default_rng(seed)
    # B[b,g] how many times group g is drawn in bootstrap sample b.
    B=rng.multinomial(n_units,np.full(n_units,1./n_units),size=n_boot)
    arr={}
    for name,pred in models.items():
        counts=np.zeros((n_units,k,k),dtype=np.int32)
        np.add.at(counts,(groups_id,np.asarray(frame['target'],int),np.asarray(pred,int)),1)
        sampled=(B@counts.reshape(n_units,k*k)).reshape(n_boot,k,k)
        arr[name]=_metrics_from_cm(sampled)
    series=[]
    for name,met in arr.items():
        for metric,v in met.items():
            if metric in ('melanoma_false_negatives','severe_plus_false_negatives'):continue
            valid=np.asarray(v,dtype=float)
            valid=valid[np.isfinite(valid)]
            series.append({'approach':name,'metric':metric,'n_valid':len(valid),
                           'bootstrap_2_5':float(np.quantile(valid,.025)) if len(valid) else np.nan,
                           'bootstrap_50':float(np.quantile(valid,.5)) if len(valid) else np.nan,
                           'bootstrap_97_5':float(np.quantile(valid,.975)) if len(valid) else np.nan})
    pairs=[('fixed','P0'),('koru_ai','fixed'),('koru_ai','P0')]
    diffs=[]
    relevant=['macro_f1','melanoma_recall'] if dk=='ham10000' else [
        'qwk','severe_plus_recall','moderate_plus_recall','grade_error_ge_2_rate']
    for target,reference in pairs:
        for metric in relevant:
            dist=np.asarray(arr[target][metric],dtype=float)-np.asarray(arr[reference][metric],dtype=float)
            valid=dist[np.isfinite(dist)]
            diffs.append({'approach':target,'reference':reference,'metric':metric,
                          'n_valid':len(valid),'bootstrap_2_5':float(np.quantile(valid,.025)) if len(valid) else np.nan,
                          'bootstrap_50':float(np.quantile(valid,.5)) if len(valid) else np.nan,
                          'bootstrap_97_5':float(np.quantile(valid,.975)) if len(valid) else np.nan})
    return pd.DataFrame(series),pd.DataFrame(diffs)


def _plot_summary(out,metrics,primary):
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8.5,4.5))
    keys=['P0','fixed','koru_ai'];values=[metrics[k][primary] for k in keys]
    ax.barh(keys,values)
    ax.set_title('Aşama 9.2 — Kilitli yöntem karşılaştırması (TEST)')
    ax.set_xlabel(primary)
    ax.invert_yaxis()
    for i,v in enumerate(values):ax.text(v,i,f' {v:.4f}',va='center')
    fig.tight_layout()
    fig.savefig(out/'stage92_primary_metric.png',dpi=160)
    plt.close(fig)


def evaluate_dataset(project_root:str|Path,dataset:str):
    """One deliberate final comparison; does not tune or re-select by test scores."""
    root=Path(project_root)
    dk=dataset.lower()
    if dk not in DATASETS:raise Stage92Stop('Unsupported dataset: '+str(dataset))
    cfg=DATASETS[dk]
    # STEP 0: verify 9.1 lock BEFORE test reads.
    lock,checkpoint_paths=verify_lock(root,dk)
    out=root/'results'/'stage9_evaluation'/dk
    final=out/'stage92_FINALIZED.json'
    if final.exists():
        previous=read_json(final)
        if previous.get('lock_fingerprint')!=lock['protocol_fingerprint_sha256']:
            raise Stage92Stop('Nihai sonuç kilit fingerprinti farklı! Mevcut sonuçları değiştirme.')
        print('SONUÇ ZATEN NİHAİLEŞTİRİLMİŞ — test yeniden çalıştırılmayacak:',out)
        return {**previous,'status':'ALREADY_FINALIZED','output_dir':str(out)}

    # STEP 1: read test (not previously read in this notebook), reject overlap.
    test,split_audit=check_test_split(root,dk,lock)
    out.mkdir(parents=True,exist_ok=True)
    cfg_f={'dataset':dk,'lock_fingerprint':lock['protocol_fingerprint_sha256'],
           'test_manifest_sha256':split_audit['test_manifest_sha256'],
           'scope':'one locked evaluation; baseline TEST previously inspected in earlier work'}
    preflight=out/'stage92_PREFLIGHT.json'
    if preflight.exists() and read_json(preflight)!=cfg_f:
        raise Stage92Stop('Önceki 9.2 denemesinin manifest/protokol bilgileri farklı!')
    if not preflight.exists():save_json(preflight,cfg_f)
    save_json(out/'stage92_split_audit.json',split_audit)

    from koru_stage73_core import KoruStage73
    engine=KoruStage73(root,dk,root/'results'/'stage7_3'/dk/'stage73_frozen_research_policy.json')
    if sorted(engine.used_models())!=sorted([k for k in checkpoint_paths if k!='baseline:P0']):
        raise Stage92Stop('Aşama 7.3 politikası ile kilitli modeller uyuşmuyor')
    step=100 if dk=='ham10000' else 40
    device=engine.device
    print('GPU/CPU:',device,'| TEST:',len(test),'| testten model seçimi: YOK')

    # Cache completed arms after validating IDs/columns, so accidental interruption is recoverable.
    def run_cached(tag,fn):
        path=out/f'stage92_cache_{tag}.csv'
        if path.exists():
            temp=pd.read_csv(path,dtype={'image_id':str})
            if (len(temp)!=len(test) or temp.image_id.tolist()!=test.image_id.tolist()
                    or set(f'p_{i}' for i in range(len(cfg['classes']))) - set(temp)):
                raise Stage92Stop(f'Önbellek yanlış: {path} (manuel düzenleme yapma)')
            print('Doğrulanmış önbellekten yüklendi:',tag)
            return temp[[f'p_{i}' for i in range(len(cfg['classes']))]].to_numpy(dtype=np.float32)
        a=fn()
        if a.shape!=(len(test),len(cfg['classes'])) or not np.isfinite(a).all():
            raise Stage92Stop(f'{tag} geçersiz olasılık matrisi')
        if not np.allclose(a.sum(axis=1),1.0,atol=.0002):
            raise Stage92Stop(f'{tag} olasılık toplamı 1 değil')
        pd.DataFrame({'image_id':test.image_id.tolist(),
                     **{f'p_{i}':a[:,i] for i in range(a.shape[1])}}).to_csv(path,index=False)
        return a

    P0=run_cached('P0',lambda:predict_baseline(test,checkpoint_paths['baseline:P0'],
                                    cfg['size'],cfg['classes'],root,device,step))
    fixed_key=cfg['fixed']
    fixed=run_cached('fixed',lambda:predict_stage6(engine,test,fixed_key,step))

    if dk=='deepdrid':
        # Exact same model, not a distinct competitor; do not recompute or claim new method.
        route=pd.DataFrame({'image_id':test.image_id,'selected_model':[fixed_key]*len(test),
                            'route_group':['global']*len(test)})
        koru=fixed.copy()
        print('DeepDRiD: KORU-AI = sabit CLAHE P2 (aynı olasılıklar).')
    else:
        route_csv=out/'stage92_cache_quality_routes.csv'
        if route_csv.exists():
            route=pd.read_csv(route_csv,dtype={'image_id':str})
            if len(route)!=len(test) or route.image_id.tolist()!=test.image_id.tolist():
                raise Stage92Stop('Kalite/yönlendirme önbelleği hatalı')
            expected_keys=set(engine.used_models())
            if not set(route.selected_model).issubset(expected_keys):
                raise Stage92Stop('Önbellekte kilitli olmayan model var')
            print('Önceden ölçülmüş TEST kalite/yönlendirmesi yüklendi.')
        else:
            route=infer_quality_and_routes(engine,test,step)
            route.to_csv(route_csv,index=False)
        koru=fixed.copy()
        for key in engine.used_models():
            if key==fixed_key:continue
            mask=route.selected_model.eq(key).to_numpy()
            n=int(mask.sum())
            if n==0:continue
            chosen=test.iloc[np.where(mask)[0]].reset_index(drop=True)
            part_csv=out/f'stage92_cache_specialist_{key.replace(":","_")}.csv'
            if part_csv.exists():
                tmp=pd.read_csv(part_csv,dtype={'image_id':str})
                if tmp.image_id.tolist()!=chosen.image_id.tolist():
                    raise Stage92Stop(f'Uzman model önbelleği kimlikleri değişmiş: {key}')
                probs=tmp[[f'p_{i}' for i in range(len(cfg['classes']))]].to_numpy(dtype=np.float32)
            else:
                print('Yönlendirilen uzman modeli:',key,'görüntü sayısı:',n)
                probs=predict_stage6(engine,chosen,key,step)
                pd.DataFrame({'image_id':chosen.image_id.tolist(),
                              **{f'p_{i}':probs[:,i] for i in range(probs.shape[1])}}).to_csv(part_csv,index=False)
            koru[np.where(mask)[0]]=probs
    if not np.isfinite(koru).all():raise Stage92Stop('KORU-AI olasılıkları geçersiz')
    if dk=='deepdrid' and not np.array_equal(koru,fixed):
        raise Stage92Stop('DeepDRiD sabit ve KORU-AI farklı çıktı verdi; kilit ihlali')
    model_arrays={'P0':P0,'fixed':fixed,'koru_ai':koru}
    preds={name:np.argmax(probs,axis=1).astype(int) for name,probs in model_arrays.items()}

    # STEP 3: prespecified descriptive metrics and paired group bootstrap.
    metric_rows=[];conf={}
    for name,pred in preds.items():
        result,matrix=summary_metrics(test.target.to_numpy(int),pred,cfg['classes'],dk)
        metric_rows.append({'approach':name,**result})
        conf[name]=matrix
        df=pd.DataFrame(matrix,index=[f'true_{x}' for x in cfg['classes']],
                        columns=[f'pred_{x}' for x in cfg['classes']])
        df.to_csv(out/f'stage92_confusion_{name}.csv')
        precision,recall,f1,support=precision_recall_fscore_support(test.target,pred,
                                              labels=list(range(len(cfg['classes']))),zero_division=0)
        pd.DataFrame({'class_name':[str(x) for x in cfg['classes']],
                      'precision':precision,'recall':recall,'f1':f1,'support':support}).to_csv(
                           out/f'stage92_classification_{name}.csv',index=False)
    metrics_df=pd.DataFrame(metric_rows)
    metrics_df.to_csv(out/'stage92_metrics_comparison.csv',index=False)
    b_ci,b_diff=grouped_bootstrap(test,preds,test[cfg['unit']].astype(str).to_numpy(),dk,
                                  n_boot=lock['statistics']['bootstrap_iterations'],
                                  seed=lock['statistics']['seed'])
    b_ci.to_csv(out/'stage92_cluster_bootstrap_intervals.csv',index=False)
    point={(k,m):float(_metrics_from_cm(conf[k])[m]) for k in conf
           for m in _metrics_from_cm(conf[k])}
    b_diff['point_delta']=[point[(r.approach,r.metric)]-point[(r.reference,r.metric)] for r in b_diff.itertuples()]
    b_diff.to_csv(out/'stage92_paired_cluster_bootstrap.csv',index=False)
    routes=route[['image_id','selected_model','route_group']].copy()
    routes['n_images']=1
    routes.groupby(['selected_model','route_group']).n_images.sum().reset_index().to_csv(
                 out/'stage92_routing_counts.csv',index=False)
    # Save predictions, per-arm class probabilities, quality routes: no test optimizations.
    result=test[['image_id',cfg['unit'],'label','target']].copy()
    for name,arr in model_arrays.items():
        result[f'{name}_prediction']=preds[name]
        for c in range(len(cfg['classes'])):
            result[f'{name}_p{c}']=arr[:,c]
    result=result.merge(routes.drop(columns='n_images'),on='image_id',validate='one_to_one')
    result.to_csv(out/'stage92_all_test_predictions.csv',index=False)
    _plot_summary(out,{r['approach']:r for r in metric_rows},cfg['primary'])

    report={'stage':'9.2','dataset':dk,'status':'FINALIZED_LOCKED_TEST_COMPARISON',
            'lock_fingerprint':lock['protocol_fingerprint_sha256'],
            'test_manifest_sha256':split_audit['test_manifest_sha256'],
            'n_test_images':len(test),'n_test_groups':split_audit['n_test_groups'],
            'unit':cfg['unit'],'primary_metric':cfg['primary'],
            'results':{entry['approach']:{k:(None if pd.isna(v) else float(v)) for k,v in entry.items() if k!='approach'}
                       for entry in metric_rows},
            'bootstrap_repeats':2000,'test_used':True,'training_performed':False,
            'policy_or_checkpoint_selected_using_test':False,
            'has_historical_baseline_test_exposure':True,
            'is_blind_independent_external_test':False,
            'clinical_expert_review':'DEFERRED',
            'deepdrid_fixed_and_koru_are_identical_by_design':(dk=='deepdrid'),
            'limits':[
                'Results describe locked comparison on the internal held-out split, not external clinical validation.',
                'Baseline TEST scores were inspected in earlier project stages.',
                'Checkpoint and candidate policy selection reused VAL in stages 6-7.',
                'HAM10000 lesion-level separation does not guarantee patient-level separation.',
                'No clinical expert review; class probabilities are not clinically calibrated.',
                'Cluster bootstrap intervals are descriptive; cannot remove historical selection bias.',
            ]}
    # FINALIZED last: interrupted runs remain resumable, not silently finalized.
    save_json(out/'stage92_FINALIZED.json',report)
    print('\n===== KORU-AI 9.2 / '+dk.upper()+' =====')
    print('Durum: FINALIZED_LOCKED_TEST_COMPARISON')
    print('TEST:',len(test),'görüntü | gruplar:',split_audit['n_test_groups'],'| kapsam: iç ayrılmış TEST (dış test değil)')
    columns=['approach','accuracy','balanced_accuracy','macro_f1']
    if cfg['primary'] not in columns: columns.append(cfg['primary'])
    print(metrics_df[columns].to_string(index=False))
    print('Kilide bağlı sonuç kayıtları:',out)
    print('UYARI: TEST skoruna göre yeni model / eşik / yöntem seçilmedi, seçilmeyecek.')
    return {'status':'FINALIZED','output_dir':str(out),**report}
