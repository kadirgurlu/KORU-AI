"""KORU-AI 9.3: frozen Stage 9.2 outputs, descriptive/post-hoc analysis ONLY.

- NO model training, model inference, image reads, new thresholds, policy search, p-values.
- Existing test results have already been viewed and cannot serve as unseen validation.
- 2000 group-bootstrap repeats for additional *exploratory* class-recall intervals.
- Place next to 23a/23b notebooks in KORU-AI/notebook/.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             cohen_kappa_score, confusion_matrix,
                             precision_recall_fscore_support)

CONF = {
    'ham10000': {'n':1502, 'groups':1121, 'unit':'lesion_id',
                 'labels':['akiec','bcc','bkl','df','mel','nv','vasc'],
                 'lock':'e13da9e4b50fd11ee0d7c2c82106989acbce08b0eefa402892916d1c715c9eb4',
                 'primary':'macro_f1'},
    'deepdrid': {'n':400, 'groups':100, 'unit':'patient_id',
                'labels':[0,1,2,3,4],
                'lock':'8e2e7ee66ebc47c05f944f185aab2826b2f8db78af231cb9e3b6076f266eeeb1',
                'primary':'qwk'}
}
ARMS=('P0','fixed','koru_ai')
PAIRS=(('fixed','P0'),('koru_ai','P0'),('koru_ai','fixed'))

class Stage93Stop(RuntimeError):
    """9.3 input consistency failure; don't alter source data to bypass it."""


def _sha(path:Path)->str:
    h=hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda:f.read(1024*1024),b''):
            h.update(part)
    return h.hexdigest()


def _json(path:Path):
    return json.loads(path.read_text(encoding='utf-8'))


def _write_json(path:Path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def _need(path:Path):
    if not path.is_file():
        raise Stage93Stop(f'Gerekli Aşama 9.2 kaydı eksik: {path}')
    return path


def _safe_rate(num,den):
    return float(num/den) if den else float('nan')


def _bounded_ci(a):
    v=np.asarray(a,dtype=float)
    v=v[np.isfinite(v)]
    return (float(np.quantile(v,.025)),float(np.quantile(v,.5)),float(np.quantile(v,.975)),int(v.size)) if v.size else (np.nan,np.nan,np.nan,0)


def _load(root,dataset):
    dk=dataset.lower()
    if dk not in CONF:
        raise Stage93Stop('Yalnız ham10000 veya deepdrid destekleniyor')
    cfg=CONF[dk]
    src=root/'results'/'stage9_evaluation'/dk
    prot=root/'results'/'stage9_protocol'/dk/'stage91_protocol_LOCKED.json'
    required=['stage92_FINALIZED.json','stage92_all_test_predictions.csv',
              'stage92_metrics_comparison.csv','stage92_paired_cluster_bootstrap.csv',
              'stage92_split_audit.json']
    files={name:_need(src/name) for name in required}
    _need(prot)
    lock=_json(prot)
    # Validate the *content*, not just the stored 9.1 fingerprint string.
    payload={key:value for key,value in lock.items() if key!='protocol_fingerprint_sha256'}
    computed_lock_hash=hashlib.sha256(json.dumps(payload,ensure_ascii=False,
                       sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')).hexdigest()
    if computed_lock_hash!=lock.get('protocol_fingerprint_sha256'):
        raise Stage93Stop('9.1 kilit içeriği değişmiş veya bozulmuş (SHA-256 uyuşmuyor)')
    final=_json(files['stage92_FINALIZED.json'])
    if lock.get('protocol_fingerprint_sha256')!=cfg['lock'] or final.get('lock_fingerprint')!=cfg['lock']:
        raise Stage93Stop('Aşama 9.1/9.2 kilit parmak izleri beklenen kayıtla uyuşmuyor')
    if lock.get('status')!='LOCKED_PRETEST_RESEARCH_PROTOCOL' or final.get('status')!='FINALIZED_LOCKED_TEST_COMPARISON':
        raise Stage93Stop('Kilit veya nihai test statüsü beklenen değil')
    if (lock.get('dataset_key')!=dk or final.get('dataset')!=dk or
        final.get('primary_metric')!=cfg['primary'] or
        final.get('n_test_images')!=cfg['n'] or final.get('n_test_groups')!=cfg['groups']):
        raise Stage93Stop('Veri seti/ölçüm veya test sayıları kilitli protokolle eşleşmiyor')
    if final.get('policy_or_checkpoint_selected_using_test') is not False:
        raise Stage93Stop('9.2 testten model seçimi kaydı yanlış')
    if lock.get('statistics',{}).get('bootstrap_iterations')!=2000:
        raise Stage93Stop('Aşama 9.1 bootstrap tekrar sayısı farklı')
    split=_json(files['stage92_split_audit.json'])
    if split.get('test_manifest_sha256')!=final.get('test_manifest_sha256'):
        raise Stage93Stop('Test manifest hash uyuşmuyor')
    if any(split.get('overlap',{}).values()):
        raise Stage93Stop('Train/VAL/TEST arasında grup veya görüntü çakışması var')
    df=pd.read_csv(files['stage92_all_test_predictions.csv'],dtype={'image_id':'string',cfg['unit']:'string'},low_memory=False)
    nclasses=len(cfg['labels'])
    required_cols=['image_id',cfg['unit'],'target','selected_model','route_group']
    for arm in ARMS:
        required_cols += [f'{arm}_prediction']+[f'{arm}_p{i}' for i in range(nclasses)]
    missing=set(required_cols)-set(df)
    if missing: raise Stage93Stop(f'Test tahmin tablosunda eksik sütunlar: {sorted(missing)}')
    if len(df)!=cfg['n'] or df.image_id.isna().any() or df.image_id.duplicated().any():
        raise Stage93Stop('Görüntü sayısı/kimlik eşsizliği hatası')
    if df[cfg['unit']].isna().any() or df[cfg['unit']].nunique()!=cfg['groups']:
        raise Stage93Stop('Bağımsız grup kimliği/sayısı hatası')
    if df[required_cols].isna().any().any():
        raise Stage93Stop('Gerekli sütunlarda eksik değer var')
    y=df.target.to_numpy(dtype=int)
    if not np.isin(y,range(nclasses)).all():
        raise Stage93Stop('Geçersiz sınıf etiketi')
    preds={}
    for arm in ARMS:
        pred=df[f'{arm}_prediction'].to_numpy(dtype=int)
        probs=df[[f'{arm}_p{i}' for i in range(nclasses)]].to_numpy(dtype=float)
        if (not np.isfinite(probs).all() or np.any(probs < -1e-6) or np.any(probs > 1+1e-6)
            or not np.allclose(probs.sum(axis=1),1,atol=.0002)):
            raise Stage93Stop(f'{arm}: olasılık toplamı/aralığı geçersiz')
        if not np.isin(pred,range(nclasses)).all() or not np.array_equal(pred,probs.argmax(axis=1)):
            raise Stage93Stop(f'{arm}: tahmin ile argmax uyuşmuyor')
        preds[arm]=pred
    if dk=='deepdrid':
        if not np.array_equal(preds['fixed'],preds['koru_ai']):
            raise Stage93Stop('DeepDRiD sabit ve KORU-AI tahminleri farklı')
        for c in range(nclasses):
            if not np.allclose(df[f'fixed_p{c}'],df[f'koru_ai_p{c}'],atol=1e-10,rtol=0):
                raise Stage93Stop('DeepDRiD olasılıkları sabit ve KORU-AI arasında farklı')
    metrics=pd.read_csv(files['stage92_metrics_comparison.csv'])
    if set(metrics['approach'])!=set(ARMS): raise Stage93Stop('9.2 metrik yaklaşım isimleri beklenen değil')
    for name in ARMS:
        row=metrics.loc[metrics.approach.eq(name)].iloc[0]
        checks={'accuracy':accuracy_score(y,preds[name]),
                'balanced_accuracy':balanced_accuracy_score(y,preds[name]),
                'macro_f1':f1_score(y,preds[name],average='macro',labels=list(range(nclasses)),zero_division=0)}
        if dk=='ham10000':
            mel=cfg['labels'].index('mel')
            p=y==mel
            checks['melanoma_recall']=_safe_rate(np.count_nonzero(p&(preds[name]==mel)),np.count_nonzero(p))
            checks['melanoma_false_negatives']=float(np.count_nonzero(p&(preds[name]!=mel)))
        else:
            checks['qwk']=cohen_kappa_score(y,preds[name],labels=list(range(nclasses)),weights='quadratic')
            checks['grade_error_ge_2_rate']=float(np.mean(np.abs(y-preds[name])>=2))
        for key,val in checks.items():
            if key in row and pd.notna(row[key]) and not np.isclose(float(row[key]),val,atol=1e-6,rtol=0):
                raise Stage93Stop(f'9.2 tablosuyla tutarsız {name} / {key}: {val} != {row[key]}')
    # Verify recorded 9.2 intervals weren't silently mixed up with another dataset.
    intervals=pd.read_csv(files['stage92_paired_cluster_bootstrap.csv'])
    if not {'approach','reference','metric','point_delta','bootstrap_2_5','bootstrap_97_5'}.issubset(intervals):
        raise Stage93Stop('9.2 bootstrap tablosunun sütunları eksik')
    source_hash={name:_sha(path) for name,path in files.items()}
    source_hash['stage91_protocol_LOCKED.json']=_sha(prot)
    return cfg,src,df,y,preds,metrics,intervals,source_hash,final


def _class_metrics(y,preds,cfg):
    rows=[];n=len(cfg['labels'])
    for arm in ARMS:
        p,r,f,s=precision_recall_fscore_support(y,preds[arm],labels=list(range(n)),zero_division=0)
        mat=confusion_matrix(y,preds[arm],labels=list(range(n)))
        for i,name in enumerate(cfg['labels']):
            rows.append({'approach':arm,'class_index':i,'class_name':str(name),
                         'support':int(s[i]),'tp':int(mat[i,i]),'fn':int(s[i]-mat[i,i]),
                         'fp':int(mat[:,i].sum()-mat[i,i]),
                         'precision':float(p[i]),'recall':float(r[i]),'f1':float(f[i])})
    return pd.DataFrame(rows)


def _correctness(y,preds):
    rows=[]
    for candidate,reference in PAIRS:
        a=preds[reference]==y
        b=preds[candidate]==y
        rows.append({'comparison':f'{candidate}_vs_{reference}',
                     'reference':reference,'candidate':candidate,'n_images':len(y),
                     'both_correct':int(np.count_nonzero(a&b)),
                     'correct_to_wrong':int(np.count_nonzero(a&~b)),
                     'wrong_to_correct':int(np.count_nonzero(~a&b)),
                     'both_wrong':int(np.count_nonzero(~a&~b)),
                     'predictions_changed':int(np.count_nonzero(preds[reference]!=preds[candidate])),
                     'net_correct_change':int(np.count_nonzero(~a&b)-np.count_nonzero(a&~b))})
    return pd.DataFrame(rows)


def _discordants(frame,y,preds,cfg):
    out=frame[['image_id',cfg['unit'],'target','selected_model','route_group']].copy()
    out['true_class']=[str(cfg['labels'][i]) for i in y]
    for name in ARMS:
        out[f'{name}_prediction']=[str(cfg['labels'][i]) for i in preds[name]]
        out[f'{name}_correct']=preds[name]==y
    for a,b in [('fixed','P0'),('koru_ai','P0'),('koru_ai','fixed')]:
        out[f'{a}_vs_{b}_changed']=preds[a]!=preds[b]
        out[f'{a}_vs_{b}_helped']=(preds[b]!=y)&(preds[a]==y)
        out[f'{a}_vs_{b}_harmed']=(preds[b]==y)&(preds[a]!=y)
    if cfg['unit']=='patient_id':
        for arm in ARMS:out[f'{arm}_signed_grade_error']=preds[arm]-y
    else:
        out['is_melanoma']=y==cfg['labels'].index('mel')
    focus=out['koru_ai_vs_P0_changed'] | out['fixed_vs_P0_changed']
    return out.loc[focus].reset_index(drop=True)


def _route_diagnostics(frame,y,preds,cfg):
    rows=[]
    # Routing post hoc; these are NOT independent validation subgroups.
    for (route,key),idx in frame.groupby(['route_group','selected_model'],sort=True,dropna=False).groups.items():
        ix=np.asarray(list(idx),dtype=int)
        for arm in ARMS:
            a=preds[arm][ix];t=y[ix]
            row={'route_group':str(route),'selected_model':str(key),'approach':arm,
                 'n_images':len(ix),'n_units':int(frame.iloc[ix][cfg['unit']].nunique()),
                 'accuracy':float(np.mean(a==t)),
                 'mean_abs_grade_error':np.nan}
            if cfg['unit']=='lesion_id':
                mel=cfg['labels'].index('mel')
                pos=(t==mel)
                row.update({'critical_support':int(pos.sum()),
                            'critical_recall':_safe_rate(np.sum(pos&(a==mel)),pos.sum())})
            else:
                pos=t>=3
                row.update({'critical_support':int(pos.sum()),
                            'critical_recall':_safe_rate(np.sum(pos&(a>=3)),pos.sum()),
                            'mean_abs_grade_error':float(np.mean(np.abs(a-t)))})
            rows.append(row)
    return pd.DataFrame(rows)


def _thresholds(y,preds):
    thresholds=[('dr_any',1),('moderate_plus',2),('severe_plus',3)]
    rows=[];transition=[]
    for name,th in thresholds:
        pos=y>=th
        for arm in ARMS:
            pp=preds[arm]>=th
            tp=int(np.sum(pos&pp));fn=int(np.sum(pos&~pp));fp=int(np.sum(~pos&pp));tn=int(np.sum(~pos&~pp))
            rows.append({'threshold':name,'threshold_class_ge':th,'approach':arm,
                         'n_positive':int(pos.sum()),'n_negative':int((~pos).sum()),
                         'tp':tp,'fn':fn,'fp':fp,'tn':tn,
                         'recall':_safe_rate(tp,tp+fn),'precision':_safe_rate(tp,tp+fp),
                         'specificity':_safe_rate(tn,tn+fp)})
        for cand,ref in PAIRS:
            r=preds[ref]>=th;c=preds[cand]>=th
            transition.append({'threshold':name,'candidate':cand,'reference':ref,
                               'n_true_positive':int(pos.sum()),
                               'both_detected':int(np.sum(pos&r&c)),
                               'newly_detected':int(np.sum(pos&~r&c)),
                               'newly_missed':int(np.sum(pos&r&~c)),
                               'missed_by_both':int(np.sum(pos&~r&~c)),
                               'new_false_positives':int(np.sum(~pos&~r&c)),
                               'avoided_false_positives':int(np.sum(~pos&r&~c))})
    return pd.DataFrame(rows),pd.DataFrame(transition)


def _grade_error(y,preds):
    rows=[]
    for arm in ARMS:
        dif=preds[arm]-y
        rows.append({'approach':arm,'n_images':len(y),
                     'mean_abs_grade_error':float(np.mean(np.abs(dif))),
                     'undergraded_n':int(np.sum(dif<0)),
                     'overgraded_n':int(np.sum(dif>0)),
                     'exact_n':int(np.sum(dif==0)),
                     'grade_error_ge_2_n':int(np.sum(np.abs(dif)>=2)),
                     'grade_error_ge_2_rate':float(np.mean(np.abs(dif)>=2))})
    return pd.DataFrame(rows)


def _class_bootstrap(y,preds,groups,cfg,repeats=2000,seed=42):
    """Shared clustered bootstrap draws for class recall, conditional on class support.

    This is a NEW exploratory post-hoc analysis; it does not modify/recompute the
    original 9.2 confidence interval files or establish confirmatory superiority.
    """
    group_codes,unique=pd.factorize(groups,sort=True)
    ng=len(unique); k=len(cfg['labels'])
    support=np.zeros((ng,k),dtype=int)
    tps={arm:np.zeros((ng,k),dtype=int) for arm in ARMS}
    np.add.at(support,(group_codes,y),1)
    for arm in ARMS:
        good=preds[arm]==y
        np.add.at(tps[arm],(group_codes[good],y[good]),1)
    rng=np.random.default_rng(seed)
    # Shared samples guarantee paired comparisons using patient/lesion clusters.
    draws=rng.multinomial(ng,np.full(ng,1/ng),size=repeats)
    b_support=draws@support
    b_tp={arm:draws@tps[arm] for arm in ARMS}
    b_recall={}
    for arm in ARMS:
        b_recall[arm]=np.divide(b_tp[arm],b_support,
                  out=np.full_like(b_tp[arm],np.nan,dtype=float),where=b_support>0)
    rows=[]
    for c,label in enumerate(cfg['labels']):
        for arm in ARMS:
            low,med,high,valid=_bounded_ci(b_recall[arm][:,c])
            rows.append({'class_name':str(label),'class_index':c,'approach':arm,'reference':'',
                         'metric':'recall','point_estimate':_safe_rate(tps[arm][:,c].sum(),support[:,c].sum()),
                         'ci_2_5':low,'ci_50':med,'ci_97_5':high,'valid_repeats':valid,
                         'n_support':int(support[:,c].sum()),
                         'analysis_type':'exploratory_posthoc_group_bootstrap'})
        for arm,ref in PAIRS:
            diff=b_recall[arm][:,c]-b_recall[ref][:,c]
            low,med,high,valid=_bounded_ci(diff)
            point=_safe_rate(tps[arm][:,c].sum(),support[:,c].sum())-_safe_rate(tps[ref][:,c].sum(),support[:,c].sum())
            rows.append({'class_name':str(label),'class_index':c,'approach':arm,'reference':ref,
                         'metric':'recall_delta','point_estimate':point,
                         'ci_2_5':low,'ci_50':med,'ci_97_5':high,'valid_repeats':valid,
                         'n_support':int(support[:,c].sum()),
                         'analysis_type':'exploratory_posthoc_group_bootstrap'})
    return pd.DataFrame(rows)


def _plots(out,classes,transitions,cfg):
    names=[str(x) for x in cfg['labels']]
    recall=classes.pivot(index='class_name',columns='approach',values='recall').reindex(names)
    ax=recall[list(ARMS)].plot(kind='bar',figsize=(11,5.5),rot=35)
    ax.set_ylim(0,1);ax.set_ylabel('Recall');ax.set_title('9.3 — Sınıf bazlı recall (iç test; keşifsel)')
    ax.legend(title='Yöntem')
    plt.tight_layout();plt.savefig(out/'stage93_class_recall.png',dpi=150);plt.close()
    t=transitions.set_index('comparison')[['wrong_to_correct','correct_to_wrong']]
    ax=t.plot(kind='bar',figsize=(10,4.8),rot=15)
    ax.set_ylabel('Görüntü sayısı');ax.set_title('9.3 — Doğru/yanlış geçişleri (aynı test görüntüleri)')
    plt.tight_layout();plt.savefig(out/'stage93_correctness_transitions.png',dpi=150);plt.close()


def _md_table(frame: pd.DataFrame)->str:
    """Markdown table without extra dependency on optional tabulate package."""
    if frame.empty: return 'Kayıt yok.'
    df=frame.copy()
    cols=[str(c) for c in df.columns]
    lines=['| '+' | '.join(cols)+' |', '| '+' | '.join(['---']*len(cols))+' |']
    for row in df.itertuples(index=False,name=None):
        values=[]
        for val in row:
            if pd.isna(val): v='—'
            else: v=str(val)
            values.append(v.replace('|','\\|').replace('\n',' '))
        lines.append('| '+' | '.join(values)+' |')
    return '\n'.join(lines)


def _write_report(out,dk,cfg,metrics,changes,classes,critical,original_ci,final):
    lines=[f'# KORU-AI — Aşama 9.3 / {dk.upper()} — Betimleyici Test Hata Analizi',
           '', '## Veri kaynağı ve yöntem',
           f'- Kaynak: Aşama 9.2 kilitli test tahminleri ({cfg["n"]} görüntü, {cfg["groups"]} {cfg["unit"]}).',
           f'- Birincil metrik: {cfg["primary"]}.',
           '- **Yeni model, hiperparametre, karar eşiği veya yönlendirme kuralı seçilmedi.**',
           '- Tekrar test çıkarımı yapılmadı; yalnızca kaydedilmiş 9.2 tahminleri okundu.',
           '- Sınıf bazlı aralıklar 2.000 grup bootstrap tekrarıyla sonradan keşifsel hesaplandı.',
           '- Aşama 9.2 orijinal bootstrap tablosu değiştirilmeden referans olarak kullanıldı.',
           '', '## Genel test sonuçları (orijinal Aşama 9.2)',
           '',_md_table(metrics.round(6)),
           '', '## Doğru-yanlış geçişleri', '',_md_table(changes),
           '', '## Sınıf bazlı duyarlılık',
           '',_md_table(classes[['approach','class_name','support','fn','recall','precision','f1']].round(5)),
           '','## Önceden kilitlenen istatistiksel karşılaştırmalar',
           '',_md_table(original_ci.round(6)),
           '', '## Klinik yorum ve sınırlılıklar',
           '- Test sonuçlarının incelenmesi bu aşamada yeni bir doğrulama veya model seçim hakkı yaratmaz.',
           '- Görüntü düzeyindeki hatalar bağımsız hasta sayısını temsil etmeyebilir.',
           '- Bootstrap aralıkları seçim yanlılığını veya çoklu karşılaştırma riskini gidermez.',
           '- Sınıf bazlı yeni aralıklar keşifsel olup klinik üstünlük/p-değeri iddiası üretmez.',
           '- Modelin olasılıkları klinik olarak kalibre edilmiş kabul edilmez.',
           '- Daha önce P0 test metriklerine bakılmıştı; değerlendirme tamamen kör/dış test değildir.',
           '- Klinik uzman değerlendirmesi (Aşama 8.3) ertelendi.',
           '- HAM10000 lezyon bazlı ayrım, hasta bazlı ayrımı garanti etmez.' if dk=='ham10000' else
           '- DeepDRiD için sabit CLAHE P2 ile KORU-AI tahminleri tamamen aynıdır; ayrı kazanımlar değildir.',
           '', '## Nihai kayıt',
           f'- 9.1 kilit izi: `{final["lock_fingerprint"]}`.',
           '- 9.2 kayıtları ve checkpoint dosyaları değiştirilmedi.',
           '- Sonuçlar betimleyicidir. Teste bakarak yeni yöntem seçilmeyecek.']
    section_name=('## Önceden tanımlanmış DR eşikleri' if dk=='deepdrid'
                  else '## Melanom hata geçişleri')
    lines[lines.index('## Klinik yorum ve sınırlılıklar'):lines.index('## Klinik yorum ve sınırlılıklar')]=[
          section_name, '',_md_table(critical.round(5)),'']
    (out/'stage93_academic_summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def analyze_dataset(project_root:str|Path,dataset:str)->dict:
    """Only saved 9.2 test predictions. This will NOT open images or model checkpoints."""
    root=Path(project_root)
    dk=dataset.lower()
    cfg,src,df,y,preds,metrics,old_ci,hashes,final=_load(root,dk)
    out=root/'results'/'stage9_analysis'/dk
    out.mkdir(parents=True,exist_ok=True)
    integrity=out/'stage93_source_integrity.json'
    source_doc={'dataset':dk,'lock_fingerprint':cfg['lock'],'source_hashes':hashes,
                'source_dir':str(src),'stage':'9.3'}
    if integrity.exists() and _json(integrity)!=source_doc:
        raise Stage93Stop('9.3 kaynağı önceki çalıştırmaya göre değişmiş: çıktıların üzerine yazılmayacak')
    if not integrity.exists():_write_json(integrity,source_doc)

    cl=_class_metrics(y,preds,cfg)
    tr=_correctness(y,preds)
    disc=_discordants(df,y,preds,cfg)
    routes=_route_diagnostics(df,y,preds,cfg)
    bcls=_class_bootstrap(y,preds,df[cfg['unit']].astype(str).to_numpy(),cfg,
                          repeats=2000,seed=42)
    cl.to_csv(out/'stage93_classwise_metrics.csv',index=False)
    tr.to_csv(out/'stage93_correctness_transitions.csv',index=False)
    disc.to_csv(out/'stage93_discordant_cases.csv',index=False)
    routes.to_csv(out/'stage93_route_diagnostics_exploratory.csv',index=False)
    bcls.to_csv(out/'stage93_class_recall_bootstrap_exploratory.csv',index=False)
    old_ci.to_csv(out/'stage93_stage92_prespecified_bootstrap_reference.csv',index=False)
    critical=pd.DataFrame()
    if dk=='deepdrid':
        critical,critical_transitions=_thresholds(y,preds)
        critical.to_csv(out/'stage93_dr_threshold_metrics.csv',index=False)
        critical_transitions.to_csv(out/'stage93_dr_threshold_transitions.csv',index=False)
        _grade_error(y,preds).to_csv(out/'stage93_grade_error_analysis.csv',index=False)
    else:
        mel=cfg['labels'].index('mel')
        case_rows=[]
        for cand,ref in PAIRS:
            pos=y==mel;r=preds[ref]==mel;c=preds[cand]==mel
            case_rows.append({'candidate':cand,'reference':ref,
                              'n_melanoma_images':int(pos.sum()),
                              'detected_by_both':int(np.sum(pos&r&c)),
                              'newly_detected':int(np.sum(pos&~r&c)),
                              'newly_missed':int(np.sum(pos&r&~c)),
                              'missed_by_both':int(np.sum(pos&~r&~c)),
                              'new_false_positives':int(np.sum(~pos&~r&c)),
                              'avoided_false_positives':int(np.sum(~pos&r&~c))})
        critical=pd.DataFrame(case_rows)
        critical.to_csv(out/'stage93_melanoma_error_transitions.csv',index=False)
    _plots(out,cl,tr,cfg)
    _write_report(out,dk,cfg,metrics,tr,cl,critical,old_ci,final)
    result={'stage':'9.3','dataset':dk,'status':'COMPLETE_POSTHOC_DESCRIPTIVE',
            'original_stage92_status':final['status'],'lock_fingerprint':cfg['lock'],
            'n_test_images':len(df),'n_groups':df[cfg['unit']].nunique(),
            'fixed_equals_koru_all_predictions':bool(np.array_equal(preds['fixed'],preds['koru_ai'])),
            'test_images_reopened':False,'model_inference_performed':False,
            'policy_changed':False,'test_based_selection':False,
            'posthoc_bootstrap_repeats':2000,
            'cautions':['Test scores had previously been viewed; not blind/external validation.',
                        'Exploratory class/route comparisons are descriptive and subject to multiplicity.',
                        'Bootstrap cannot remove model selection bias.',
                        'Clinical expert review Stage 8.3 deferred.'],
            'input_sha256':hashes}
    _write_json(out/'stage93_analysis_summary.json',result)
    print('\nAŞAMA 9.3 /',dk.upper(), 'TAMAMLANDI — betimleyici/keşifsel analiz')
    print('Test görüntüsü:',len(df),'| grup:',result['n_groups'], '| yeniden çıkarım/eğitim: YOK')
    print('\n9.2 NİHAİ METRİKLER (değiştirilmedi):')
    print(metrics.to_string(index=False))
    print('\nMODEL GEÇİŞLERİ:')
    print(tr.to_string(index=False))
    if dk=='ham10000':
        print('\nMELANOM GEÇİŞLERİ:');print(critical.to_string(index=False))
    else:
        print('\nDR EŞİKLERİ:');print(critical[['threshold','approach','n_positive','tp','fn','fp','recall']].to_string(index=False))
    print('\nÇıktı:',out)
    print('Durum:',result['status'])
    print('Uyarı: test sonuçlarına göre yeni model veya eşik seçimi YOK.')
    return {'output_dir':str(out),**result}


def preflight_stage93(project_root:str|Path,dataset:str)->dict:
    """Read-only source check, no output writes; reuses all 9.2 integrity checks."""
    cfg,src,df,y,preds,met,ci,sha,final=_load(Path(project_root),dataset)
    state={'status':'READY_TO_ANALYZE','dataset':dataset.lower(),
           'n_test_images':len(df),'n_groups':int(df[cfg['unit']].nunique()),
           'unit':cfg['unit'],'lock_fingerprint':cfg['lock'],
           'input_folder':str(src),'source_hashes':sha,
           'only_existing_stage92_test_predictions':True,'new_test_inference':False,
           'new_model_selection':False}
    print('AŞAMA 9.3 ÖN KONTROL:',state['status'])
    print('Veri seti:',dataset,'| görüntü:',len(df),'| grup:',state['n_groups'])
    print('9.1 kilidi:',cfg['lock'])
    print('9.2 test metrikleriyle yeniden hesaplama eşleşti.')
    print('Yeni TEST çıkarımı veya model eğitimi YOK.')
    return state
