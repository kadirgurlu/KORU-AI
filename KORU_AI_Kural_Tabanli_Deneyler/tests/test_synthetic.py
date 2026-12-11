"""YALNIZCA sentetik görüntülerle birim/entegrasyon testidir, gerçek KORU sonucunu göstermez."""
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import numpy as np
import pandas as pd
import cv2
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import koru_rules as kr


def one_dataset(root, dataset):
    rs=np.random.default_rng(19 if dataset=='ham10000' else 23)
    n_train,n_val=36,18
    rows={}
    for split,n in [('train',n_train),('val',n_val)]:
        data=[]
        for i in range(n):
            image_id=f'{dataset}_{split}_{i:03}'
            y=i%len(kr.CLASSES[dataset])
            base=np.full((256,256,3), 55+((i*19)%160), dtype=np.uint8)
            if dataset=='deepdrid':
                yy,xx=np.ogrid[:256,:256]
                disc=(xx-128)**2+(yy-128)**2<=110**2
                base[~disc]=0
                # retina içi doku
                noise=rs.normal(0,10,(256,256))
                a=np.clip(base[:,:,1].astype(float)+noise,0,255).astype(np.uint8)
                base[:,:,1]=np.where(disc,a,0)
            else:
                noise=rs.normal(0,20,(256,256,3))
                base=np.clip(base.astype(float)+noise,0,255).astype(np.uint8)
            path=root/'synthetic_images'/f'{image_id}.png'
            path.parent.mkdir(parents=True,exist_ok=True)
            ok=cv2.imwrite(str(path),base)
            assert ok
            data.append({'image_id':image_id,'image_path':str(path),
                         kr.GROUPS[dataset]:f'{split}_group_{i//2}',
                         kr.LABELS[dataset]:kr.CLASSES[dataset][y]})
        rows[split]=pd.DataFrame(data)
        folder=root/'splits'/'baseline_prepared'
        folder.mkdir(parents=True,exist_ok=True)
        rows[split].to_csv(folder/f'{dataset}_{split}_manifest.csv',index=False)
    gt=np.asarray([i%len(kr.CLASSES[dataset]) for i in range(n_val)])
    # All archived model VAL predictions are synthetic dummy values, not clinical model outputs.
    for k,path in kr.model_registry(root,dataset).items():
        path.parent.mkdir(parents=True,exist_ok=True)
        pred=(gt+int(sum(map(ord,k))%4))%len(kr.CLASSES[dataset])
        pd.DataFrame({'image_id':rows['val'].image_id,'target':gt,'prediction':pred}).to_csv(path,index=False)


def test_all():
    with TemporaryDirectory(prefix='koru_synthetic_') as tmp:
        root=Path(tmp)
        old=dict(kr.EXPECTED)
        try:
            kr.EXPECTED['ham10000']=(36,18)
            kr.EXPECTED['deepdrid']=(36,18)
            for dk in ['ham10000','deepdrid']:
                one_dataset(root,dk)
                kr.inventory(root,dk)
                kr.extract(root,dk)
                kr.calculate_thresholds(root,dk)
                kr.flags(root,dk)
                kr.qc_plots(root,dk)
                kr.evaluate(root,dk)
                kr.bootstrap(root,dk,reps=30)
                out=kr.paths(root,dk)['output']
                results=pd.read_csv(out/'policy_metrics_val.csv')
                assert len(results)==5
                assert (results.n_images==18).all()
                for p in kr.POLICIES:
                    assert p in set(results.policy)
                ref=pd.read_csv(out/'policy_routes_val.csv')
                assert ref.groupby('policy').size().eq(18).all()
                assert (out/'policy_pair_transitions_val.csv').exists()
                print('SENTETIK TEST PASS:',dk)
        finally:
            kr.EXPECTED.update(old)
    print('Tüm sentetik kontroller PASS, gerçek veri seti kullanılmadı.')

if __name__=='__main__': test_all()
