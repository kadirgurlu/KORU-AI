"""KORU-AI v2: versioned, train+validation-only architecture comparison.

No test manifest, labels, images, predictions or checkpoints are opened here.
Older v1 results/models are never written or modified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

CLASSES = {
    'ham10000': ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc'],
    'deepdrid': [0, 1, 2, 3, 4],
}
DATASET_META = {
    'ham10000': {'label': 'dx', 'group': 'lesion_id', 'size': 224, 'batch': 8, 'n_train': 6981, 'n_val': 1532, 'primary': 'macro_f1'},
    'deepdrid': {'label': 'label', 'group': 'patient_id', 'size': 512, 'batch': 2, 'n_train': 952, 'n_val': 237, 'primary': 'qwk'},
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def load_manifests(root: Path, dataset: str, verify_images=True):
    meta = DATASET_META[dataset]
    classes = CLASSES[dataset]
    folder = root / 'splits' / 'baseline_prepared'
    manifests = {}
    digests = {}
    for split in ('train', 'val'):  # PROHIBITED: test
        path = folder / f'{dataset}_{split}_manifest.csv'
        if not path.is_file():
            raise FileNotFoundError(f'Manifest yok: {path}')
        df = pd.read_csv(path)
        needed = {'image_id', 'image_path', meta['group'], meta['label']}
        if not needed.issubset(df.columns):
            raise ValueError(f'{split}: eksik CSV sütunları: {needed - set(df.columns)}')
        if not df['image_id'].is_unique:
            raise ValueError(f'{split}: duplicate image_id')
        if df[[*needed]].isna().any().any():
            raise ValueError(f'{split}: zorunlu sütunda boş değer')
        # DeepDRiD labels can be read as floats; normalize only when integral.
        if dataset == 'deepdrid':
            v = pd.to_numeric(df[meta['label']], errors='raise')
            if not np.isfinite(v).all() or not ((v % 1) == 0).all():
                raise ValueError(f'{split}: geçersiz DR evresi')
            df[meta['label']] = v.astype(int)
        if not df[meta['label']].isin(classes).all():
            raise ValueError(f'{split}: bilinmeyen etiketler: {df.loc[~df[meta["label"]].isin(classes), meta["label"]].unique()}')
        class_to_idx = {c: i for i, c in enumerate(classes)}
        df['target'] = df[meta['label']].map(class_to_idx).astype(int)
        if verify_images:
            invalid = [str(p) for p in df['image_path'] if not Path(str(p)).is_file()]
            if invalid:
                raise FileNotFoundError(f'{split}: {len(invalid)} görüntü dosyası bulunamadı. Örnek: {invalid[0]}')
        if len(df) != meta[f'n_{split}']:
            raise ValueError(f'{split} görüntü sayısı beklenmedik: {len(df)}; referans {meta[f"n_{split}"]}')
        if not df['target'].value_counts().reindex(range(len(classes)), fill_value=0).gt(0).all():
            raise ValueError(f'{split}: en az bir sınıf boş; eğitim/val metrikleri kıyaslanamaz')
        manifests[split] = df.reset_index(drop=True)
        digests[split] = sha256(path)
    if not set(manifests['train'][meta['group']]).isdisjoint(set(manifests['val'][meta['group']])):
        raise ValueError('Train/val group leakage!')
    if not set(manifests['train']['image_id']).isdisjoint(set(manifests['val']['image_id'])):
        raise ValueError('Train/val image_id leakage!')
    if dataset == 'deepdrid':
        for name, df in manifests.items():
            if 'Overall quality' not in df.columns or not df['Overall quality'].isin([0, 1]).all():
                raise ValueError(f'{name}: Overall quality beklenen 0/1 etiketini taşımıyor')
            eye = df['image_id'].astype(str).str.extract(r'_([lr])\d+$')[0]
            if eye.isna().any():
                raise ValueError(f'{name}: image_id göz kodu bulunamadı')
            df['eye'] = eye
            if df.groupby([meta['group'], 'eye'])['target'].nunique().gt(1).any():
                raise ValueError(f'{name}: aynı gözde çelişkili etiket')
    return manifests, digests


def preflight(root: Path, dataset: str, verify_images=True):
    if not root.is_dir():
        raise FileNotFoundError(f'Proje kökü bulunamadı: {root}')
    frames, digests = load_manifests(root, dataset, verify_images=verify_images)
    meta = DATASET_META[dataset]
    report = {
        'timestamp_utc': datetime.now(timezone.utc).isoformat(),
        'dataset': dataset,
        'project_root': str(root),
        'status': 'PASS',
        'test_read': False,
        'manifest_sha256': digests,
        'splits': {
            split: {
                'images': len(df),
                'groups': int(df[meta['group']].nunique()),
                'counts_by_class': {str(CLASSES[dataset][i]): int(v) for i, v in enumerate(df.target.value_counts().reindex(range(len(CLASSES[dataset])), fill_value=0))}
            } for split, df in frames.items()
        }
    }
    try:
        import torch, torchvision
        report['torch'] = str(torch.__version__)
        report['torchvision'] = str(torchvision.__version__)
        report['cuda_available'] = bool(torch.cuda.is_available())
        report['gpu'] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        if torch.cuda.is_available():
            report['gpu_memory_gb'] = round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2)
        if not report['cuda_available']:
            report['status'] = 'BLOCKED_CUDA'
    except Exception as exc:
        report['status'] = 'BLOCKED_ML_ENV'
        report['ml_environment_error'] = repr(exc)
    # v2-only output directory; v1 files never touched.
    out = root / 'results' / 'koru_v2' / 'preflight'
    out.mkdir(parents=True, exist_ok=True)
    path = out / f'{dataset}_preflight.json'
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f'\nÖn kontrol kaydedildi: {path}')
    return frames, digests


def seed_all(seed: int):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def letterbox(img: Image.Image, size: int, dataset: str):
    if dataset == 'deepdrid':
        img = ImageOps.exif_transpose(img)
    small = ImageOps.contain(img.convert('RGB'), (size, size), method=Image.Resampling.BICUBIC)
    out = Image.new('RGB', (size, size), (0, 0, 0))
    out.paste(small, ((size - small.width) // 2, (size - small.height) // 2))
    return out


def make_loaders(frames, dataset, image_size, batch_size, seed, device):
    import torch
    from torch.utils.data import Dataset, DataLoader
    from torchvision import transforms as T

    normalize = T.Compose([T.ToTensor(), T.Normalize((.485,.456,.406),(.229,.224,.225))])

    class ImgDataset(Dataset):
        def __init__(self, frame):
            self.frame = frame
        def __len__(self):
            return len(self.frame)
        def __getitem__(self, index):
            row = self.frame.iloc[index]
            with Image.open(row.image_path) as im:
                x = normalize(letterbox(im, image_size, dataset))
            return x, int(row.target)

    generator = torch.Generator()
    generator.manual_seed(seed)
    return {
        split: DataLoader(ImgDataset(df), batch_size=batch_size,
                          shuffle=(split == 'train'), num_workers=0,
                          pin_memory=(device.type == 'cuda'), generator=generator)
        for split, df in frames.items()
    }


def build_model(name: str, n_classes: int):
    from torch import nn
    from torchvision.models import (
        mobilenet_v2, MobileNet_V2_Weights,
        efficientnet_b0, EfficientNet_B0_Weights,
    )
    if name == 'mobilenet_v2':
        m = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V2)
        m.classifier[1] = nn.Linear(m.last_channel, n_classes)
        weight_spec = 'MobileNet_V2_Weights.IMAGENET1K_V2'
    elif name == 'efficientnet_b0':
        m = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, n_classes)
        weight_spec = 'EfficientNet_B0_Weights.IMAGENET1K_V1'
    else:
        raise ValueError(name)
    for p in m.features.parameters():
        p.requires_grad = False
    for p in m.classifier.parameters():
        p.requires_grad = True
    return m, weight_spec


def compute_metrics(dataset: str, yt, yp):
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score, cohen_kappa_score
    yt = np.asarray(yt, dtype=int)
    yp = np.asarray(yp, dtype=int)
    n = len(CLASSES[dataset])
    d = {
        'accuracy': float(accuracy_score(yt,yp)),
        'balanced_accuracy': float(balanced_accuracy_score(yt,yp)),
        'macro_f1': float(f1_score(yt,yp,labels=list(range(n)),average='macro',zero_division=0))
    }
    if dataset == 'ham10000':
        i = CLASSES[dataset].index('mel')
        d['melanoma_recall'] = float(recall_score((yt == i).astype(int), (yp == i).astype(int), zero_division=0))
    else:
        d['qwk'] = float(cohen_kappa_score(yt,yp, labels=list(range(n)),weights='quadratic'))
        d['mean_abs_grade_error'] = float(np.abs(yt-yp).mean())
        d['grade_error_ge2_rate'] = float((np.abs(yt-yp) >= 2).mean())
    return d


def run_experiment(root: Path, dataset: str, model_name: str, seed: int,
                   image_size: int | None = None, batch_size: int | None = None,
                   accum_steps: int = 1, device_name: str = 'cuda'):
    import torch
    from torch import nn
    from sklearn.metrics import confusion_matrix, classification_report

    if accum_steps < 1:
        raise ValueError('accum_steps >= 1 gerekli')
    if device_name == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA çalışmıyor. Eğitime başlamadan önce GPU/torch kurulumunu düzelt.')
    device = torch.device(device_name)
    if device.type not in ('cpu', 'cuda'):
        raise ValueError('Sadece cuda veya cpu desteklenir')
    seed_all(seed)
    frames, digests = load_manifests(root, dataset, verify_images=True)
    meta = DATASET_META[dataset]
    image_size = image_size or meta['size']
    batch_size = batch_size or meta['batch']
    if image_size < 64 or batch_size < 1:
        raise ValueError('Geçersiz image_size veya batch_size')

    # Controlled comparison: same dataset, same run config, only architecture changes.
    tag = f'{model_name}_size{image_size}_batch{batch_size}_acc{accum_steps}_seed{seed}'
    run_dir = root / 'results' / 'koru_v2' / dataset / tag
    model_dir = root / 'models' / 'koru_v2' / dataset
    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f'Deney dizini zaten dolu; mevcut çıktılar korunuyor: {run_dir}')
    run_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    ckpt = model_dir / (tag + '_best.pt')
    if ckpt.exists():
        raise FileExistsError(f'Checkpoint zaten var: {ckpt}')

    loaders = make_loaders(frames, dataset, image_size, batch_size, seed, device)
    model, weight_spec = build_model(model_name, len(CLASSES[dataset]))
    model = model.to(device)
    train_counts = frames['train'].target.value_counts().reindex(range(len(CLASSES[dataset])), fill_value=0).to_numpy()
    weights = np.sqrt(len(frames['train']) / (len(CLASSES[dataset]) * train_counts))
    weights /= weights.mean()
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights,dtype=torch.float32,device=device))
    use_amp = device.type == 'cuda'
    primary = meta['primary']
    config = {
        'version':'v2_architecture_ablations', 'dataset':dataset, 'architecture':model_name,
        'pretraining':weight_spec, 'seed':seed, 'classes':CLASSES[dataset],
        'image_size':image_size,'batch_size':batch_size, 'accum_steps':accum_steps,
        'no_augmentation':True,'letterbox':'same_as_stage6', 'preprocessing':'P0 original image only',
        'class_weighting':'sqrt(N/(C*n_class)), normalized by mean',
        'loss':'weighted_cross_entropy', 'head_epochs':3, 'fine_tune_max_epochs':12,
        'lr_head':1e-3, 'lr_fine_tune':1e-4, 'weight_decay':1e-4,'patience':4,
        'last_blocks_unfrozen':3,'optimizer':'AdamW', 'mixed_precision':use_amp,
        'primary_val_metric':primary, 'test_accessed':False,
        'manifest_sha256':digests, 'torch_version':str(torch.__version__)
    }
    (run_dir/'config.json').write_text(json.dumps(config,indent=2,ensure_ascii=False),encoding='utf-8')
    history = []
    best_score = -float('inf')
    best_epoch = -1
    epoch = 0

    @torch.inference_mode()
    def evaluate():
        model.eval()
        yt, yp, prob_rows = [], [], []
        total_loss = 0.
        for xb, yb in loaders['val']:
            xb, yb = xb.to(device,non_blocking=True), yb.to(device,non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                z = model(xb)
                loss = criterion(z, yb)
            probs = torch.softmax(z.float(),dim=1)
            total_loss += float(loss.item()) * len(xb)
            yt.extend(yb.cpu().tolist())
            yp.extend(probs.argmax(dim=1).cpu().tolist())
            prob_rows.append(probs.cpu().numpy())
        return {**compute_metrics(dataset,yt,yp),'val_loss':total_loss/len(loaders['val'].dataset),
                'y_true':np.asarray(yt),'y_pred':np.asarray(yp), 'probs':np.concatenate(prob_rows,axis=0)}

    def one_phase(label, count, lr, finetune):
        nonlocal best_score, best_epoch, epoch
        if finetune:
            for p in model.features[-3:].parameters():
                p.requires_grad = True
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=lr, weight_decay=1e-4)
        scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
        bad = 0
        for _ in range(count):
            epoch += 1
            start = time.perf_counter()
            model.train()
            model.features.eval()  # frozen blocks' BN stats are stable
            if finetune:
                for block in list(model.features.children())[-3:]:
                    block.train()
            total_loss = 0.
            optimizer.zero_grad(set_to_none=True)
            n_batches = len(loaders['train'])
            for i, (xb, yb) in enumerate(loaders['train']):
                xb, yb = xb.to(device,non_blocking=True), yb.to(device,non_blocking=True)
                with torch.autocast(device_type=device.type, enabled=use_amp):
                    loss = criterion(model(xb),yb)
                # Correct normalization for short last accumulation window
                remaining = n_batches - (i // accum_steps) * accum_steps
                window_size = min(accum_steps, remaining)
                scaler.scale(loss / window_size).backward()
                total_loss += float(loss.item()) * len(xb)
                if ((i+1) % accum_steps == 0) or i == n_batches-1:
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
            val = evaluate()
            score = val[primary]
            row = {'epoch':epoch,'phase':label,'train_loss':total_loss/len(loaders['train'].dataset),
                   **{('val_'+k):v for k,v in val.items() if isinstance(v,float)},
                   'seconds':round(time.perf_counter()-start,1)}
            history.append(row)
            pd.DataFrame(history).to_csv(run_dir/'training_history.csv',index=False)
            if np.isfinite(score) and score > best_score + 1e-6:
                best_score, best_epoch, bad = float(score),epoch,0
                torch.save({'model_state':model.state_dict(),'classes':CLASSES[dataset],
                            'config':config,'best_epoch':best_epoch,'best_val_metric':best_score},ckpt)
                marker = ' [BEST]'
            else:
                bad += 1
                marker = ''
            print(f'{dataset} {model_name} | epoch {epoch:02d} {label} | val_{primary}={score:.5f} | val_macro_f1={val["macro_f1"]:.5f}{marker}',flush=True)
            if finetune and bad >= 4:
                print('Early stopping (4 epoch)')
                break

    one_phase('head',3,1e-3,False)
    one_phase('finetune',12,1e-4,True)
    if not ckpt.is_file():
        raise RuntimeError('Eğitim tamamlandı ama checkpoint kaydedilemedi')
    # weights_only=True works because saved values are simple metadata + tensors.
    saved = torch.load(ckpt,map_location=device,weights_only=True)
    model.load_state_dict(saved['model_state'], strict=True)
    val = evaluate()
    metrics = {'dataset':dataset,'split':'validation','architecture':model_name,
               'best_epoch':best_epoch,'selection_metric':primary,
               **{k:float(v) for k,v in val.items() if isinstance(v,float)},
               'n_val_images':len(frames['val'])}
    (run_dir/'val_metrics.json').write_text(json.dumps(metrics,indent=2,ensure_ascii=False),encoding='utf-8')
    pred = frames['val'][['image_id',meta['group'],'target']].copy()
    pred['prediction'] = val['y_pred']
    pred['correct'] = pred['target'].to_numpy() == pred['prediction'].to_numpy()
    for c in range(len(CLASSES[dataset])):
        pred[f'prob_{c}'] = val['probs'][:,c]
    pred.to_csv(run_dir/'val_predictions.csv',index=False)
    cm = confusion_matrix(val['y_true'],val['y_pred'], labels=list(range(len(CLASSES[dataset]))))
    pd.DataFrame(cm,index=CLASSES[dataset],columns=CLASSES[dataset]).to_csv(run_dir/'val_confusion_matrix.csv')
    rep = classification_report(val['y_true'],val['y_pred'], labels=list(range(len(CLASSES[dataset]))),
                                target_names=[str(x) for x in CLASSES[dataset]],output_dict=True,zero_division=0)
    pd.DataFrame(rep).T.to_csv(run_dir/'val_classification_report.csv')
    print('\nDOĞRULAMA SONUCU (TEST KULLANILMADI)')
    print(json.dumps(metrics,ensure_ascii=False,indent=2))
    print('Dosyalar:',run_dir,'\nModel:',ckpt)


def main():
    p = argparse.ArgumentParser(description='KORU-AI v2 preflight and model architecture ablation (train/val only)')
    p.add_argument('--project-root',type=Path,required=True)
    p.add_argument('--dataset',choices=tuple(CLASSES),default='ham10000')
    p.add_argument('--task',choices=['preflight','train'],default='preflight')
    p.add_argument('--model',choices=['mobilenet_v2','efficientnet_b0'],default='mobilenet_v2')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--image-size',type=int,default=None)
    p.add_argument('--batch-size',type=int,default=None)
    p.add_argument('--accum-steps',type=int,default=1)
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    args = p.parse_args()
    root = args.project_root.expanduser().resolve()
    if args.task == 'preflight':
        preflight(root, args.dataset)
    else:
        run_experiment(root, args.dataset, args.model, args.seed,
                       args.image_size,args.batch_size,args.accum_steps,args.device)


if __name__ == '__main__':
    main()
