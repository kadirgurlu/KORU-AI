# KORU-AI Stage 7.3 — reproducible inference from real image
# Reconstructs Stage 6 pre-processing and Stage 7.1 quality proxies.
# This module NEVER scans test manifests, trains, or selects a best policy.
from pathlib import Path
from PIL import Image, ImageOps
import json, re, hashlib
import cv2
import numpy as np
import torch
from torch import nn
from torchvision import transforms as T
from torchvision.models import mobilenet_v2

CLASS_NAMES = {
  'ham10000':['akiec','bcc','bkl','df','mel','nv','vasc'],
  'deepdrid':[0,1,2,3,4]
}
GROUPS = ['dark','low_contrast','uneven_illumination','blur','noise','clean']
IMAGENET_MEAN = [0.485,0.456,0.406]
IMAGENET_STD = [0.229,0.224,0.225]


def resolve_image(path, root):
    p=Path(str(path))
    if p.is_file():return p
    split=re.split(r'(?i)[\\/]KORU-AI[\\/]',str(path),maxsplit=1)
    if len(split)==2:
        q=Path(root)/Path(split[1].replace('\\','/'))
        if q.is_file():return q
    raise FileNotFoundError(f'Görüntü yok: {path}')


def read_small_image(path,resize_max=256):
    img=cv2.imread(str(path),cv2.IMREAD_REDUCED_COLOR_4)
    if img is None:img=cv2.imread(str(path),cv2.IMREAD_COLOR)
    if img is None:raise OSError(f'Açılamayan görüntü: {path}')
    h,w=img.shape[:2]
    factor=min(1.0,float(resize_max)/max(h,w))
    if factor<1:
        img=cv2.resize(img,(max(16,int(w*factor)),max(16,int(h*factor))),interpolation=cv2.INTER_AREA)
    return img


def roi_mask(img, dataset):
    h,w=img.shape[:2]
    if dataset=='ham10000':
        mask=np.zeros((h,w),np.uint8)
        y0,y1=int(h*.05),max(int(h*.95),int(h*.05)+1)
        x0,x1=int(w*.05),max(int(w*.95),int(w*.05)+1)
        mask[y0:y1,x0:x1]=1
        return mask.astype(bool)
    gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    fg=(gray>15).astype(np.uint8)
    k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9))
    fg=cv2.morphologyEx(fg,cv2.MORPH_CLOSE,k)
    count,labels,stats,_=cv2.connectedComponentsWithStats(fg,8)
    if count>1:
        largest=1+int(np.argmax(stats[1:,cv2.CC_STAT_AREA]))
        fg=(labels==largest).astype(np.uint8)
    fg=cv2.erode(fg,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7)))
    if int(fg.sum())<.12*h*w:
        raise ValueError('Retina ROI güvenilir değil; otomatik çıkarım durduruldu.')
    return fg.astype(bool)


def quality_features(img,dataset):
    mask=roi_mask(img,dataset)
    gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY).astype(np.float32)
    lab=cv2.cvtColor(img,cv2.COLOR_BGR2LAB)
    L=lab[:,:,0].astype(np.float32)
    area=L[mask]
    contrast=float(np.percentile(area,90)-np.percentile(area,10))
    brightness=float(np.median(area))
    sharpness=float(np.var(cv2.Laplacian(gray,cv2.CV_32F,ksize=3)[mask]))
    valid=mask.astype(np.float32)
    gval=cv2.GaussianBlur(L*valid,(0,0),sigmaX=18)
    gweight=cv2.GaussianBlur(valid,(0,0),sigmaX=18)
    local_light=gval/np.maximum(gweight,.02)
    spread=float(np.percentile(local_light[mask],90)-np.percentile(local_light[mask],10))
    gx=cv2.Sobel(gray,cv2.CV_32F,1,0,ksize=3)
    gy=cv2.Sobel(gray,cv2.CV_32F,0,1,ksize=3)
    grad=cv2.magnitude(gx,gy)
    quiet=mask & (grad<=np.percentile(grad[mask],60))
    if dataset=='ham10000':
        residual=np.abs(gray-cv2.medianBlur(gray.astype(np.uint8),3).astype(np.float32))
        noise=float(np.percentile(residual[quiet],75)) if quiet.sum()>30 else float(np.percentile(residual[mask],75))
    else:
        # Exact 13b V2: median on FLOAT32 gray instead of uint8.
        gray_float=cv2.cvtColor(img.astype(np.float32),cv2.COLOR_BGR2GRAY)
        residual=np.abs(gray_float-cv2.medianBlur(gray_float,3))
        gx=cv2.Sobel(gray_float,cv2.CV_32F,1,0,ksize=3)
        gy=cv2.Sobel(gray_float,cv2.CV_32F,0,1,ksize=3)
        grad=cv2.magnitude(gx,gy)
        quiet=mask & (grad<=np.percentile(grad[mask],60))
        samples=residual[quiet] if int(quiet.sum())>30 else residual[mask]
        noise=float(np.percentile(samples,75))
    return dict(brightness=brightness,contrast=contrast,illumination_spread=spread,
                sharpness=sharpness,noise=noise,roi_fraction=float(mask.mean()))


def quality_flags(features,thresholds):
    flags={'dark':features['brightness']<=thresholds['dark'],
           'low_contrast':features['contrast']<=thresholds['low_contrast'],
           'uneven_illumination':features['illumination_spread']>=thresholds['uneven_illumination'],
           'blur':features['sharpness']<=thresholds['blur'],
           'noise':features['noise']>=thresholds['noise']}
    flags['clean']=not any(flags.values())
    return {g:int(flags[g]) for g in GROUPS}


def content_image(image, size, dataset):
    if dataset=='deepdrid':image=ImageOps.exif_transpose(image)
    return ImageOps.contain(image.convert('RGB'),(size,size),method=Image.Resampling.BICUBIC)


def add_padding(small,size):
    canvas=Image.new('RGB',(size,size),(0,0,0))
    canvas.paste(small,((size-small.width)//2,(size-small.height)//2))
    return canvas


def apply_color_norm(small,alpha,reference):
    # Exact 10a Stage 6: LAB a/b, preserve L, train-only mean/std.
    rgb=np.ascontiguousarray(np.asarray(small.convert('RGB'),dtype=np.uint8))
    lab=cv2.cvtColor(rgb,cv2.COLOR_RGB2LAB).astype(np.float32)
    out_lab=lab.copy()
    ref_mu=np.asarray(reference['lab_ab_mean'],dtype=np.float32)
    ref_sd=np.asarray(reference['lab_ab_std'],dtype=np.float32)
    mask=np.ones(rgb.shape[:2],dtype=bool)
    for pos,c in enumerate((1,2)):
        channel=lab[:,:,c]
        mu=float(channel[mask].mean());sd=float(channel[mask].std())
        gain=float(np.clip(float(ref_sd[pos])/max(sd,1e-6),.70,1.40))
        target=(channel-mu)*gain+float(ref_mu[pos])
        delta=np.clip(target-channel,-24.,24.)
        changed=np.clip(channel+alpha*delta,0,255)
        out_lab[:,:,c]=np.where(mask,changed,channel)
    changed=cv2.cvtColor(np.rint(out_lab).astype(np.uint8),cv2.COLOR_LAB2RGB)
    changed[~mask]=rgb[~mask]
    return Image.fromarray(changed,mode='RGB')


def apply_illumination(small,alpha):
    # Exact 09a Stage6: LAB L on resized content BEFORE letterboxing.
    rgb=np.ascontiguousarray(np.asarray(small.convert('RGB'),dtype=np.uint8))
    h,w=rgb.shape[:2]
    lab=cv2.cvtColor(rgb,cv2.COLOR_RGB2LAB)
    L=lab[:,:,0].astype(np.float32)
    valid=np.ones((h,w),dtype=bool)
    m=valid.astype(np.float32)
    factor=max(1,round(min(h,w)/128))
    size=(max(16,round(w/factor)),max(16,round(h/factor)))
    ws=cv2.resize(m,size,interpolation=cv2.INTER_AREA)
    ls=cv2.resize(L*m,size,interpolation=cv2.INTER_AREA)
    sigma=.12*min(h,w)/factor
    bL=cv2.GaussianBlur(ls,(0,0),sigmaX=sigma,sigmaY=sigma,borderType=cv2.BORDER_REFLECT_101)
    bW=cv2.GaussianBlur(ws,(0,0),sigmaX=sigma,sigmaY=sigma,borderType=cv2.BORDER_REFLECT_101)
    back=cv2.resize(bL/np.maximum(bW,1e-4),(w,h),interpolation=cv2.INTER_LINEAR)
    target=float(np.median(back[valid]))
    delta=np.clip(alpha*(target-back),-40.,40.)
    Lnew=np.clip(L+delta,0,255)
    Lnew=np.where(valid,Lnew,L).astype(np.uint8)
    new_lab=lab.copy();new_lab[:,:,0]=Lnew
    corrected=cv2.cvtColor(new_lab,cv2.COLOR_LAB2RGB)
    corrected[~valid]=rgb[~valid]
    return Image.fromarray(corrected,mode='RGB')


def apply_clahe_padded(padded,level):
    clip={'P1':1.5,'P2':2.5,'P3':4.0}[level]
    rgb=np.asarray(padded.convert('RGB')).copy()
    padding=(rgb==0).all(axis=2)
    lab=cv2.cvtColor(rgb,cv2.COLOR_RGB2LAB)
    L,A,B=cv2.split(lab)
    Lnew=cv2.createCLAHE(clipLimit=float(clip),tileGridSize=(8,8)).apply(L)
    new_rgb=cv2.cvtColor(cv2.merge((Lnew,A,B)),cv2.COLOR_LAB2RGB)
    new_rgb[padding]=0
    return Image.fromarray(new_rgb)


def apply_gamma_padded(image, level):
    gamma={'P1':.85,'P2':.70,'P3':.55,'D1':1.15,'D2':1.35,'D3':1.60}[level]
    rgb=np.asarray(image.convert('RGB'),dtype=np.uint8).copy()
    black=(rgb==0).all(axis=2)
    lab=cv2.cvtColor(rgb,cv2.COLOR_RGB2LAB)
    L,A,B=cv2.split(lab)
    lut=np.rint(255.*np.power(np.arange(256,dtype=np.float64)/255.,gamma)).clip(0,255).astype(np.uint8)
    Lnew=cv2.LUT(L,lut)
    result=cv2.cvtColor(cv2.merge((Lnew,A,B)),cv2.COLOR_LAB2RGB)
    result[black]=0
    return Image.fromarray(result)


def apply_gaussian_small(small,level):
    sigma={'P1':.5,'P2':1.,'P3':2.}[level]
    kernel={'P1':5,'P2':7,'P3':13}[level]
    rgb=np.asarray(small.convert('RGB'),dtype=np.uint8)
    filtered=cv2.GaussianBlur(rgb,(kernel,kernel),sigmaX=sigma,sigmaY=sigma,borderType=cv2.BORDER_REFLECT_101)
    return Image.fromarray(filtered)


def apply_median_small(small,level):
    k={'P1':3,'P2':5,'P3':7}[level]
    rgb=np.asarray(small.convert('RGB'),dtype=np.uint8)
    return Image.fromarray(cv2.medianBlur(np.ascontiguousarray(rgb),k),mode='RGB')


def apply_unsharp_small(small,level):
    amount={'P1':.5,'P2':1.,'P3':1.5}[level]
    rgb=np.ascontiguousarray(np.asarray(small.convert('RGB'),dtype=np.uint8))
    lab=cv2.cvtColor(rgb,cv2.COLOR_RGB2LAB)
    L=lab[:,:,0].astype(np.float32)
    blurred=cv2.GaussianBlur(L,(0,0),sigmaX=1.0,sigmaY=1.0,borderType=cv2.BORDER_REFLECT_101)
    sharp=np.clip(L+amount*(L-blurred),0.,255.)
    lab[:,:,0]=np.rint(sharp).astype(np.uint8)
    result=cv2.cvtColor(lab,cv2.COLOR_LAB2RGB)
    return Image.fromarray(result,mode='RGB')


class KoruStage73:
    def __init__(self,root,dataset,policy_path):
        self.root=Path(root)
        self.dataset=dataset.lower()
        assert self.dataset in CLASS_NAMES
        self.classes=CLASS_NAMES[self.dataset]
        self.img_size=224 if self.dataset=='ham10000' else 512
        self.out_dir=self.root/'results'/'stage7_3'/self.dataset
        self.policy_path=Path(policy_path)
        self.policy=json.loads(self.policy_path.read_text(encoding='utf-8'))
        assert self.policy['dataset_key']==self.dataset and self.policy['status']=='FROZEN_RESEARCH_CANDIDATE_NOT_CLINICAL'
        self.quality_path=self.root/'results'/'stage7_quality'/self.dataset/'train_only_quality_thresholds.json'
        self.quality_meta=json.loads(self.quality_path.read_text(encoding='utf-8'))
        assert self.quality_meta['source']=='TRAIN ONLY'
        if self.dataset=='deepdrid':
            assert self.quality_meta['method']=='descriptive_quality_proxies_v2'
        self.thresholds=self.quality_meta['thresholds']
        self.reference=None
        if self.dataset=='ham10000':
            ref_path=self.root/'results'/'stage6_color_normalization'/'ham10000'/'train_lab_chroma_reference.json'
            if not ref_path.is_file(): raise FileNotFoundError(f'Train renk referansı eksik: {ref_path}')
            self.reference=json.loads(ref_path.read_text(encoding='utf-8'))
            assert self.reference['dataset']=='HAM10000' and self.reference['image_size']==224
            assert self.reference['method_version']=='LAB_AB_TRAIN_STATS_V1'
        self.device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self._model_key=None;self._model=None

    def used_models(self):
        names={self.policy['default_model']}
        for d in self.policy['rules'].values():
            if d.get('use_specialist'):names.add(d['candidate'])
        return sorted(names)

    def model_path(self,key):
        method,level=key.split(':')
        assert level in ('P1','P2','P3','D1','D2','D3') and method in ('color_normalization','illumination','clahe','gamma','gaussian','median','sharpening')
        assert key in self.used_models(),f'Politikada izin verilmeyen model: {key}'
        return self.root/'models'/f'stage6_{method}'/self.dataset/f'{self.dataset}_{method}_{level.lower()}_best.pt'

    def verify_checkpoints(self):
        paths={key:str(self.model_path(key)) for key in self.used_models()}
        missing={k:v for k,v in paths.items() if not Path(v).is_file()}
        if missing:
            raise FileNotFoundError('Eksik checkpoint: '+json.dumps(missing,ensure_ascii=False,indent=2))
        return paths

    def choose(self,flags):
        priority=[]
        for rank,g in enumerate(GROUPS):
            rule=self.policy['rules'].get(g)
            if rule and rule.get('use_specialist') and flags.get(g,0):
                priority.append((-float(rule['gain_shrunk']),rank,g,rule['candidate']))
        if priority:
            _,_,g,key=sorted(priority)[0]
            return key,g
        return self.policy['default_model'],'global'

    def process(self,image_path,key):
        path=resolve_image(image_path,self.root)
        with Image.open(path) as img:
            small=content_image(img,self.img_size,self.dataset)
        original=add_padding(small,self.img_size)
        method,level=key.split(':')
        if method=='color_normalization':
            if self.dataset!='ham10000':raise ValueError('Color Norm bu pakette yalnız HAM için kuruldu')
            alpha={'P1':.25,'P2':.50,'P3':.75}[level]
            processed=add_padding(apply_color_norm(small,alpha,self.reference),self.img_size)
        elif method=='illumination':
            alpha={'P1':.25,'P2':.50,'P3':.75}[level]
            processed=add_padding(apply_illumination(small,alpha),self.img_size)
        elif method=='clahe':
            processed=apply_clahe_padded(original,level)
        elif method=='gamma':
            processed=apply_gamma_padded(original,level)
        elif method=='gaussian':
            processed=add_padding(apply_gaussian_small(small,level),self.img_size)
        elif method=='median':
            processed=add_padding(apply_median_small(small,level),self.img_size)
        elif method=='sharpening':
            processed=add_padding(apply_unsharp_small(small,level),self.img_size)
        else:raise ValueError('Desteklenmeyen ön işleme: '+key)
        return original,processed

    def _load(self,key):
        if self._model_key==key and self._model is not None:return self._model
        del self._model
        self._model=None
        if self.device.type=='cuda':torch.cuda.empty_cache()
        ckpt=self.model_path(key)
        if not ckpt.is_file():raise FileNotFoundError(f'Checkpoint bulunamadı: {ckpt}')
        # Trusted self-generated checkpoints only.
        obj=torch.load(ckpt,map_location='cpu',weights_only=True)
        assert list(obj['classes'])==list(self.classes),'Checkpoint sınıfları uyuşmuyor.'
        cfg=obj.get('config',{})
        if cfg.get('image_size') is not None:
            assert int(cfg['image_size'])==self.img_size, 'Checkpoint resim boyutu uyuşmuyor'
        model=mobilenet_v2(weights=None)
        model.classifier[1]=nn.Linear(model.last_channel,len(self.classes))
        model.load_state_dict(obj['model_state'],strict=True)
        model.to(self.device).eval()
        self._model=model;self._model_key=key
        return model

    @torch.inference_mode()
    def run_model(self,image_path,key):
        original,processed=self.process(image_path,key)
        tensor=T.Normalize(mean=IMAGENET_MEAN,std=IMAGENET_STD)(T.ToTensor()(processed)).unsqueeze(0).to(self.device)
        model=self._load(key)
        with torch.autocast(device_type=self.device.type,enabled=(self.device.type=='cuda')):
            logits=model(tensor)
        prob=torch.softmax(logits.float(),dim=1).squeeze(0).cpu().numpy()
        pred=int(prob.argmax())
        return {'pred_index':pred,'pred_label':str(self.classes[pred]),
                'probabilities':[float(x) for x in prob],
                'processed_image':processed,'original_image':original}

    def image_quality(self,image_path):
        img=read_small_image(resolve_image(image_path,self.root),
                             resize_max=int(self.quality_meta.get('image_max_size',256)))
        f=quality_features(img,self.dataset)
        flags=quality_flags(f,self.thresholds)
        return f,flags

    def predict(self,image_path):
        f,flags=self.image_quality(image_path)
        key,route=self.choose(flags)
        result=self.run_model(image_path,key)
        return {'image_path':str(image_path),'dataset':self.dataset,
                'selected_model':key,'route_group':route,'quality_features':f,
                'quality_flags':flags,**result}
