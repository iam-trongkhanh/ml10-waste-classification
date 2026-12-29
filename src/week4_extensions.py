"""Thí nghiệm bổ sung ML10. Chạy từ gốc repo; chỉ train/val, không đọc ảnh test.
python src/week4_extensions.py --device cuda --out reports/extensions/new
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, hamming_loss,
                             precision_score, recall_score)
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

LABELS = ['cardboard','food organics','glass','metal','miscellaneous trash',
          'paper','plastic','textile trash','vegetation']
SEEDS = (7,19,42)
SHOTS = (1,5,10,20)
C = 0.1
THRESHOLD = .90

def classifier():
    return make_pipeline(StandardScaler(),
                         LogisticRegression(C=C,max_iter=1500,class_weight='balanced'))

def score(y,p):
    return dict(macro_f1=f1_score(y,p,labels=np.arange(len(LABELS)),average='macro',zero_division=0),
                accuracy=accuracy_score(y,p))

def select_shots(y,k,seed):
    rng=np.random.default_rng(seed)
    groups=[rng.permutation(np.flatnonzero(y==i)) for i in range(len(LABELS))]
    if min(map(len,groups))<k: raise ValueError('Không đủ ảnh mỗi lớp')
    return np.concatenate([g[:k] for g in groups])

def pseudo_labels(model, X, indices, threshold=THRESHOLD, cap=50):
    # Không nhận nhãn thật của tập không nhãn.
    prob=model.predict_proba(X[indices])
    confidence=prob.max(axis=1)
    pred=model.classes_[prob.argmax(axis=1)]
    chosen=[]
    for c in model.classes_:
        pool=np.flatnonzero((pred==c)&(confidence>=threshold))
        chosen.extend(pool[np.argsort(-confidence[pool],kind='stable')[:cap]])
    chosen=np.asarray(chosen,dtype=int)
    return indices[chosen],pred[chosen],confidence[chosen]

def small_label_trials(Xtr,ytr,Xva,yva):
    rows=[]; audit=[]
    for seed in SEEDS:
        for k in SHOTS:
            ids=select_shots(ytr,k,seed)
            model=classifier().fit(Xtr[ids],ytr[ids])
            rows.append(dict(seed=seed,shots=k,labeled=len(ids),**score(yva,model.predict(Xva))))
            if k==10:
                rest=np.setdiff1d(np.arange(len(ytr)),ids)
                # Giữ cùng tập có nhãn; chỉ dùng dự đoán trên phần còn lại.
                ii,yp,conf=pseudo_labels(model,Xtr,rest)
                base=score(yva,model.predict(Xva))
                audit.append(dict(seed=seed,method='supervised',labeled=len(ids),unlabeled_pool=len(rest),
                                  pseudo_count=0,**base))
                if len(ii):
                    semi=classifier().fit(Xtr[np.r_[ids,ii]],np.r_[ytr[ids],yp])
                else: semi=model
                audit.append(dict(seed=seed,method='self_training',labeled=len(ids),unlabeled_pool=len(rest),
                                  pseudo_count=len(ii),**score(yva,semi.predict(Xva))))
    return pd.DataFrame(rows),pd.DataFrame(audit)

def pairs_for_split(frame,seed,n_pairs):
    # Hai lớp khác nhau; mỗi thành phần chỉ lấy từ cùng split.
    rng=np.random.default_rng(seed)
    by={i:frame.index[frame.y==i].to_numpy() for i in range(len(LABELS))}
    pairs=[]
    for _ in range(n_pairs):
        c1,c2=rng.choice(len(LABELS),2,replace=False)
        a,b=int(rng.choice(by[c1])),int(rng.choice(by[c2]))
        pairs.append((a,b))
    return pairs

def multihot(y,pairs):
    out=np.zeros((len(pairs),len(LABELS)),dtype=int)
    for i,(a,b) in enumerate(pairs):
        out[i,[int(y[a]),int(y[b])]]=1
    return out

def multi_score(y,p):
    return dict(macro_f1=f1_score(y,p,average='macro',zero_division=0),
                micro_f1=f1_score(y,p,average='micro',zero_division=0),
                precision_micro=precision_score(y,p,average='micro',zero_division=0),
                recall_micro=recall_score(y,p,average='micro',zero_division=0),
                exact_match=accuracy_score(y,p),hamming_loss=hamming_loss(y,p))

def load_data(manifest,root):
    df=pd.read_csv(manifest)
    if df.groupby('dup_group').split.nunique().max()!=1:
        raise ValueError('Nhóm ảnh trùng nằm ở nhiều tập')
    df=df[(df.domain=='realwaste')&df.split.isin(['train','val'])].copy()
    df['y']=df.label.map({v:i for i,v in enumerate(LABELS)})
    if df.y.isna().any() or df.path.duplicated().any(): raise ValueError('Manifest bất thường')
    df.y=df.y.astype(int)
    df['file']=df.path.map(lambda p:str(root/p))
    missing=df[~df.file.map(lambda p:Path(p).is_file())]
    if len(missing): raise FileNotFoundError(missing.file.iloc[0])
    return df.reset_index(drop=True)

def make_embedder(name,device):
    import torch
    from torchvision import models
    if name=='mobilenetv3':
        m=models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.DEFAULT)
    else:
        m=models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    return torch.nn.Sequential(m.features,m.avgpool,torch.nn.Flatten()).eval().to(device)

def embeddings(df,model,device,batch,preprocess='basic',pairs=None):
    import torch
    from PIL import Image,ImageOps
    from torchvision import transforms
    tfm=transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor(),
                            transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    def read(i):
        with Image.open(df.at[i,'file']) as im: return im.convert('RGB')
    def prepare(i):
        if pairs is None: img=read(i)
        else:
            a,b=pairs[i]
            img=Image.new('RGB',(224,224),(128,128,128))
            for j,k in enumerate((a,b)):
                tile=ImageOps.contain(read(k),(112,224))
                img.paste(tile,(j*112+(112-tile.width)//2,(224-tile.height)//2))
        if preprocess=='contrast':
            # Tiền xử lý cố định, không học từ nhãn hoặc validation.
            img=ImageOps.autocontrast(img,cutoff=1)
        return tfm(img)
    ids=list(df.index) if pairs is None else list(range(len(pairs)))
    out=[]
    with torch.inference_mode():
        for start in range(0,len(ids),batch):
            x=torch.stack([prepare(i) for i in ids[start:start+batch]]).to(device)
            out.append(model(x).cpu().numpy())
    return np.concatenate(out)

def single_targets(y):
    return np.eye(len(LABELS),dtype=int)[y]

def multilabel_trial(df,tr,va,model,device,batch,Xtr,Xva,ytr,yva):
    # Ảnh ghép tổng hợp, nhãn kế thừa từ hai ảnh; không phải bộ ảnh nhiều rác thật.
    train_pairs=pairs_for_split(tr,42,len(tr))
    val_pairs=pairs_for_split(va,43,len(va))
    yall=df.y.to_numpy()
    ct=embeddings(df,model,device,batch,pairs=train_pairs)
    cv=embeddings(df,model,device,batch,pairs=val_pairs)
    yt=multihot(yall,train_pairs); yv=multihot(yall,val_pairs)
    head=OneVsRestClassifier(classifier()).fit(np.vstack([Xtr,ct]),np.vstack([single_targets(ytr),yt]))
    rows=[]
    for subset,X,Y in [('single',Xva,single_targets(yva)),('synthetic_pair',cv,yv)]:
        probs=head.predict_proba(X)
        # Ngưỡng 0.5 ấn định trước. Không chọn theo validation.
        pred=(probs>=.5).astype(int)
        rows.append(dict(subset=subset,n=len(Y),threshold=.5,**multi_score(Y,pred)))
        # Mốc cũ chỉ dự đoán đúng một nhãn, không có khả năng trả hai nhãn.
        base=classifier().fit(Xtr,ytr)
        rows.append(dict(subset=subset+'_single_label_baseline',n=len(Y),threshold=None,
                         **multi_score(Y,single_targets(base.predict(X)))))
    pair_rows=[]
    for split,pairs in [('train',train_pairs),('val',val_pairs)]:
        for a,b in pairs:
            pair_rows.append(dict(split=split,path_a=df.at[a,'path'],path_b=df.at[b,'path'],
                                  labels=LABELS[yall[a]]+'|'+LABELS[yall[b]]))
    return pd.DataFrame(rows),pd.DataFrame(pair_rows),head

def evaluate_real(path,root,model,head,device,batch,original):
    # CSV riêng do người dùng gắn đủ nhãn; không lấy nhãn tự sinh làm ground truth.
    ext=pd.read_csv(path).reset_index(drop=True)
    if not {'path','labels'}<=set(ext.columns) or ext.empty or ext.path.duplicated().any():
        raise ValueError('CSV cần path,labels và mỗi ảnh duy nhất')
    targets=[]
    for value in ext.labels:
        names=str(value).split('|')
        if not set(names)<=set(LABELS): raise ValueError('Nhãn lạ hoặc rỗng: '+str(value))
        targets.append([int(c in names) for c in LABELS])
    Y=np.asarray(targets)
    if not np.all(Y.sum(axis=1)>=2): raise ValueError('Ảnh đánh giá đa nhãn cần ít nhất hai nhãn')
    ext['file']=ext.path.map(lambda p:str(root/p))
    hashes={hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in ext.file}
    if len(hashes)!=len(ext) or hashes&set(original.sha256): raise ValueError('Ảnh ngoài trùng dữ liệu gốc hoặc nhau')
    X=embeddings(ext,model,device,batch)
    pred=(head.predict_proba(X)>=.5).astype(int)
    return dict(subset='real_multilabel_external',n=len(Y),threshold=.5,
                labels_with_support=int((Y.sum(axis=0)>0).sum()),**multi_score(Y,pred))

def main():
    import torch
    from torchvision import __version__ as tv_version
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,default=Path('reports/realwaste/manifest.csv'))
    p.add_argument('--img-root',type=Path,default=Path('data/raw'))
    p.add_argument('--out',type=Path,default=Path('reports/extensions/new'))
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--batch-size',type=int,default=32)
    p.add_argument('--real-labels',type=Path,help='CSV ảnh đa nhãn do người gắn nhãn')
    p.add_argument('--real-root',type=Path,default=Path('.'))
    a=p.parse_args()
    if a.out.exists() and any(a.out.iterdir()): raise ValueError('Chọn thư mục kết quả mới, tránh ghi đè')
    a.out.mkdir(parents=True,exist_ok=True)
    df=load_data(a.manifest,a.img_root)
    tr=df[df.split=='train']; va=df[df.split=='val']
    ytr=tr.y.to_numpy(); yva=va.y.to_numpy()
    assert set(tr.dup_group).isdisjoint(va.dup_group)
    torch.manual_seed(42)
    rows=[]
    for name in ['mobilenetv3','efficientnet_b0']:
        model=make_embedder(name,a.device)
        for prep in ['basic','contrast']:
            print('Trích đặc trưng:',name,prep,flush=True)
            Xt=embeddings(tr,model,a.device,a.batch_size,prep)
            Xv=embeddings(va,model,a.device,a.batch_size,prep)
            lr=classifier().fit(Xt,ytr)
            rows.append(dict(model=name,preprocess=prep,train_n=len(tr),val_n=len(va),
                             C=C,**score(yva,lr.predict(Xv))))
            if name=='mobilenetv3' and prep=='basic':
                few,semi=small_label_trials(Xt,ytr,Xv,yva)
                few.to_csv(a.out/'few_shot.csv',index=False)
                semi.to_csv(a.out/'semi_supervised.csv',index=False)
                multi,pairs,head=multilabel_trial(df,tr,va,model,a.device,a.batch_size,Xt,Xv,ytr,yva)
                multi.to_csv(a.out/'multilabel.csv',index=False)
                pairs.to_csv(a.out/'synthetic_pairs.csv',index=False)
                if a.real_labels:
                    ext=evaluate_real(a.real_labels,a.real_root,model,head,a.device,a.batch_size,pd.read_csv(a.manifest))
                    pd.DataFrame([ext]).to_csv(a.out/'multilabel_real.csv',index=False)
        del model
    pd.DataFrame(rows).to_csv(a.out/'ablation.csv',index=False)
    (a.out/'protocol.json').write_text(json.dumps(dict(manifest_sha256=hashlib.sha256(a.manifest.read_bytes()).hexdigest(),
        train_n=len(tr),val_n=len(va),test_used=False,seeds=SEEDS,shots=SHOTS,C=C,pseudo_threshold=THRESHOLD,
        pseudo_cap_per_class=50,multilabel_threshold=.5,torch=torch.__version__,torchvision=tv_version,
        device=a.device),indent=2),encoding='utf-8')
    print('Đã lưu',a.out)

if __name__=='__main__':
    main()
