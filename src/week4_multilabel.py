"""Tinh chỉnh đa nhãn EfficientNet-B0: BCE đối chứng và binary focal.
Dùng ảnh đơn và ghép tổng hợp; không đọc test gốc. Chỉ chấm ảnh thật ngoài nếu có CSV nhãn thật.
"""
import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image, ImageOps
from sklearn.metrics import f1_score
from week4_extensions import LABELS, load_data, pairs_for_split, multi_score

sys.path.insert(0, str(Path(__file__).resolve().parent/'week3'))
from losses import BinaryFocalLoss
from common import set_seed

class WasteDataset(Dataset):
    def __init__(self, df, rows, train=False):
        self.df, self.rows = df, rows
        self.tfm=transforms.Compose([
            transforms.Resize((224,224)),
            *([transforms.RandomHorizontalFlip(), transforms.ColorJitter(.15,.15,.15,.02)] if train else []),
            transforms.ToTensor(), transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    def __len__(self): return len(self.rows)
    def read(self,i):
        with Image.open(self.df.at[i,'file']) as img: return img.convert('RGB')
    def __getitem__(self,i):
        row=self.rows[i]
        a,b=row['a'],row['b']
        img=self.read(a)
        if b is not None:
            canvas=Image.new('RGB',(224,224),(128,128,128))
            for j,t in enumerate([img,self.read(b)]):
                tile=ImageOps.contain(t,(112,224))
                canvas.paste(tile,(112*j+(112-tile.width)//2,(224-tile.height)//2))
            img=canvas
        return self.tfm(img),torch.tensor(row['y'],dtype=torch.float32)

def make_rows(df,subset,seed):
    rows=[]
    for a in subset.index:
        y=np.eye(len(LABELS),dtype=int)[df.at[a,'y']]
        rows.append(dict(a=int(a),b=None,y=y,kind='single'))
    for a,b in pairs_for_split(subset,seed,len(subset)):
        y=np.zeros(len(LABELS),dtype=int)
        y[[df.at[a,'y'],df.at[b,'y']]]=1
        rows.append(dict(a=a,b=b,y=y,kind='synthetic_pair'))
    return rows

def external_rows(csv,root,manifest):
    df=pd.read_csv(csv).reset_index(drop=True)
    if not {'path','labels'}<=set(df.columns) or df.empty or df.path.duplicated().any():
        raise ValueError('CSV cần path,labels; mỗi ảnh duy nhất')
    df['file']=df.path.map(lambda p:str(root/p))
    hashes=[hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in df.file]
    if len(set(hashes))!=len(hashes) or set(hashes)&set(manifest.sha256):
        raise ValueError('Ảnh ngoài bị trùng tệp')
    rows=[]
    for i,r in df.iterrows():
        names=set(str(r.labels).split('|'))
        if len(names)<2 or not names<=set(LABELS): raise ValueError('Nhãn ngoài không hợp lệ')
        rows.append(dict(a=i,b=None,y=np.array([int(c in names) for c in LABELS]),kind='real_external'))
    return df,rows

@torch.inference_mode()
def predict(model,loader,device):
    model.eval()
    y,p=[],[]
    for x,t in loader:
        y.append(t.numpy().astype(int))
        p.append(torch.sigmoid(model(x.to(device))).cpu().numpy())
    return np.concatenate(y),np.concatenate(p)

def metrics(y,prob):
    pred=(prob>=.5).astype(int)
    return multi_score(y,pred)

def run(a,df,train,val,method,seed):
    set_seed(seed)
    device=torch.device(a.device)
    gen=torch.Generator().manual_seed(seed)
    tr=DataLoader(WasteDataset(df,train,True),batch_size=a.batch_size,shuffle=True,generator=gen,num_workers=0)
    va=DataLoader(WasteDataset(df,val),batch_size=a.batch_size,shuffle=False,num_workers=0)
    net=models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    net.classifier[1]=nn.Linear(net.classifier[1].in_features,len(LABELS))
    net.to(device)
    ys=np.stack([r['y'] for r in train])
    pos=ys.sum(axis=0)
    weight=torch.tensor((len(ys)-pos)/np.maximum(pos,1),dtype=torch.float32,device=device)
    loss=BinaryFocalLoss(weight,0 if method=='bce' else 2)
    history=[]; best=-1.; best_state=None
    for phase,epochs in [(1,3),(2,a.epochs)]:
        for param in net.features.parameters(): param.requires_grad=(phase==2)
        opt=torch.optim.AdamW([{'params':net.classifier.parameters(),'lr':1e-3 if phase==1 else 3e-4}]
            +([{'params':net.features.parameters(),'lr':1e-4}] if phase==2 else []),weight_decay=1e-4)
        bad=0; phase_best=-1.; phase_state=None
        for ep in range(1,epochs+1):
            net.train()
            if phase==1: net.features.eval()
            total=0.
            for x,y in tr:
                opt.zero_grad(set_to_none=True)
                y=y.to(device); x=x.to(device)
                v=loss(net(x),y);v.backward();opt.step()
                total+=v.item()*len(y)
            y,p=predict(net,va,device)
            result=metrics(y,p)
            f=result['macro_f1']
            history.append(dict(phase=phase,epoch=ep,train_loss=total/len(train),**result))
            print(method,seed,phase,ep,round(f,4),flush=True)
            if f>phase_best:
                phase_best=f;phase_state=copy.deepcopy(net.state_dict());bad=0
            else: bad+=1
            if f>best: best=f;best_state=copy.deepcopy(net.state_dict())
            if bad>=5: break
        net.load_state_dict(phase_state)
    net.load_state_dict(best_state)
    y,p=predict(net,va,device)
    kinds=np.array([r['kind'] for r in val])
    rows=[]; per=[]
    for kind in ['all','single','synthetic_pair']:
        mask=np.ones(len(y),bool) if kind=='all' else kinds==kind
        rows.append(dict(method=method,seed=seed,subset=kind,n=int(mask.sum()),**metrics(y[mask],p[mask])))
        per.append(dict(method=method,seed=seed,subset=kind,**dict(zip(LABELS,
              f1_score(y[mask],(p[mask]>=.5).astype(int),average=None,zero_division=0)))))
    dest=a.out/f'{method}_seed{seed}'
    dest.mkdir()
    pd.DataFrame(history).to_csv(dest/'history.csv',index=False)
    # Lưu cả xác suất và nhãn, để kiểm tra lại chỉ số.
    frame=pd.DataFrame({'subset':kinds,'path_a':[df.at[r['a'],'path'] for r in val],
                        'path_b':[df.at[r['b'],'path'] if r['b'] is not None else '' for r in val]})
    for j,name in enumerate(LABELS):
        frame['true_'+name]=y[:,j];frame['prob_'+name]=p[:,j]
    frame.to_csv(dest/'validation_predictions.csv',index=False)
    torch.save(dict(state_dict=net.state_dict(),classes=LABELS,threshold=.5,model='efficientnet_b0'),dest/'model.pt')
    return rows,per

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,default=Path('reports/realwaste/manifest.csv'))
    p.add_argument('--img-root',type=Path,default=Path('data/raw'))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--batch-size',type=int,default=32)
    p.add_argument('--epochs',type=int,default=15)
    p.add_argument('--seeds',type=int,nargs='+',default=[0,1,2])
    p.add_argument('--real-labels',type=Path)
    p.add_argument('--real-root',type=Path,default=Path('.'))
    a=p.parse_args()
    if a.epochs<1 or a.batch_size<1 or len(set(a.seeds))!=len(a.seeds): raise ValueError('Tham số sai')
    a.out.mkdir(parents=True,exist_ok=False)
    df=load_data(a.manifest,a.img_root)
    tr,va=df[df.split=='train'],df[df.split=='val']
    if (len(tr),len(va))!=(3324,713): raise ValueError('Sai tập đã khóa')
    train,val=make_rows(df,tr,42),make_rows(df,va,43)
    assert set(tr.dup_group).isdisjoint(va.dup_group)
    rows=[];per=[]
    for method in ['bce','focal']:
        for seed in a.seeds:
            r,c=run(a,df,train,val,method,seed);rows+=r;per+=c
    tab=pd.DataFrame(rows)
    tab.to_csv(a.out/'multilabel_finetune.csv',index=False)
    pd.DataFrame(per).to_csv(a.out/'per_class.csv',index=False)
    # Chốt phương pháp theo trung bình seed trên validation; chốt seed tốt nhất của phương pháp đó.
    overall=tab[tab.subset=='all']
    method=overall.groupby('method').macro_f1.mean().sort_values(ascending=False,kind='stable').index[0]
    chosen=overall[overall.method==method].sort_values(['macro_f1','seed'],ascending=[False,True]).iloc[0]
    ck=a.out/f'{method}_seed{int(chosen.seed)}'/'model.pt'
    protocol=dict(method=method,seed=int(chosen.seed),validation_macro_f1=float(chosen.macro_f1),
                  manifest_sha256=hashlib.sha256(a.manifest.read_bytes()).hexdigest(),
                  checkpoint_sha256=hashlib.sha256(ck.read_bytes()).hexdigest(),
                  threshold=.5,train_n=len(train),val_n=len(val),test_used=False,
                  synthetic_labels=True,epochs=a.epochs,seeds=a.seeds)
    (a.out/'locked.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    if a.real_labels:
        ext,external=external_rows(a.real_labels,a.real_root,pd.read_csv(a.manifest))
        net=models.efficientnet_b0(weights=None)
        net.classifier[1]=nn.Linear(net.classifier[1].in_features,len(LABELS))
        net.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True)['state_dict'])
        net.to(a.device)
        y,prob=predict(net,DataLoader(WasteDataset(ext,external),batch_size=a.batch_size),torch.device(a.device))
        pd.DataFrame([dict(n=len(y),labels_with_support=int((y.sum(0)>0).sum()),**metrics(y,prob))]).to_csv(a.out/'real_external.csv',index=False)
        pd.DataFrame(prob,columns=LABELS).assign(path=ext.path).to_csv(a.out/'real_probabilities.csv',index=False)
    print(tab.to_string(index=False))

if __name__=='__main__': main()
