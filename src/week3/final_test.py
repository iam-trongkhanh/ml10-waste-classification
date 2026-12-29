"""Chốt mô hình đơn nhãn bằng validation và đánh giá 715 ảnh test đúng một lần.
Chạy sau khi hoàn tất notebook 9, không dùng điểm test để chỉnh mô hình.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from torchvision import models, transforms
from torch import nn
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from common import ImageDataset

def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--manifest',type=Path,default=Path('reports/realwaste/manifest.csv'))
    p.add_argument('--img-root',type=Path,default=Path('data/raw'))
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--confirm-final',action='store_true')
    a=p.parse_args()
    if not a.confirm_final: p.error('Chỉ chấm sau khi đã chốt; thêm --confirm-final')
    marker=a.run/'final_lock.json'
    if marker.exists(): raise ValueError('Đợt này đã khóa/chấm; không chọn lại từ kết quả test')
    df=pd.read_csv(a.manifest)
    if df.groupby('dup_group').split.nunique().max()!=1: raise ValueError('Rò rỉ nhóm')
    df=df[df.domain=='realwaste'].copy()
    if df.path.duplicated().any() or df.split.value_counts().to_dict()!={'train':3324,'val':713,'test':715}:
        raise ValueError('Sai bảng chia')
    labels=sorted(df.label.unique())
    val=df[df.split=='val'].sort_values('path')
    rows=[]
    for cfg in ['A','B','C','D']:
        for seed in [0,1,2]:
            tag=f'efficientnet_b0_seed{seed}'
            folder=a.run/cfg
            s=json.loads((folder/'results'/f'{tag}_summary.json').read_text())
            pred=pd.read_csv(folder/'results'/f'{tag}_val_predictions.csv')
            pred.path=pred.path.str.replace('\\','/',regex=False).str.replace(r'^.*?data/raw/','',regex=True)
            pred=pred.sort_values('path')
            if pred.path.tolist()!=val.path.tolist() or pred.label.tolist()!=val.label.tolist():
                raise ValueError('Validation không khớp')
            if not set(pred.pred_label)<=set(labels): raise ValueError('Nhãn lạ')
            f=float(f1_score(pred.label,pred.pred_label,labels=labels,average='macro',zero_division=0))
            if not np.isclose(f,s['val_macro_f1'],atol=1e-7): raise ValueError('Điểm validation không khớp')
            ck=folder/'weights'/f'{tag}.pt'
            if not ck.is_file(): raise FileNotFoundError(ck)
            rows.append(dict(config=cfg,seed=seed,f1=f,checkpoint=str(ck),contrast=bool(s['hparams'].get('contrast',False))))
    tab=pd.DataFrame(rows)
    cfg=tab.groupby('config').f1.mean().sort_values(ascending=False,kind='stable').index[0]
    winner=tab[tab.config==cfg].sort_values(['f1','seed'],ascending=[False,True]).iloc[0].to_dict()
    ck=Path(winner['checkpoint'])
    payload=torch.load(ck,map_location='cpu',weights_only=True)
    if payload['classes']!=labels or payload['model']!='efficientnet_b0': raise ValueError('Checkpoint sai')
    model=models.efficientnet_b0(weights=None)
    model.classifier[1]=nn.Linear(model.classifier[1].in_features,len(labels))
    model.load_state_dict(payload['state_dict'])
    model.to(a.device).eval()
    test=df[df.split=='test'].copy()
    test.path=test.path.map(lambda x:str(a.img_root/x))
    test['y']=test.label.map({c:i for i,c in enumerate(labels)})
    if not test.path.map(lambda x:Path(x).is_file()).all(): raise FileNotFoundError('Thiếu ảnh test')
    from PIL import ImageOps
    tfm=transforms.Compose([*([transforms.Lambda(lambda x:ImageOps.autocontrast(x,cutoff=1))] if winner['contrast'] else []),
        transforms.Resize((224,224)),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    loader=DataLoader(ImageDataset(test,tfm),batch_size=32,shuffle=False,num_workers=0)
    lock=dict(winner,checkpoint_sha256=digest(ck),manifest_sha256=digest(a.manifest),selection='mean validation F1 across three seeds; best seed within winner',test_n=715)
    # Ghi khóa trước khi dự đoán test; nếu lỗi phải kiểm tra nguyên nhân, không xóa để thử cấu hình khác.
    with marker.open('x',encoding='utf-8') as f: json.dump(lock,f,indent=2)
    ys=[];ps=[]
    with torch.inference_mode():
        for x,y in loader:
            ys.extend(y.tolist());ps.extend(model(x.to(a.device)).argmax(1).cpu().tolist())
    f=float(f1_score(ys,ps,labels=list(range(9)),average='macro',zero_division=0))
    result=dict(macro_f1=f,accuracy=float(accuracy_score(ys,ps)),n=len(ys),target_gt_95=f>.95)
    (a.run/'final_test.json').write_text(json.dumps(result,indent=2))
    pd.DataFrame(classification_report(ys,ps,labels=list(range(9)),target_names=labels,output_dict=True,zero_division=0)).T.to_csv(a.run/'final_per_class.csv')
    pd.DataFrame(confusion_matrix(ys,ps,labels=list(range(9))),index=labels,columns=labels).to_csv(a.run/'final_confusion.csv')
    pd.DataFrame(dict(path=test.path.tolist(),label=[labels[i] for i in ys],pred_label=[labels[i] for i in ps])).to_csv(a.run/'final_predictions.csv',index=False)
    print(result)

if __name__=='__main__': main()
