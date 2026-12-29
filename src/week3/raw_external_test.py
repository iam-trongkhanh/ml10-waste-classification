"""Chấm ảnh thô ngoài thực tế bằng checkpoint đã khóa; không huấn luyện/chọn lại.
So cùng ảnh gốc với quy trình cơ bản và tăng tương phản. Không bỏ resize/normalize.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models, transforms
from PIL import ImageOps
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from common import ImageDataset
from final_test import digest

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--csv',type=Path,required=True)
    p.add_argument('--image-root',type=Path,required=True)
    p.add_argument('--manifest',type=Path,default=Path('reports/realwaste/manifest.csv'))
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    a=p.parse_args()
    lock=json.loads((a.run/'final_lock.json').read_text())
    final=json.loads((a.run/'final_test.json').read_text())
    ck=Path(lock['checkpoint'])
    if digest(ck)!=lock['checkpoint_sha256'] or digest(a.manifest)!=lock['manifest_sha256']:
        raise ValueError('Checkpoint/manifest khác bản đã khóa')
    data=pd.read_csv(a.csv)
    required={'duong_dan_anh','nhan_that'}
    if not required<=set(data.columns) or data.empty or data[list(required)].isna().any().any():
        raise ValueError('CSV cần đường dẫn và nhãn thật; không để trống')
    labels=sorted(pd.read_csv(a.manifest).query("domain=='realwaste'").label.unique())
    data=data.rename(columns={'duong_dan_anh':'path','nhan_that':'label'})
    if data.path.duplicated().any() or not set(data.label)<=set(labels):
        raise ValueError('Ảnh lặp hoặc nhãn không hợp lệ')
    if set(data.label)!=set(labels):
        raise ValueError('Cần đủ 9 lớp để tính Macro-F1 so sánh')
    paths=[a.image_root/str(x) for x in data.path]
    hashes=[digest(x) for x in paths]
    if len(set(hashes))!=len(hashes): raise ValueError('Ảnh ngoài trùng tệp')
    source=pd.read_csv(a.manifest)
    if 'sha256' in source and set(hashes)&set(source.sha256.astype(str)):
        raise ValueError('Ảnh ngoài trùng dữ liệu gốc')
    data['path']=[str(x) for x in paths]
    data['y']=data.label.map({c:i for i,c in enumerate(labels)})
    payload=torch.load(ck,map_location='cpu',weights_only=True)
    if payload['classes']!=labels or payload['model']!='efficientnet_b0':
        raise ValueError('Checkpoint không đúng bài 9 lớp')
    model=models.efficientnet_b0(weights=None)
    model.classifier[1]=nn.Linear(model.classifier[1].in_features,len(labels))
    model.load_state_dict(payload['state_dict'])
    model.to(a.device).eval()
    dest=a.run/'raw_external'
    dest.mkdir(exist_ok=False)
    protocol=dict(checkpoint_sha256=digest(ck),manifest_sha256=digest(a.manifest),
                  csv_sha256=digest(a.csv),final_test_macro_f1=final['macro_f1'],
                  locked_contrast=bool(lock['contrast']),n=len(data),
                  external_near_duplicates_review='manual review required',
                  source_hash_checked='sha256' in source)
    (dest/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    rows=[]
    frame=pd.DataFrame({'path':data.path,'label':data.label,'sha256':hashes})
    for contrast in [False,True]:
        name='contrast' if contrast else 'basic'
        tfm=transforms.Compose([*([transforms.Lambda(lambda x:ImageOps.autocontrast(x,cutoff=1))] if contrast else []),
            transforms.Resize((224,224)),transforms.ToTensor(),
            transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
        loader=DataLoader(ImageDataset(data,tfm),batch_size=32,shuffle=False,num_workers=0)
        ys=[];ps=[]
        with torch.inference_mode():
            for x,y in loader:
                ys.extend(y.tolist())
                ps.extend(model(x.to(a.device)).argmax(1).cpu().tolist())
        f=float(f1_score(ys,ps,labels=list(range(9)),average='macro',zero_division=0))
        rows.append(dict(pipeline=name,locked_pipeline=contrast==bool(lock['contrast']),
                         n=len(ys),macro_f1=f,accuracy=float(accuracy_score(ys,ps)),
                         target_gt_95=f>.95))
        frame['pred_'+name]=[labels[i] for i in ps]
        pd.DataFrame(confusion_matrix(ys,ps,labels=list(range(9))),index=labels,columns=labels).to_csv(dest/f'confusion_{name}.csv')
        pd.DataFrame({'label':labels,'f1':f1_score(ys,ps,labels=list(range(9)),average=None,zero_division=0),
                      'support':np.bincount(ys,minlength=9)}).to_csv(dest/f'per_class_{name}.csv',index=False)
    pd.DataFrame(rows).to_csv(dest/'raw_comparison.csv',index=False)
    frame.to_csv(dest/'predictions.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print('Không dùng kết quả này để chọn lại mô hình. Ảnh phải được gắn nhãn trước khi dự đoán.')

if __name__=='__main__': main()
