"""Compare fixed ensembles of completed RealWaste classifiers, validation only.
No training, no test, no weighting fitted to validation. Preserve every candidate.
"""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from torch import nn
from torchvision import models
from sklearn.metrics import f1_score, accuracy_score
from common import load_manifest
from transfer import make_loaders

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

@torch.inference_mode()
def predict(model,loader,device):
    model.eval()
    all_y=[];plain=[];flipped=[]
    for x,y in loader:
        x=x.to(device)
        plain.append(model(x).float().softmax(1).cpu().numpy())
        flipped.append(model(x.flip(-1)).float().softmax(1).cpu().numpy())
        all_y.extend(y.tolist())
    return np.asarray(all_y),np.concatenate(plain),np.concatenate(flipped)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--manifest',default='reports/realwaste/manifest.csv')
    p.add_argument('--img-root',default='data/raw')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    device=torch.device(a.device)
    manifest=pd.read_csv(a.manifest)
    assert manifest.groupby('dup_group').split.nunique().max()==1
    args=SimpleNamespace(manifest=a.manifest,img_root=a.img_root,path_col='path',label_col='label',
        split_col='split',domain_col='domain',domain='realwaste',classes=None,img_size=224,
        batch_size=32,workers=2,rotation=12,contrast=False)
    df,classes=load_manifest(args)
    assert len(classes)==9 and df.split.value_counts().to_dict()=={'train':3324,'val':713}
    preds={}; sources={}; y_ref=None
    for cfg in ['A','B']:
        args.contrast=cfg=='B'
        _,loader=make_loaders(df,args)
        for seed in range(3):
            name=f'{cfg}{seed}'
            found=list((a.weights/f'ml10-{cfg}-seed{seed}').rglob(f'efficientnet_b0_seed{seed}.pt'))
            if len(found)!=1: raise ValueError(f'Expected one checkpoint for {name}: {found}')
            ck=found[0]
            payload=torch.load(ck,map_location='cpu',weights_only=True)
            assert payload['classes']==classes and payload['model']=='efficientnet_b0'
            model=models.efficientnet_b0(weights=None)
            model.classifier[1]=nn.Linear(model.classifier[1].in_features,9)
            model.load_state_dict(payload['state_dict'])
            y,plain,flip=predict(model.to(device),loader,device)
            if y_ref is None: y_ref=y
            else: np.testing.assert_array_equal(y_ref,y)
            preds[name]=(plain,(plain+flip)/2)
            sources[name]=dict(config=cfg,seed=seed,sha256=sha(ck),contrast=args.contrast)
            del model,payload
            print('Inference complete:',name,flush=True)
    groups={k:[k] for k in preds}
    groups.update(A_3=['A0','A1','A2'], B_3=['B0','B1','B2'],
                  AB_6=['A0','A1','A2','B0','B1','B2'])
    rows=[];best=None
    for group,members in groups.items():
        for flip in (False,True):
            prob=np.mean([preds[k][int(flip)] for k in members],axis=0)
            pred=prob.argmax(1)
            row=dict(candidate=group,flip_tta=flip,models=len(members),
                     macro_f1=float(f1_score(y_ref,pred,labels=list(range(9)),average='macro',zero_division=0)),
                     accuracy=float(accuracy_score(y_ref,pred)))
            rows.append(row)
            if best is None or row['macro_f1']>best['macro_f1']:
                best=dict(row,members=[sources[k] for k in members],classes=classes,
                          manifest_sha256=sha(a.manifest),test_used=False)
                v=df[df.split=='val'][['path','label']].copy()
                v['pred_label']=[classes[i] for i in pred]
                for j,c in enumerate(classes): v['prob_'+c]=prob[:,j]
                v.to_csv(a.out/'best_predictions.csv',index=False)
            print(row,flush=True)
    pd.DataFrame(rows).sort_values('macro_f1',ascending=False).to_csv(a.out/'comparison.csv',index=False)
    (a.out/'best.json').write_text(json.dumps(best,indent=2))
    print('BEST:',json.dumps(best),flush=True)

if __name__=='__main__': main()
