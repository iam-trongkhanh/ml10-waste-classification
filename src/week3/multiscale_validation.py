"""Fixed multi-resolution inference on three trained classifiers; no training or test."""
import argparse,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from torch import nn
from torchvision import models
from sklearn.metrics import f1_score,accuracy_score
from common import load_manifest
from transfer import make_loaders
from ensemble_validation import predict,sha

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',default='cpu')
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    device=torch.device(a.device)
    args=SimpleNamespace(manifest='reports/realwaste/manifest.csv',img_root='data/raw',path_col='path',label_col='label',split_col='split',domain_col='domain',domain='realwaste',classes=None,img_size=224,batch_size=32,workers=2,rotation=12,contrast=False)
    manifest=pd.read_csv(args.manifest)
    assert manifest.groupby('dup_group').split.nunique().max()==1
    df,classes=load_manifest(args)
    assert len(classes)==9 and df.split.value_counts().to_dict()=={'train':3324,'val':713}
    sizes=(192,224,256,288)
    loaders={}
    for size in sizes:
        args.img_size=size
        _,loaders[size]=make_loaders(df,args)
    outputs={size:[] for size in sizes}
    sources=[]
    y_ref=None
    for seed in range(3):
        matches=list((a.weights/f'ml10-A-seed{seed}').rglob(f'efficientnet_b0_seed{seed}.pt'))
        assert len(matches)==1
        ck=matches[0]
        payload=torch.load(ck,map_location='cpu',weights_only=True)
        assert payload['classes']==classes and payload['model']=='efficientnet_b0'
        model=models.efficientnet_b0(weights=None)
        model.classifier[1]=nn.Linear(model.classifier[1].in_features,9)
        model.load_state_dict(payload['state_dict'])
        model.to(device)
        sources.append(dict(seed=seed,sha256=sha(ck),contrast=False))
        for size in sizes:
            y,p1,p2=predict(model,loaders[size],device)
            if y_ref is None:y_ref=y
            else:np.testing.assert_array_equal(y_ref,y)
            outputs[size].append((p1+p2)/2)
            print('Inference complete:',seed,size,flush=True)
        del model,payload
    averaged={size:np.mean(values,axis=0) for size,values in outputs.items()}
    # Predetermined groups with equal weight; no fitted weights or test access.
    groups=[(224,),(192,224,256),(224,256),(224,256,288),(192,224,256,288)]
    rows=[];best=None
    for scales in groups:
        prob=np.mean([averaged[s] for s in scales],axis=0)
        pred=prob.argmax(1)
        row=dict(scales=list(scales),macro_f1=float(f1_score(y_ref,pred,labels=list(range(9)),average='macro',zero_division=0)),accuracy=float(accuracy_score(y_ref,pred)))
        rows.append(row)
        print(row,flush=True)
        if best is None or row['macro_f1']>best['macro_f1']:
            best=dict(row,models=sources,classes=classes,flip_tta=True,manifest_sha256=sha(args.manifest),test_used=False)
            v=df[df.split=='val'][['path','label']].copy()
            v['pred_label']=[classes[i] for i in pred]
            for j,c in enumerate(classes): v['prob_'+c]=prob[:,j]
            v.to_csv(a.out/'best_predictions.csv',index=False)
    pd.DataFrame(rows).to_csv(a.out/'comparison.csv',index=False)
    (a.out/'best.json').write_text(json.dumps(best,indent=2))
    print('BEST:',json.dumps(best),flush=True)
if __name__=='__main__': main()
