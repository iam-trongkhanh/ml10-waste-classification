"""Continue the actual 94.40% RealWaste checkpoint. Never read test images."""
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
from common import load_manifest, set_seed
from transfer import make_loaders, train_epoch
from losses import WeightedFocalLoss

def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

@torch.inference_mode()
def evaluate(net, loader, device, flip=False):
    net.eval()
    ys=[]; ps=[]
    for x,y in loader:
        x=x.to(device)
        probs=net(x).float().softmax(1)
        if flip:
            probs=(probs+net(x.flip(-1)).float().softmax(1))/2
        ys.extend(y.tolist());ps.extend(probs.cpu().numpy())
    return np.array(ys),np.array(ps)

def score(y,p):
    pred=p.argmax(1)
    return dict(macro_f1=float(f1_score(y,pred,labels=list(range(9)),average='macro',zero_division=0)),
                accuracy=float(accuracy_score(y,pred)))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--manifest',default='reports/realwaste/manifest.csv')
    p.add_argument('--img-root',default='data/raw')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--epochs',type=int,default=6)
    p.add_argument('--gamma',type=float,default=2.)
    p.add_argument('--seed',type=int,default=1)
    a=p.parse_args()
    if a.epochs<0: raise ValueError('epochs must be nonnegative')
    set_seed(a.seed)
    device=torch.device(a.device)
    manifest=pd.read_csv(a.manifest)
    assert manifest.groupby('dup_group').split.nunique().max()==1
    args=SimpleNamespace(manifest=a.manifest,img_root=a.img_root,path_col='path',label_col='label',
        split_col='split',domain_col='domain',domain='realwaste',classes=None,
        img_size=224,batch_size=32,workers=2,rotation=12,contrast=False)
    df,classes=load_manifest(args)
    assert len(classes)==9 and df.split.value_counts().to_dict()=={'train':3324,'val':713}
    tr,va=make_loaders(df,args)
    payload=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    if payload['classes']!=classes or payload['model']!='efficientnet_b0':
        raise ValueError('Checkpoint is not the locked nine-class EfficientNet-B0')
    net=models.efficientnet_b0(weights=None)
    net.classifier[1]=nn.Linear(net.classifier[1].in_features,9)
    net.load_state_dict(payload['state_dict']);net.to(device)
    a.out.mkdir(parents=True,exist_ok=False)
    (a.out/'protocol.json').write_text(json.dumps(dict(source_sha256=digest(a.checkpoint),
         manifest_sha256=digest(a.manifest),epochs=a.epochs,gamma=a.gamma,seed=a.seed,
         test_used=False,lr_backbone=2e-5,lr_head=6e-5),indent=2))
    history=[];best=-1.;best_single=-1.
    def inspect(epoch):
        nonlocal best,best_single
        for flip in (False,True):
            y,probs=evaluate(net,va,device,flip)
            row=dict(epoch=epoch,flip_tta=flip,**score(y,probs))
            history.append(row)
            print(row,flush=True)
            if not flip and row['macro_f1']>best_single:
                best_single=row['macro_f1']
                torch.save(dict(state_dict={k:v.detach().cpu() for k,v in net.state_dict().items()},
                    classes=classes,model='efficientnet_b0',img_size=224,contrast=False,flip_tta=False),
                    a.out/'best_single.pt')
            if row['macro_f1']>best:
                best=row['macro_f1']
                torch.save(dict(state_dict={k:v.detach().cpu() for k,v in net.state_dict().items()},
                    classes=classes,model='efficientnet_b0',img_size=224,contrast=False,flip_tta=flip),
                    a.out/'best.pt')
                v=df[df.split=='val'][['path','label']].copy()
                v['pred_label']=[classes[i] for i in probs.argmax(1)]
                for i,c in enumerate(classes): v['prob_'+c]=probs[:,i]
                v.to_csv(a.out/'best_predictions.csv',index=False)
                (a.out/'best.json').write_text(json.dumps(row,indent=2))
        pd.DataFrame(history).to_csv(a.out/'history.csv',index=False)
    inspect(0) # Original checkpoint and optional flip, before any further learning.
    if a.epochs:
        counts=np.bincount(df[df.split=='train'].y,minlength=9)
        weight=torch.tensor(counts.sum()/(9*counts),dtype=torch.float32,device=device)
        crit=WeightedFocalLoss(weight,a.gamma)
        opt=torch.optim.AdamW([{'params':net.features.parameters(),'lr':2e-5},
            {'params':net.classifier.parameters(),'lr':6e-5}],weight_decay=1e-4)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=a.epochs,eta_min=2e-6)
        amp=device.type=='cuda'
        scaler=torch.amp.GradScaler('cuda',enabled=amp)
        for ep in range(1,a.epochs+1):
            loss=train_epoch(net,tr,opt,crit,scaler,device,amp,False)
            print('Epoch',ep,'loss',loss,flush=True)
            sched.step()
            inspect(ep)
    print('Best validation Macro-F1:',best,'best without TTA:',best_single,flush=True)

if __name__=='__main__': main()
