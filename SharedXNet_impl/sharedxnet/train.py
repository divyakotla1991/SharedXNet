import csv, time
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from .losses import MultiTaskLoss
from .detection import decode_detections
from .metrics import classification_metrics, optimize_thresholds, detection_summary
from .utils import ensure_dir

def run_epoch(model,loader,criterion,optimizer,device,train=True,amp=True,grad_clip=5.):
    model.train(train); rows=[]; ys=[]; ps=[]
    scaler=torch.amp.GradScaler('cuda',enabled=(amp and device.type=='cuda'))
    for images,labels,targets in loader:
        images=images.to(device); labels=labels.to(device); optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(train):
            with torch.autocast(device_type=device.type,enabled=(amp and device.type=='cuda')):
                out=model(images); total,parts=criterion(out,labels,targets,model.backbone.parameters(),adaptive=train)
            if train:
                scaler.scale(total).backward(); scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(model.parameters(),grad_clip); scaler.step(optimizer); scaler.update()
        rows.append({k:float(v) for k,v in parts.items()}); ys.append(labels.detach().cpu()); ps.append(out['classification_probs'].detach().cpu())
    y=torch.cat(ys).numpy(); p=torch.cat(ps).numpy(); m=classification_metrics(y,p)
    avg={k:sum(r[k] for r in rows)/len(rows) for k in rows[0]}; return avg,m

def fit(model,train_loader,val_loader,config,device,outdir):
    outdir=ensure_dir(outdir); tr=config['training']; det=config['detection']; criterion=MultiTaskLoss(model.det_classes,det['lambda_box'],det['lambda_obj'],det['lambda_cls']); opt=torch.optim.Adam(model.parameters(),lr=tr['learning_rate'],weight_decay=tr.get('weight_decay',0)); sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=tr['epochs'],eta_min=tr['min_learning_rate'])
    best=-1; bad=0; history=[]; best_path=outdir/'best.pt'
    for e in range(1,tr['epochs']+1):
        a,tm=run_epoch(model,train_loader,criterion,opt,device,True,tr['amp'],tr['grad_clip']); va,vm=run_epoch(model,val_loader,criterion,opt,device,False,tr['amp'],tr['grad_clip']); score=(vm['macro_f1']+vm['micro_f1']+vm['mean_auc'])/3; row={'epoch':e,'lr':opt.param_groups[0]['lr'],**{f'train_{k}':v for k,v in a.items()},**{f'val_{k}':v for k,v in va.items()},**{f'val_{k}':v for k,v in vm.items() if isinstance(v,float)}}; history.append(row); print(f"Epoch {e:03d}: val Macro-F1={vm['macro_f1']:.4f} Micro-F1={vm['micro_f1']:.4f} AUC={vm['mean_auc']:.4f}")
        if score>best: best=score; bad=0; torch.save({'model':model.state_dict(),'config':config,'epoch':e},best_path)
        else: bad+=1
        sch.step()
        if bad>=tr['patience']: break
    with open(outdir/'history.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=history[0].keys()); w.writeheader(); w.writerows(history)
    return best_path
