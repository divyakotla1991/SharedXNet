import numpy as np
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score
from scipy import stats
import torch

def optimize_thresholds(y_true,y_prob):
    th=[]
    for c in range(y_true.shape[1]):
        best=(.5,-1)
        for t in np.arange(.05,.951,.01):
            yp=(y_prob[:,c]>=t).astype(int); f=precision_recall_fscore_support(y_true[:,c],yp,average='binary',zero_division=0)[2]
            if f>best[1]: best=(float(t),float(f))
        th.append(best[0])
    return np.array(th)

def classification_metrics(y_true,y_prob,thresholds=None):
    y_true=np.asarray(y_true); y_prob=np.asarray(y_prob); thresholds=np.full(y_true.shape[1],.5) if thresholds is None else np.asarray(thresholds); yp=(y_prob>=thresholds).astype(int)
    p,r,f,_=precision_recall_fscore_support(y_true,yp,average=None,zero_division=0)
    micro=precision_recall_fscore_support(y_true,yp,average='micro',zero_division=0)[2]; macro=f.mean()
    auc=[]
    for c in range(y_true.shape[1]):
        try: auc.append(roc_auc_score(y_true[:,c],y_prob[:,c]))
        except ValueError: auc.append(np.nan)
    return {'macro_f1':float(macro),'micro_f1':float(micro),'mean_auc':float(np.nanmean(auc)),'class_f1':f.tolist(),'class_auc':auc}

def box_iou(a,b):
    if a.numel()==0 or b.numel()==0: return torch.zeros((a.shape[0],b.shape[0]),device=a.device)
    tl=torch.maximum(a[:,None,:2],b[None,:,:2]); br=torch.minimum(a[:,None,2:],b[None,:,2:]); inter=(br-tl).clamp(min=0).prod(2); aa=(a[:,2]-a[:,0])*(a[:,3]-a[:,1]); bb=(b[:,2]-b[:,0])*(b[:,3]-b[:,1]); return inter/(aa[:,None]+bb[None,:]-inter+1e-8)

def _ap_for_class(preds,targets,class_id,iou_thr):
    records=[]; gt_by_img={}; total_gt=0
    for i,t in enumerate(targets):
        mask=t['labels'].cpu()==class_id; gt=t['boxes'].cpu()[mask]; gt_by_img[i]={'boxes':gt,'used':torch.zeros(len(gt),dtype=torch.bool)}; total_gt+=len(gt)
        p=preds[i]; pmask=p['labels'].cpu()==class_id
        for box,score in zip(p['boxes'].cpu()[pmask],p['scores'].cpu()[pmask]): records.append((float(score),i,box))
    if total_gt==0: return float('nan')
    records.sort(key=lambda x:x[0],reverse=True); tp=[];fp=[]
    for score,i,box in records:
        g=gt_by_img[i];
        if len(g['boxes'])==0: tp.append(0);fp.append(1);continue
        ious=box_iou(box.unsqueeze(0),g['boxes'])[0];v,j=ious.max(0);j=int(j)
        if float(v)>=iou_thr and not g['used'][j]: g['used'][j]=True;tp.append(1);fp.append(0)
        else: tp.append(0);fp.append(1)
    if not records: return 0.0
    tp=np.cumsum(tp);fp=np.cumsum(fp);rec=tp/total_gt;prec=tp/np.maximum(tp+fp,1)
    mrec=np.concatenate([[0],rec,[1]]);mpre=np.concatenate([[0],prec,[0]])
    for i in range(len(mpre)-2,-1,-1): mpre[i]=max(mpre[i],mpre[i+1])
    idx=np.where(mrec[1:]!=mrec[:-1])[0]+1
    return float(np.sum((mrec[idx]-mrec[idx-1])*mpre[idx]))

def detection_summary(preds,targets,num_classes=None):
    ious=[]
    for p,t in zip(preds,targets):
        pb=p['boxes'].detach().cpu(); tb=t['boxes'].detach().cpu()
        if len(pb) and len(tb):
            m=box_iou(pb,tb); ious.extend(m.max(1).values.tolist())
    if num_classes is None:
        labs=[]
        for t in targets: labs += t['labels'].tolist()
        num_classes=(max(labs)+1) if labs else 1
    ap50=[_ap_for_class(preds,targets,c,.5) for c in range(num_classes)];ap75=[_ap_for_class(preds,targets,c,.75) for c in range(num_classes)]
    return {'miou':float(np.mean(ious)) if ious else 0.0,'map50':float(np.nanmean(ap50)) if np.any(~np.isnan(ap50)) else 0.0,'map75':float(np.nanmean(ap75)) if np.any(~np.isnan(ap75)) else 0.0,'class_ap50':ap50,'class_ap75':ap75}

def summarize_runs(values):
    v=np.asarray(values,dtype=float); n=len(v); mean=v.mean(); sd=v.std(ddof=1) if n>1 else 0; ci=stats.t.ppf(.975,n-1)*sd/np.sqrt(n) if n>1 else 0
    return {'mean':float(mean),'sd':float(sd),'ci95_low':float(mean-ci),'ci95_high':float(mean+ci)}
