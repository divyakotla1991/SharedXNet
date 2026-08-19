import torch
from torchvision.ops import nms

def build_dense_targets(targets, grid_h, grid_w, num_classes, device):
    b=len(targets); box_t=torch.zeros((b,4,grid_h,grid_w),device=device); obj_t=torch.zeros((b,1,grid_h,grid_w),device=device); cls_t=torch.zeros((b,num_classes,grid_h,grid_w),device=device); pos=torch.zeros((b,1,grid_h,grid_w),dtype=torch.bool,device=device)
    for i,t in enumerate(targets):
        boxes=t['boxes'].to(device); labels=t['labels'].to(device)
        for box,lab in zip(boxes,labels):
            x1,y1,x2,y2=box.clamp(0,1); cx=(x1+x2)/2; cy=(y1+y2)/2; bw=(x2-x1).clamp(min=1e-4); bh=(y2-y1).clamp(min=1e-4)
            gx=torch.clamp((cx*grid_w).long(),0,grid_w-1); gy=torch.clamp((cy*grid_h).long(),0,grid_h-1)
            tx=cx*grid_w-gx.float(); ty=cy*grid_h-gy.float()
            box_t[i,:,gy,gx]=torch.stack([tx,ty,bw,bh]); obj_t[i,0,gy,gx]=1; pos[i,0,gy,gx]=True
            if int(lab)<num_classes: cls_t[i,int(lab),gy,gx]=1
    return box_t,obj_t,cls_t,pos

def decode_detections(raw,conf_threshold=.25,nms_iou=.5,max_detections=100):
    B,C,H,W=raw.shape; nc=C-5; out=[]; device=raw.device
    gy,gx=torch.meshgrid(torch.arange(H,device=device),torch.arange(W,device=device),indexing='ij')
    for i in range(B):
        p=raw[i]; xy=torch.sigmoid(p[0:2]); wh=torch.sigmoid(p[2:4]); obj=torch.sigmoid(p[4]); cp=torch.sigmoid(p[5:])
        cx=(gx+xy[0])/W; cy=(gy+xy[1])/H; bw=wh[0]; bh=wh[1]
        x1=(cx-bw/2).clamp(0,1); y1=(cy-bh/2).clamp(0,1); x2=(cx+bw/2).clamp(0,1); y2=(cy+bh/2).clamp(0,1)
        boxes=torch.stack([x1,y1,x2,y2],-1).reshape(-1,4); scores_all=(obj.unsqueeze(0)*cp).permute(1,2,0).reshape(-1,nc)
        scores,labels=scores_all.max(1); keep=scores>=conf_threshold; boxes,scores,labels=boxes[keep],scores[keep],labels[keep]
        kept=[]
        for c in labels.unique():
            idx=(labels==c).nonzero(as_tuple=False).flatten(); k=nms(boxes[idx],scores[idx],nms_iou); kept.append(idx[k])
        if kept:
            keepidx=torch.cat(kept); order=scores[keepidx].argsort(descending=True)[:max_detections]; keepidx=keepidx[order]
            out.append({'boxes':boxes[keepidx],'scores':scores[keepidx],'labels':labels[keepidx]})
        else: out.append({'boxes':boxes[:0],'scores':scores[:0],'labels':labels[:0]})
    return out
