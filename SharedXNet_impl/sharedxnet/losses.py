import torch
import torch.nn as nn
import torch.nn.functional as F
from .detection import build_dense_targets

class MultiTaskLoss(nn.Module):
    def __init__(self,det_classes=14,lambda_box=1.,lambda_obj=1.,lambda_cls=1.,eps=1e-8):
        super().__init__(); self.det_classes=det_classes; self.lb=lambda_box; self.lo=lambda_obj; self.lc=lambda_cls; self.eps=eps
    def detection_loss(self,raw,targets):
        B,C,H,W=raw.shape; bt,ot,ct,pos=build_dense_targets(targets,H,W,self.det_classes,raw.device)
        box_pred=torch.cat([torch.sigmoid(raw[:,:2]),torch.sigmoid(raw[:,2:4])],1)
        if pos.any():
            mask=pos.expand(-1,4,-1,-1); lbox=F.smooth_l1_loss(box_pred[mask],bt[mask]); cmask=pos.expand(-1,self.det_classes,-1,-1); lcls=F.binary_cross_entropy_with_logits(raw[:,5:][cmask],ct[cmask])
        else: lbox=raw.sum()*0; lcls=raw.sum()*0
        lobj=F.binary_cross_entropy_with_logits(raw[:,4:5],ot)
        return self.lb*lbox+self.lo*lobj+self.lc*lcls, {'box':lbox.detach(),'obj':lobj.detach(),'det_cls':lcls.detach()}
    def forward(self,outputs,cls_targets,det_targets,shared_params=None,adaptive=True):
        lcls=F.binary_cross_entropy_with_logits(outputs['classification_logits'],cls_targets)
        ldet,parts=self.detection_loss(outputs['detection_raw'],det_targets)
        alpha=beta=torch.tensor(.5,device=lcls.device); gcls=gdet=torch.tensor(0.,device=lcls.device)
        if adaptive and shared_params is not None:
            params=[p for p in shared_params if p.requires_grad]
            gc=torch.autograd.grad(lcls,params,retain_graph=True,allow_unused=True); gd=torch.autograd.grad(ldet,params,retain_graph=True,allow_unused=True)
            gcls=torch.sqrt(sum([(g.detach()**2).sum() for g in gc if g is not None], start=torch.tensor(0.,device=lcls.device))+self.eps)
            gdet=torch.sqrt(sum([(g.detach()**2).sum() for g in gd if g is not None], start=torch.tensor(0.,device=lcls.device))+self.eps)
            invc=1/(gcls+self.eps); invd=1/(gdet+self.eps); s=invc+invd; alpha=invc/s; beta=invd/s
        total=alpha.detach()*lcls+beta.detach()*ldet
        return total, {'cls':lcls.detach(),'det':ldet.detach(),**parts,'alpha':alpha.detach(),'beta':beta.detach(),'gcls':gcls.detach(),'gdet':gdet.detach()}
