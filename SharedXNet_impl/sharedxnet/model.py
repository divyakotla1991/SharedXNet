import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50, ResNet50_Weights

class CTAF(nn.Module):
    def __init__(self,in_ch=2048,dim=512,heads=8,dropout=.1):
        super().__init__()
        self.gproj=nn.Conv2d(in_ch,dim,1); self.lproj=nn.Conv2d(in_ch,dim,1)
        self.g2l=nn.MultiheadAttention(dim,heads,dropout=dropout,batch_first=True)
        self.l2g=nn.MultiheadAttention(dim,heads,dropout=dropout,batch_first=True)
        self.fuse=nn.Conv2d(dim*2,in_ch,1)
        self.normg=nn.LayerNorm(dim); self.norml=nn.LayerNorm(dim)
    def forward(self,x,return_attention=False):
        g=self.gproj(x); l=self.lproj(x); b,c,h,w=g.shape
        gt=g.flatten(2).transpose(1,2); lt=l.flatten(2).transpose(1,2)
        ga, wg=self.g2l(gt,lt,lt,need_weights=return_attention,average_attn_weights=False)
        la, wl=self.l2g(lt,gt,gt,need_weights=return_attention,average_attn_weights=False)
        ga=self.normg(ga+gt); la=self.norml(la+lt)
        gs=ga.transpose(1,2).reshape(b,c,h,w); ls=la.transpose(1,2).reshape(b,c,h,w)
        fused=x+self.fuse(torch.cat([gs,ls],1))
        return fused, gs, ls, wg, wl

class ClassificationHead(nn.Module):
    def __init__(self,in_ch=2048,num_classes=14,dropout=.4):
        super().__init__(); self.pool=nn.AdaptiveAvgPool2d(1); self.fc1=nn.Linear(in_ch,512); self.drop=nn.Dropout(dropout); self.fc2=nn.Linear(512,num_classes)
    def forward(self,x):
        z=self.pool(x).flatten(1); z=self.drop(F.relu(self.fc1(z))); return self.fc2(z)

class DetectionHead(nn.Module):
    """Anchor-free 16x16 dense detector, one candidate per cell.
    Output per cell: tx,ty,tw,th,obj,C logits. xy are sigmoid-relative cell offsets; wh are sigmoid-normalized.
    """
    def __init__(self,in_ch=2048,num_classes=14):
        super().__init__(); self.conv=nn.Conv2d(in_ch,512,3,padding=1); self.pred=nn.Conv2d(512,5+num_classes,1); self.num_classes=num_classes
    def forward(self,x): return self.pred(F.relu(self.conv(x)))

class SharedXNet(nn.Module):
    def __init__(self,num_classes=14,det_classes=14,pretrained_backbone=False,ctaf_dim=512,attention_heads=8,attention_dropout=.1,classification_dropout=.4):
        super().__init__()
        weights=ResNet50_Weights.DEFAULT if pretrained_backbone else None
        r=resnet50(weights=weights); self.backbone=nn.Sequential(*list(r.children())[:-2])
        self.ctaf=CTAF(2048,ctaf_dim,attention_heads,attention_dropout)
        self.classifier=ClassificationHead(2048,num_classes,classification_dropout)
        self.detector=DetectionHead(2048,det_classes)
        self.num_classes=num_classes; self.det_classes=det_classes
    def forward(self,x,return_attention=False):
        f=self.backbone(x); ff,fg,fl,wg,wl=self.ctaf(f,return_attention)
        cls=self.classifier(ff); det=self.detector(ff)
        return {'classification_logits':cls,'classification_probs':torch.sigmoid(cls),'detection_raw':det,'backbone_features':f,'fused_features':ff,'global_features':fg,'local_features':fl,'attention_global_to_local':wg,'attention_local_to_global':wl}
