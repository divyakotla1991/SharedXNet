import torch
import torch.nn.functional as F

def gradcam(model,image,class_idx):
    model.eval(); feats={}; grads={}
    def fh(m,i,o): feats['x']=o; o.register_hook(lambda g: grads.__setitem__('x',g))
    h=model.ctaf.fuse.register_forward_hook(fh)
    out=model(image,return_attention=True); score=out['classification_logits'][:,class_idx].sum(); model.zero_grad(); score.backward(); h.remove()
    a=feats['x']; g=grads['x']; w=g.mean((2,3),keepdim=True); cam=(w*a).sum(1,keepdim=True).relu(); cam=F.interpolate(cam,size=image.shape[-2:],mode='bilinear',align_corners=False); cam=(cam-cam.amin((2,3),keepdim=True))/(cam.amax((2,3),keepdim=True)-cam.amin((2,3),keepdim=True)+1e-8)
    return cam.detach(),out

def attention_map(attn,input_hw=(512,512)):
    if attn is None: return None
    # B,H,Q,K -> average heads and queries => key importance over 256 spatial tokens
    a=attn.mean(1).mean(1); n=a.shape[-1]; s=int(n**.5); a=a.reshape(a.shape[0],1,s,s); a=F.interpolate(a,size=input_hw,mode='bilinear',align_corners=False); a=(a-a.amin((2,3),keepdim=True))/(a.amax((2,3),keepdim=True)-a.amin((2,3),keepdim=True)+1e-8); return a.detach()
