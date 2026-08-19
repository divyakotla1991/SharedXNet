import torch
from sharedxnet.model import SharedXNet
from sharedxnet.losses import MultiTaskLoss
from sharedxnet.detection import decode_detections
def main():
 model=SharedXNet(num_classes=4,det_classes=3,pretrained_backbone=False,ctaf_dim=128,attention_heads=4); x=torch.randn(2,3,128,128); y=torch.randint(0,2,(2,4)).float(); t=[{'boxes':torch.tensor([[.2,.2,.5,.5]]),'labels':torch.tensor([1])},{'boxes':torch.tensor([[.3,.3,.7,.8]]),'labels':torch.tensor([2])}];o=model(x,return_attention=True);c=MultiTaskLoss(3);loss,parts=c(o,y,t,model.backbone.parameters());loss.backward();d=decode_detections(o['detection_raw']);assert torch.isfinite(loss);assert len(d)==2;print('SMOKE TEST PASSED',float(loss),o['detection_raw'].shape)
if __name__=='__main__': main()
