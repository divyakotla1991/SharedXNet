"""Ablation helpers. Use by replacing CTAF with IdentityCTAF or disabling adaptive loss in the trainer."""
import torch.nn as nn
class IdentityCTAF(nn.Module):
    def forward(self,x,return_attention=False): return x,x,x,None,None

def disable_ctaf(model): model.ctaf=IdentityCTAF(); return model
