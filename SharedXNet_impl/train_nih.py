import argparse,yaml,torch,csv
from torch.utils.data import DataLoader
import torch.nn.functional as F
from sharedxnet.model import SharedXNet
from sharedxnet.data import SyntheticCXRDataset,CSVCXRDataset,collate_fn
from sharedxnet.metrics import classification_metrics
from sharedxnet.utils import set_seed,get_device,ensure_dir

def make_ds(cfg,split):
    d=cfg['data'];m=cfg['model']
    if d.get('synthetic',False): return SyntheticCXRDataset(d[f'synthetic_{split}'],m['num_classes'],m['det_classes'],m['input_size'],100+({'train':1,'val':2}[split]))
    return CSVCXRDataset(d[f'{split}_csv'],d['image_root'],m['num_classes'],m['input_size'],train=(split=='train'))

def epoch(model,loader,opt,device,train=True):
    model.train(train); losses=[]; ys=[]; ps=[]
    for x,y,_ in loader:
        x=x.to(device);y=y.to(device)
        if train: opt.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(train):
            o=model(x); loss=F.binary_cross_entropy_with_logits(o['classification_logits'],y)
            if train: loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5.0); opt.step()
        losses.append(float(loss.detach()));ys.append(y.cpu());ps.append(o['classification_probs'].detach().cpu())
    m=classification_metrics(torch.cat(ys).numpy(),torch.cat(ps).numpy())
    return sum(losses)/len(losses),m

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--config',default='config.yaml');ap.add_argument('--smoke',action='store_true');args=ap.parse_args();cfg=yaml.safe_load(open(args.config))
    if args.smoke:
        cfg['model']['input_size']=128;cfg['model']['ctaf_dim']=128;cfg['model']['attention_heads']=4;cfg['training']['epochs']=1;cfg['training']['batch_size']=2;cfg['data'].update({'synthetic':True,'synthetic_train':4,'synthetic_val':2})
    set_seed(cfg['seed']);device=get_device(cfg['device']);m=cfg['model'];model=SharedXNet(m['num_classes'],m['det_classes'],m['pretrained_backbone'],m['ctaf_dim'],m['attention_heads'],m['attention_dropout'],m['classification_dropout']).to(device)
    tr=DataLoader(make_ds(cfg,'train'),batch_size=cfg['training']['batch_size'],shuffle=True,collate_fn=collate_fn);va=DataLoader(make_ds(cfg,'val'),batch_size=cfg['training']['batch_size'],collate_fn=collate_fn)
    opt=torch.optim.Adam(list(model.backbone.parameters())+list(model.classifier.parameters()),lr=cfg['training']['learning_rate']);out=ensure_dir(cfg['outputs']['dir']);best=-1;hist=[]
    for e in range(1,cfg['training']['epochs']+1):
        tl,tm=epoch(model,tr,opt,device,True);vl,vm=epoch(model,va,opt,device,False);score=vm['macro_f1']+vm['mean_auc'];hist.append({'epoch':e,'train_loss':tl,'val_loss':vl,'macro_f1':vm['macro_f1'],'micro_f1':vm['micro_f1'],'auc':vm['mean_auc']});print(f"NIH epoch {e:03d}: Macro-F1={vm['macro_f1']:.4f}, AUC={vm['mean_auc']:.4f}")
        if score>best:
            best=score;torch.save({'backbone':model.backbone.state_dict(),'classifier':model.classifier.state_dict(),'model':model.state_dict(),'config':cfg},out/'nih_pretrained.pt')
    with open(out/'nih_history.csv','w',newline='') as f:w=csv.DictWriter(f,fieldnames=hist[0].keys());w.writeheader();w.writerows(hist)
    print('Saved',out/'nih_pretrained.pt')
