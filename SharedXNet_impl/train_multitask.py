import argparse,yaml,torch
from torch.utils.data import DataLoader
from sharedxnet.model import SharedXNet
from sharedxnet.data import SyntheticCXRDataset,CSVCXRDataset,collate_fn
from sharedxnet.train import fit
from sharedxnet.utils import set_seed,get_device

def load_ds(cfg,split):
    d=cfg['data']; m=cfg['model']
    if d.get('synthetic',False): return SyntheticCXRDataset(d[f'synthetic_{split}'],m['num_classes'],m['det_classes'],m['input_size'],{'train':1,'val':2,'test':3}[split])
    return CSVCXRDataset(d[f'{split}_csv'],d['image_root'],m['num_classes'],m['input_size'],train=(split=='train'))

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--config',default='config.yaml'); ap.add_argument('--smoke',action='store_true'); ap.add_argument('--pretrained',default=None,help='NIH pretrained checkpoint'); args=ap.parse_args(); cfg=yaml.safe_load(open(args.config));
    if args.smoke: cfg['model']['input_size']=128; cfg['model']['ctaf_dim']=128; cfg['model']['attention_heads']=4; cfg['training']['epochs']=1; cfg['training']['batch_size']=2; cfg['data'].update({'synthetic':True,'synthetic_train':4,'synthetic_val':2})
    set_seed(cfg['seed']); device=get_device(cfg['device']); m=cfg['model']; model=SharedXNet(m['num_classes'],m['det_classes'],m['pretrained_backbone'],m['ctaf_dim'],m['attention_heads'],m['attention_dropout'],m['classification_dropout']).to(device);
    if args.pretrained:
        ck=torch.load(args.pretrained,map_location=device); model.backbone.load_state_dict(ck['backbone']); model.classifier.load_state_dict(ck['classifier'],strict=False); print('Loaded NIH pretraining:',args.pretrained)
    tr=DataLoader(load_ds(cfg,'train'),batch_size=cfg['training']['batch_size'],shuffle=True,num_workers=cfg['data']['num_workers'],collate_fn=collate_fn); va=DataLoader(load_ds(cfg,'val'),batch_size=cfg['training']['batch_size'],shuffle=False,num_workers=cfg['data']['num_workers'],collate_fn=collate_fn)
    print('Device:',device); print('Best checkpoint:',fit(model,tr,va,cfg,device,cfg['outputs']['dir']))
