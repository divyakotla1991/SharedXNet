import argparse,yaml,json,numpy as np,torch
from torch.utils.data import DataLoader
from sharedxnet.model import SharedXNet
from sharedxnet.data import SyntheticCXRDataset,CSVCXRDataset,collate_fn
from sharedxnet.detection import decode_detections
from sharedxnet.metrics import classification_metrics,optimize_thresholds,detection_summary
from sharedxnet.utils import get_device,save_json

def ds(cfg,split):
 d=cfg['data'];m=cfg['model']; return SyntheticCXRDataset(d[f'synthetic_{split}'],m['num_classes'],m['det_classes'],m['input_size'],9 if split=='val' else 10) if d.get('synthetic',False) else CSVCXRDataset(d[f'{split}_csv'],d['image_root'],m['num_classes'],m['input_size'],False)

def collect(model,loader,device,cfg):
 ys=[];ps=[];allpred=[];allt=[];model.eval()
 with torch.no_grad():
  for x,y,t in loader:
   o=model(x.to(device)); ys.append(y.numpy()); ps.append(o['classification_probs'].cpu().numpy()); allpred += decode_detections(o['detection_raw'],cfg['detection']['confidence_threshold'],cfg['detection']['nms_iou'],cfg['detection']['max_detections']); allt += t
 return np.concatenate(ys),np.concatenate(ps),allpred,allt
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--config',default='config.yaml');ap.add_argument('--checkpoint',default='outputs/best.pt');args=ap.parse_args();cfg=yaml.safe_load(open(args.config));device=get_device(cfg['device']);m=cfg['model'];model=SharedXNet(m['num_classes'],m['det_classes'],m['pretrained_backbone'],m['ctaf_dim'],m['attention_heads'],m['attention_dropout'],m['classification_dropout']).to(device);model.load_state_dict(torch.load(args.checkpoint,map_location=device)['model']);
 vl=DataLoader(ds(cfg,'val'),batch_size=cfg['training']['batch_size'],collate_fn=collate_fn);tl=DataLoader(ds(cfg,'test'),batch_size=cfg['training']['batch_size'],collate_fn=collate_fn);yv,pv,_,_=collect(model,vl,device,cfg);th=optimize_thresholds(yv,pv);yt,pt,preds,targets=collect(model,tl,device,cfg);res={'classification':classification_metrics(yt,pt,th),'detection':detection_summary(preds,targets,m['det_classes']),'thresholds':th.tolist()};save_json(res,'outputs/evaluation.json');print(json.dumps(res,indent=2))
