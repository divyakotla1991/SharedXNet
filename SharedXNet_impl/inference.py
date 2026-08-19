import argparse,yaml,torch,numpy as np
from PIL import Image
from torchvision import transforms
from sharedxnet.model import SharedXNet
from sharedxnet.detection import decode_detections
from sharedxnet.explainability import gradcam,attention_map
from sharedxnet.utils import get_device
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('image');ap.add_argument('--config',default='config.yaml');ap.add_argument('--checkpoint',default='outputs/best.pt');args=ap.parse_args();cfg=yaml.safe_load(open(args.config));device=get_device(cfg['device']);m=cfg['model'];model=SharedXNet(m['num_classes'],m['det_classes'],m['pretrained_backbone'],m['ctaf_dim'],m['attention_heads'],m['attention_dropout'],m['classification_dropout']).to(device);model.load_state_dict(torch.load(args.checkpoint,map_location=device)['model']);tf=transforms.Compose([transforms.Resize((m['input_size'],m['input_size'])),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])]);x=tf(Image.open(args.image).convert('RGB')).unsqueeze(0).to(device);model.eval();
 with torch.no_grad(): o=model(x,return_attention=True)
 probs=o['classification_probs'][0];top=int(probs.argmax());det=decode_detections(o['detection_raw'],cfg['detection']['confidence_threshold'],cfg['detection']['nms_iou'],cfg['detection']['max_detections'])[0];print('Top class:',top,'prob=',float(probs[top]));print('Detections:',len(det['boxes']))
