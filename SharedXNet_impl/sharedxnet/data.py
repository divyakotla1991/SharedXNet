from pathlib import Path
import ast
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms

class SyntheticCXRDataset(Dataset):
    def __init__(self, n=32, num_classes=14, det_classes=14, size=512, seed=0):
        self.n=n; self.num_classes=num_classes; self.det_classes=det_classes; self.size=size
        self.rng=np.random.default_rng(seed)
        self.samples=[]
        for i in range(n):
            img=self.rng.normal(0.5,0.18,(3,size,size)).clip(0,1).astype('float32')
            labels=np.zeros(num_classes,dtype='float32')
            k=int(self.rng.integers(1,min(4,num_classes)+1)); cls=self.rng.choice(num_classes,k,replace=False); labels[cls]=1
            nb=int(self.rng.integers(1,4)); boxes=[]; dlabels=[]
            for _ in range(nb):
                x1=float(self.rng.uniform(.05,.65)); y1=float(self.rng.uniform(.05,.65)); w=float(self.rng.uniform(.08,.28)); h=float(self.rng.uniform(.08,.28))
                x2=min(.98,x1+w); y2=min(.98,y1+h); boxes.append([x1,y1,x2,y2]); dlabels.append(int(self.rng.integers(0,det_classes)))
            self.samples.append((img,labels,np.array(boxes,dtype='float32'),np.array(dlabels,dtype='int64')))
    def __len__(self): return self.n
    def __getitem__(self,i):
        img,labels,boxes,dlabels=self.samples[i]
        return torch.from_numpy(img), torch.from_numpy(labels), {'boxes':torch.from_numpy(boxes),'labels':torch.from_numpy(dlabels),'image_id':torch.tensor(i)}

class CSVCXRDataset(Dataset):
    """Generic CSV loader. Required columns: image, labels. Optional: boxes, box_labels.
    labels may be JSON/Python list of class indices or multi-hot values. Boxes are normalized xyxy.
    """
    def __init__(self,csv_path,image_root,num_classes=14,size=512,train=False):
        self.df=pd.read_csv(csv_path); self.root=Path(image_root); self.num_classes=num_classes; self.size=size; self.train=train
        aug=[]
        if train: aug += [transforms.RandomHorizontalFlip(), transforms.RandomRotation(10)]
        aug += [transforms.Resize((size,size)), transforms.ToTensor(), transforms.Normalize([.485,.456,.406],[.229,.224,.225])]
        self.tf=transforms.Compose(aug)
    def __len__(self): return len(self.df)
    def _parse_labels(self,v):
        arr=ast.literal_eval(v) if isinstance(v,str) else v
        a=np.asarray(arr)
        if len(a)==self.num_classes and np.all((a==0)|(a==1)): return torch.tensor(a,dtype=torch.float32)
        out=torch.zeros(self.num_classes); out[torch.tensor(a,dtype=torch.long)]=1; return out
    def __getitem__(self,i):
        r=self.df.iloc[i]; img=Image.open(self.root/str(r['image'])).convert('RGB'); img=self.tf(img)
        labels=self._parse_labels(r['labels'])
        boxes=np.array(ast.literal_eval(r['boxes']),dtype='float32') if 'boxes' in r and isinstance(r['boxes'],str) and r['boxes'] else np.zeros((0,4),dtype='float32')
        bl=np.array(ast.literal_eval(r['box_labels']),dtype='int64') if 'box_labels' in r and isinstance(r['box_labels'],str) and r['box_labels'] else np.zeros((0,),dtype='int64')
        return img,labels,{'boxes':torch.tensor(boxes),'labels':torch.tensor(bl),'image_id':torch.tensor(i)}

def collate_fn(batch):
    imgs, labels, targets=zip(*batch)
    return torch.stack(imgs), torch.stack(labels), list(targets)
