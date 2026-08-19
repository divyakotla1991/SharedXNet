import os, random, json
from pathlib import Path
import numpy as np
import torch

def set_seed(seed:int=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def get_device(choice='auto'):
    if choice=='auto': return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(choice)

def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True); return Path(path)

def save_json(obj, path):
    Path(path).write_text(json.dumps(obj, indent=2, default=float))

def denormalize_box(box):
    return [float(x) for x in box]
