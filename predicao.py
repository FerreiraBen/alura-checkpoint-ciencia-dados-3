from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
CLASSES = ['Comminuted','Greenstick','Healthy','Linear','Oblique Displaced','Oblique','Segmental','Spiral','Transverse Displaced','Transverse']
def prepare(image):
    gray = ImageOps.exif_transpose(image).convert('L')
    return np.asarray(ImageOps.pad(gray,(96,96)),dtype=np.float32)/127.5-1

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        layers=[]
        for a,b in [(1,12),(12,24),(24,48),(48,64)]:
            layers.extend([nn.Conv2d(a,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.ReLU(),nn.MaxPool2d(2)])
        self.features=nn.Sequential(*layers)
        self.head=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Dropout(.3),nn.Linear(64,10))
    def forward(self,x):
        return self.head(self.features(x))

def explain(model,x,label):
    model.eval()
    f=model.encode(x) if hasattr(model,"encode") else model.features(x)
    scores=model.head(f)
    grad=torch.autograd.grad(scores[0,label],f)[0]
    cam=(grad.mean((2,3),keepdim=True)*f).sum(1).relu()
    cam=nn.functional.interpolate(cam[:,None],size=(96,96),mode='bilinear',align_corners=False)
    return (cam/(cam.max()+1e-9)).detach().cpu().numpy()[0,0]

def predict(image):
    net=carregar()
    net.eval()
    x=torch.from_numpy(prepare(image))[None,None]
    with torch.no_grad():
        values=net(x).sigmoid()[0].numpy()
    return dict(zip(CLASSES,values.tolist())),explain(net,x,int(values.argmax()))

class Residual(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.branch=nn.Sequential(nn.Conv2d(c,c,3,padding=1,bias=False),nn.BatchNorm2d(c),
            nn.ReLU(),nn.Conv2d(c,c,3,padding=1,bias=False),nn.BatchNorm2d(c))
    def forward(self,x):
        return torch.relu(x+self.branch(x))

class ResidualNet(nn.Module):
    def __init__(self):
        super().__init__()
        blocks=[]
        for a,b in [(1,16),(16,32),(32,64),(64,96)]:
            blocks.extend([nn.Conv2d(a,b,3,stride=2,padding=1,bias=False),nn.BatchNorm2d(b),nn.ReLU()])
            if b>=32: blocks.append(Residual(b))
        self.features=nn.Sequential(*blocks)
        self.head=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Dropout(.25),nn.Linear(96,10))
    def forward(self,x):
        return self.head(self.features(x))

class Transfer(nn.Module):
    def __init__(self,pretrained=False):
        super().__init__()
        from torchvision.models import resnet18,ResNet18_Weights
        net=resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.features=nn.Sequential(*list(net.children())[:-2])
        self.head=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(512,10))
    def encode(self,x):
        x=nn.functional.interpolate((x+1)/2,size=(160,160),mode='bilinear',align_corners=False)
        return self.features((x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None])
    def forward(self,x):
        return self.head(self.encode(x))

def carregar():
    import json
    meta=json.loads((ROOT/'metricas.json').read_text())
    net={'Transfer':Transfer,'Net':Net,'ResidualNet':ResidualNet}[meta['model']]()
    net.load_state_dict(torch.load(ROOT/'pesos.pt',map_location='cpu',weights_only=True))
    return net.eval()

