import torch.nn as nn
from collections import OrderedDict

def get_activation(name: str):
    activations = {"ReLU": nn.ReLU(inplace=False),
                   "LeakyReLU": nn.LeakyReLU(inplace=False),
                   "GELU": nn.GELU()}
    return activations.get(name, nn.ReLU(inplace=False))

def get_batch_norm(use_bn: bool, C: int):
    return nn.BatchNorm2d(C) if use_bn else nn.Identity()

class CNN_MLP(nn.Module):
    def __init__(self):
        super(CNN_MLP, self).__init__()
        self.convlayer1 = ConvolutionLayer(3, 16, act='ReLU',p_drop=0.0)
        self.convlayer2 = ConvolutionLayer(16, 32, act='ReLU',p_drop=0.0)
        self.convlayer3 = ConvolutionLayer(32, 64, act='ReLU',p_drop=0.3)
        self.convlayer4 = ConvolutionLayer(64, 128, act='ReLU',p_drop=0.3)
        self.gap = nn.AdaptiveAvgPool2d((2, 2))
        self.flatten = nn.Flatten()
        self.fc1 = nn.Sequential(OrderedDict([('linearlayer',nn.Linear(512, 128)), 
                                              ('activation', get_activation('ReLU')),
                                              ('dropout', nn.Dropout(0.5))]))
        self.fc2 = nn.Linear(128, 2 * 7)

    def forward(self, x):
        out = self.convlayer1(x)
        out = self.convlayer2(out)
        out = self.convlayer3(out)
        out = self.convlayer4(out)
        out = self.gap(out)
        out = self.flatten(out)
        out = self.fc1(out)
        out = self.fc2(out)
        return out

class ConvolutionLayer(nn.Module):
    def __init__(self, 
                 in_ch, 
                 out_ch, 
                 act="ReLU", 
                 p_drop=0.0):
        super().__init__()
        self.convolution = nn.Conv2d(in_ch, out_ch, 3, padding=1,)
        self.activation= get_activation(act)
        self.maxpool = nn.MaxPool2d(2, ceil_mode=True)
        self.dropout = nn.Dropout2d(p_drop) if p_drop > 0 else nn.Identity()
        self.batchnorm = nn.BatchNorm2d(out_ch)

    def forward(self, x):
        out = self.convolution(x)
        out = self.activation(out)
        out = self.maxpool(out)
        out = self.dropout(out)
        out = self.batchnorm(out)
        return out
