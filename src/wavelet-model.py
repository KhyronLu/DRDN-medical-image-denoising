import torch
from torch import nn

import numpy as np
import pywt
import cv2
from torchsummary import summary

import matplotlib.pyplot as plt

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

class DenseLayer(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(DenseLayer, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=3 // 2)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return torch.cat([x, self.relu(self.conv(x))], 1)


class RDB(nn.Module):
    def __init__(self, in_channels, growth_rate, num_layers):
        super(RDB, self).__init__()
        self.layers = nn.Sequential(
            *[DenseLayer(in_channels + growth_rate * i, growth_rate) for i in range(num_layers)])

        # local feature fusion
        self.lff = nn.Conv2d(in_channels + growth_rate * num_layers, growth_rate, kernel_size=1)

    def forward(self, x):
        return x + self.lff(self.layers(x))  # local residual learning


def DFWT(x):
    wtfcA = np.zeros([x.shape[0],x.shape[1],x.shape[2]//2,x.shape[3]//2]).astype(np.float32)
    wtfcH = np.zeros([x.shape[0],x.shape[1],x.shape[2]//2,x.shape[3]//2]).astype(np.float32)
    wtfcV = np.zeros([x.shape[0],x.shape[1],x.shape[2]//2,x.shape[3]//2]).astype(np.float32)
    wtfcD = np.zeros([x.shape[0],x.shape[1],x.shape[2]//2,x.shape[3]//2]).astype(np.float32)
    B = x.shape[0]
    C = x.shape[1]
    for batch in range(B):
        for channels in range(C):
            coeffs = pywt.dwt2(x[batch, channels, :, :].data.cpu().numpy(), 'haar')
            wtfcA[batch, channels, :, :], (wtfcH[batch, channels, :, :], wtfcV[batch, channels, :, :], wtfcD[batch, channels, :, :]) = coeffs
    return torch.from_numpy(wtfcA), torch.from_numpy(wtfcH), torch.from_numpy(wtfcV), torch.from_numpy(wtfcD)


def iDFWT(wtfcA, wtfcH, wtfcV, wtfcD):
    wtfcA = wtfcA.data.cpu().numpy()
    wtfcH = wtfcA.data.cpu().numpy()
    wtfcV = wtfcA.data.cpu().numpy()
    wtfcD = wtfcA.data.cpu().numpy()
    B = wtfcA.shape[0]
    C = wtfcA.shape[1]
    x = []
    for batch in range(B):
        for channels in range(C):
            coeffs = wtfcA[batch, channels, :, :],(wtfcH[batch, channels, :, :],wtfcV[batch, channels, :, :],wtfcD[batch, channels, :, :])
            x[batch, channels, :, :] = pywt.idwt2(coeffs, 'haar')

    return x.to(device)


class RDN(nn.Module):
    def __init__(self, scale_factor, num_channels, num_features, growth_rate, num_blocks, num_layers):
        super(RDN, self).__init__()
        self.G0 = num_features
        self.G = growth_rate
        self.D = num_blocks
        self.C = num_layers
        # shallow feature extraction
        self.sfe1 = nn.Conv2d(num_channels, num_features, kernel_size=3, padding=3 // 2)
        self.sfe2 = nn.Conv2d(num_features, num_features, kernel_size=3, padding=3 // 2)

        # residual dense blocks
        self.rdbs1 = nn.ModuleList([RDB(self.G0, self.G, self.C)])
        for _ in range(self.D - 1):
            self.rdbs1.append(RDB(self.G, self.G, self.C))

        self.rdbs2 = nn.ModuleList([RDB(self.G0, self.G, self.C)])
        for _ in range(self.D - 1):
            self.rdbs2.append(RDB(self.G, self.G, self.C))

        self.rdbs3 = nn.ModuleList([RDB(self.G0, self.G, self.C)])
        for _ in range(self.D - 1):
            self.rdbs3.append(RDB(self.G, self.G, self.C))

        self.rdbs4 = nn.ModuleList([RDB(self.G0, self.G, self.C)])
        for _ in range(self.D - 1):
            self.rdbs4.append(RDB(self.G, self.G, self.C))

        # global feature fusion
        self.gff = nn.Sequential(
            nn.Conv2d(self.G * self.D, self.G0, kernel_size=1),
            nn.Conv2d(self.G0, self.G0, kernel_size=3, padding=3 // 2)
        )

        self.output = nn.Conv2d(self.G0, num_channels, kernel_size=3, padding=3 // 2)

    def forward(self, x):
        sfe1 = self.sfe1(x)
        sfe2 = self.sfe2(sfe1)

        print("sfe2:", sfe2.shape, '\n')
        wtfcA, wtfcH, wtfcV, wtfcD = DFWT(sfe2)
        print("wtf:", wtfcA.shape, wtfcH.shape, wtfcV.shape, wtfcD.shape, '\n')

        x = sfe2
        local_features1 = []
        local_features2 = []
        local_features3 = []
        local_features4 = []
        for i in range(self.D):
            wtfcA = self.rdbs1[i](wtfcA.to(device))
            local_features1.append(wtfcA)

            wtfcH = self.rdbs2[i](wtfcH.to(device))
            local_features2.append(wtfcH)

            wtfcV = self.rdbs3[i](wtfcV.to(device))
            local_features3.append(wtfcV)

            wtfcD = self.rdbs4[i](wtfcD.to(device))
            local_features4.append(wtfcD)

        x1 = self.gff(torch.cat(local_features1, 1))
        x2 = self.gff(torch.cat(local_features2, 1))
        x3 = self.gff(torch.cat(local_features3, 1))
        x4 = self.gff(torch.cat(local_features4, 1))

        print("loaclfeatures:",x1.shape,x2.shape,x3.shape,x4.shape)
        x = self.gff(torch.cat(local_features, 1)) + sfe1  # global residual learning
        x = self.output(x)
        return x


'''
import torch.backends.cudnn as cudnn
cudnn.benchmark = True
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
model = RDN(scale_factor=1,
                num_channels=3,
                num_features=64,
                growth_rate=64,
                num_blocks=4,
                num_layers=4).to(device)
summary(model, (2, 3, 256, 256))
'''
