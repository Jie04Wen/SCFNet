import torch
import torch.nn as nn
import torch.nn.functional as F


class DCSC2D(nn.Module):
    def __init__(self, dim):
        super().__init__()
        channels = dim
        groups = dim

        self.conv0 = nn.Conv2d(dim, channels, kernel_size=1)

        self.conv1_1 = nn.Conv2d(channels, channels, (1, 5), padding=(0,2), groups=groups)
        self.conv1_2 = nn.Conv2d(channels, channels,(5, 1), padding=(2,0), groups=groups)

        self.conv2_1 = nn.Conv2d(channels, channels, (1, 11), padding=(0, 5), groups=groups)
        self.conv2_2 = nn.Conv2d(channels, channels, (11, 1), padding=(5, 0), groups=groups)

        self.conv3_1 = nn.Conv2d(channels, channels, (1, 21), padding=(0, 10), groups=groups)
        self.conv3_2 = nn.Conv2d(channels, channels, (21, 1), padding=(10, 0), groups=groups)


        self.Conv_Out = nn.Sequential(
            nn.Conv2d(dim, dim, (3, 3), padding=1, groups=1),
            nn.InstanceNorm2d(dim),
            nn.PReLU(dim)
        )


    def forward(self, x):
        dwc_0 = self.conv0(x)

        dwc_1 = self.conv1_1(dwc_0)
        dwc_1 = self.conv1_2(dwc_1)

        dwc_2 = self.conv2_1(dwc_1)
        dwc_2 = self.conv2_2(dwc_2)

        dwc_3 = self.conv3_1(dwc_2)
        dwc_3 = self.conv3_2(dwc_3)

        dwc = dwc_0 + dwc_1 + dwc_2 + dwc_3

        dwc = self.Conv_Out(dwc)

        return dwc + x