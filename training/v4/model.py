"""Shipped generator: 16 room features -> stereo impulse response (120,000 samples, 48 kHz)."""
import torch
import torch.nn as nn

class ResidualBlock1D(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, stride, padding)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.act = nn.LeakyReLU(0.2, inplace=True)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, 1, padding)
        self.bn2 = nn.BatchNorm1d(out_ch)
        
        self.shortcut = nn.Sequential()
        if in_ch != out_ch or stride != 1:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, 1, stride, 0),
                nn.BatchNorm1d(out_ch)
            )
            
    def forward(self, x):
        res = self.shortcut(x)
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(out + res)

class ConditionalGenerator(nn.Module):
    def __init__(self, num_features=16):
        super().__init__()
        
        self.target_len = 120000
        
        # Project 16 features to 256 channels x 256 length sequence
        self.fc = nn.Sequential(
            nn.Linear(num_features, 512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(512, 256 * 256)
        )
        
        # Up-sampling blocks
        self.up1 = nn.ConvTranspose1d(256, 256, 4, 2, 1) # 512
        self.res1 = ResidualBlock1D(256, 256)
        
        self.up2 = nn.ConvTranspose1d(256, 128, 4, 2, 1) # 1024
        self.res2 = ResidualBlock1D(128, 128)
        
        self.up3 = nn.ConvTranspose1d(128, 128, 4, 2, 1) # 2048
        self.res3 = ResidualBlock1D(128, 128)
        
        self.up4 = nn.ConvTranspose1d(128, 64, 4, 2, 1) # 4096
        self.res4 = ResidualBlock1D(64, 64)
        
        self.up5 = nn.ConvTranspose1d(64, 64, 4, 2, 1) # 8192
        self.res5 = ResidualBlock1D(64, 64)
        
        self.up6 = nn.ConvTranspose1d(64, 32, 4, 2, 1) # 16384
        self.res6 = ResidualBlock1D(32, 32)
        
        self.up7 = nn.ConvTranspose1d(32, 32, 4, 2, 1) # 32768
        self.res7 = ResidualBlock1D(32, 32)
        
        self.up8 = nn.ConvTranspose1d(32, 16, 4, 2, 1) # 65536
        self.res8 = ResidualBlock1D(16, 16)
        
        self.up9 = nn.ConvTranspose1d(16, 8, 4, 2, 1) # 131072
        self.res9 = ResidualBlock1D(8, 8)
        
        self.final_conv = nn.Conv1d(8, 2, 7, 1, 3)
        
    def forward(self, features):
        x = self.fc(features)
        x = x.view(-1, 256, 256)
        
        x = self.res1(self.up1(x))
        x = self.res2(self.up2(x))
        x = self.res3(self.up3(x))
        x = self.res4(self.up4(x))
        x = self.res5(self.up5(x))
        x = self.res6(self.up6(x))
        x = self.res7(self.up7(x))
        x = self.res8(self.up8(x))
        x = self.res9(self.up9(x))
        
        out = self.final_conv(x)
        out = out[:, :, :self.target_len]
        return torch.tanh(out)

