"""HiFi-GAN style multi-period and multi-scale discriminators, taking stereo input."""
import torch
import torch.nn as nn
import torch.nn.functional as F

PERIODS = (2, 3, 5, 7, 11, 17)


class PeriodDiscriminator(nn.Module):
    """Folds the waveform into rows of `period` samples and judges it with 2-D convolutions."""

    def __init__(self, period):
        super().__init__()
        self.period = period
        norm = nn.utils.spectral_norm
        self.convs = nn.ModuleList([
            norm(nn.Conv2d(2, 32, (5, 1), (3, 1), (2, 0))),
            norm(nn.Conv2d(32, 64, (5, 1), (3, 1), (2, 0))),
            norm(nn.Conv2d(64, 128, (5, 1), (3, 1), (2, 0))),
            norm(nn.Conv2d(128, 256, (5, 1), (3, 1), (2, 0))),
            norm(nn.Conv2d(256, 256, (5, 1), 1, (2, 0))),
        ])
        self.conv_post = norm(nn.Conv2d(256, 1, (3, 1), 1, (1, 0)))

    def forward(self, x):
        batch, channels, length = x.shape
        x = F.pad(x, (0, -length % self.period), mode="reflect")
        x = x.view(batch, channels, -1, self.period)
        features = []
        for conv in self.convs:
            x = F.leaky_relu(conv(x), 0.1)
            features.append(x)
        x = self.conv_post(x)
        features.append(x)
        return torch.flatten(x, 1), features


class MultiPeriodDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.discriminators = nn.ModuleList([PeriodDiscriminator(p) for p in PERIODS])

    def forward(self, x):
        scores, features = zip(*(d(x) for d in self.discriminators))
        return list(scores), list(features)


class ScaleDiscriminator(nn.Module):
    def __init__(self, use_spectral_norm=False):
        super().__init__()
        norm = nn.utils.spectral_norm if use_spectral_norm else nn.utils.parametrizations.weight_norm
        self.convs = nn.ModuleList([
            norm(nn.Conv1d(2, 128, 15, 1, 7)),
            norm(nn.Conv1d(128, 128, 41, 2, 20, groups=4)),
            norm(nn.Conv1d(128, 256, 41, 2, 20, groups=16)),
            norm(nn.Conv1d(256, 512, 41, 4, 20, groups=16)),
            norm(nn.Conv1d(512, 1024, 41, 4, 20, groups=16)),
            norm(nn.Conv1d(1024, 1024, 41, 1, 20, groups=16)),
            norm(nn.Conv1d(1024, 1024, 5, 1, 2)),
        ])
        self.conv_post = norm(nn.Conv1d(1024, 1, 3, 1, 1))

    def forward(self, x):
        features = []
        for conv in self.convs:
            x = F.leaky_relu(conv(x), 0.1)
            features.append(x)
        x = self.conv_post(x)
        features.append(x)
        return torch.flatten(x, 1), features


class MultiScaleDiscriminator(nn.Module):
    """One discriminator on the raw waveform and two on 2x average-pooled copies of it."""

    def __init__(self):
        super().__init__()
        self.discriminators = nn.ModuleList([
            ScaleDiscriminator(use_spectral_norm=True), ScaleDiscriminator(), ScaleDiscriminator()])
        self.pools = nn.ModuleList([nn.Identity(), nn.AvgPool1d(4, 2, 2), nn.AvgPool1d(4, 2, 2)])

    def forward(self, x):
        scores, features = zip(*(d(pool(x)) for pool, d in zip(self.pools, self.discriminators)))
        return list(scores), list(features)
