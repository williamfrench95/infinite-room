"""Datasets shared by the two training stages."""
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class SyntheticRooms(Dataset):
    """(features, impulse response) pairs written by generate_dataset.py."""

    def __init__(self, root):
        self.audio = Path(root) / "audio"
        self.features = np.load(Path(root) / "features_v4.npy").astype(np.float32)
        self.indices = np.flatnonzero(np.isfinite(self.features[:, 0]))

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        index = self.indices[item]
        ir = np.load(self.audio / f"sample_{index}.npy").astype(np.float32)
        return torch.from_numpy(self.features[index]), torch.from_numpy(ir)


class RealRooms(Dataset):
    """Measured impulse responses written by prepare_real_irs.py. They carry no features."""

    def __init__(self, root):
        self.files = sorted(Path(root).glob("*.npy"))

    def __len__(self):
        return len(self.files)

    def __getitem__(self, item):
        return torch.from_numpy(np.load(self.files[item]).astype(np.float32))
