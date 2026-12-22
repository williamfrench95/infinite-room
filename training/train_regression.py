"""Stage one: regress simulated impulse responses from their room features.

Loss = multi-resolution STFT magnitude L1 + waveform L1 + 0.1 x stereo cross-correlation L1.
The best epoch (160, loss 0.1025) is the starting point for train_adversarial.py.

    python train_regression.py --data data/synthetic --out runs/regression
"""
import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from data import SyntheticRooms
from model import ConditionalGenerator

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-5
PATIENCE = 30            # epochs without improvement before stopping
MILESTONE_EVERY = 50


class MultiResolutionSTFTLoss(nn.Module):
    def __init__(self, window_sizes=(256, 512, 1024, 2048)):
        super().__init__()
        self.window_sizes = window_sizes

    def forward(self, prediction, target):
        prediction, target = prediction.float(), target.float()
        loss = 0.0
        for size in self.window_sizes:
            window = torch.hann_window(size, device=prediction.device)
            for channel in range(2):
                p, t = (torch.stft(x[:, channel], n_fft=size, hop_length=size // 4,
                                   window=window, return_complex=True).abs()
                        for x in (prediction, target))
                loss = loss + F.l1_loss(p, t)
        return loss / (len(self.window_sizes) * 2)


def cross_correlation(stereo):
    left, right = stereo.float().unbind(dim=1)
    n = left.shape[-1] * 2 - 1
    return torch.fft.irfft(torch.fft.rfft(left, n=n) * torch.conj(torch.fft.rfft(right, n=n)))


def save(path, model, optimizer, scaler, epoch, loss, best):
    """Write to a temporary file first, so an interrupted save cannot destroy a checkpoint."""
    temporary = path.with_suffix(".tmp")
    torch.save({"epoch": epoch, "loss": loss, "best": best,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scaler_state_dict": scaler.state_dict()}, temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True, help="output folder of generate_dataset.py")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    loader = DataLoader(SyntheticRooms(args.data), batch_size=args.batch_size, shuffle=True,
                        num_workers=args.workers, pin_memory=DEVICE == "cuda")
    model = ConditionalGenerator().to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scaler = torch.amp.GradScaler(DEVICE, enabled=DEVICE == "cuda")
    stft_loss = MultiResolutionSTFTLoss()

    start, best, stale = 1, float("inf"), 0
    latest = args.out / "latest.pt"
    if latest.exists():
        state = torch.load(latest, map_location=DEVICE)
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scaler.load_state_dict(state["scaler_state_dict"])
        start, best = state["epoch"] + 1, state["best"]
        print(f"resuming at epoch {start}, best loss {best:.4f}")

    for epoch in range(start, args.epochs + 1):
        model.train()
        total = 0.0
        for features, target in tqdm(loader, desc=f"epoch {epoch}/{args.epochs}"):
            features, target = features.to(DEVICE), target.to(DEVICE)
            optimizer.zero_grad()
            with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
                prediction = model(features)
                loss = (stft_loss(prediction, target) + F.l1_loss(prediction, target)
                        + 0.1 * F.l1_loss(cross_correlation(prediction), cross_correlation(target)))
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total += loss.item()

        average = total / len(loader)
        improved = average < best
        best, stale = (average, 0) if improved else (best, stale + 1)
        print(f"epoch {epoch}: loss {average:.4f} (best {best:.4f})")

        checkpoint = (model, optimizer, scaler, epoch, average, best)
        save(latest, *checkpoint)
        if improved:
            save(args.out / "best.pt", *checkpoint)
        if epoch % MILESTONE_EVERY == 0:
            save(args.out / f"epoch{epoch:04d}.pt", *checkpoint)
        if stale >= PATIENCE:
            print(f"no improvement for {PATIENCE} epochs, stopping")
            break


if __name__ == "__main__":
    main()
