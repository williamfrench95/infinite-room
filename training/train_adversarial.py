"""Stage two: fine-tune the generator adversarially against measured rooms.

The simulated set anchors the generator to its conditioning: spectral, waveform and stereo
losses compare each output with the simulated room for the same features. The discriminators
see 8192-sample segments and compare those outputs with unpaired measured rooms. They run
alone for the first epochs. After that the adversarial weight rises while the regression
weights fall. An epoch is one pass over the measured set.

    python train_adversarial.py --synthetic data/synthetic --real data/real \\
        --generator runs/regression/best.pt --out runs/adversarial
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data import RealRooms, SyntheticRooms
from discriminators import MultiPeriodDiscriminator, MultiScaleDiscriminator
from model import ConditionalGenerator

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IR_LENGTH = 120_000
SEGMENT = 8192

LR_GENERATOR, LR_DISCRIMINATOR, LR_DECAY = 2e-4, 4e-4, 0.999
BETAS = (0.8, 0.99)
FEATURE_MATCHING, COHERENCE = 2.0, 0.5
# (start, end) of the weights that move linearly over the run
ADVERSARIAL, STFT, WAVEFORM = (0.1, 0.5), (1.5, 1.0), (0.75, 0.5)

MAX_CONSECUTIVE_NAN = 5
MAX_ROLLBACKS = 3

# Small, medium and large rooms used to detect a collapsed generator.
PROBE_ROOMS = [
    [4.0, 5.0, 2.8, 0.6, *[0.85] * 6, 1.0, 1.5, 1.5, 3.0, 3.5, 1.5],
    [8.0, 10.0, 3.2, 1.4, *[0.45] * 6, 2.0, 3.0, 1.5, 6.0, 7.0, 1.5],
    [14.0, 19.0, 5.5, 3.8, *[0.2] * 6, 4.0, 6.0, 2.0, 10.0, 13.0, 1.8],
]


# Losses ---------------------------------------------------------------------------------------

def discriminator_loss(real_scores, fake_scores):
    return sum(torch.mean((r - 1) ** 2) + torch.mean(f ** 2) for r, f in zip(real_scores, fake_scores))


def adversarial_loss(fake_scores):
    return sum(torch.mean((f - 1) ** 2) for f in fake_scores)


def feature_matching_loss(real_features, fake_features):
    return sum(torch.mean(torch.abs(r.detach() - f))
               for real, fake in zip(real_features, fake_features) for r, f in zip(real, fake))


def stft_loss(prediction, target, sizes=(256, 512, 1024, 2048)):
    """Spectral convergence plus log-magnitude L1. The log term keeps the quiet tail in play."""
    prediction, target = prediction.float(), target.float()
    loss = 0.0
    for size in sizes:
        window = torch.ones(size, device=prediction.device)
        for channel in range(2):
            p, t = (torch.stft(x[:, channel], size, size // 4, size, window=window, return_complex=True).abs()
                    for x in (prediction, target))
            loss = loss + torch.norm(t - p) / (torch.norm(t) + 1e-8)
            loss = loss + F.l1_loss(torch.log(p + 1e-8), torch.log(t + 1e-8))
    return loss / (len(sizes) * 2)


def stereo_loss(prediction, target):
    """Match the target's left/right similarity and penalise an energy imbalance."""
    prediction, target = prediction.float(), target.float()
    similarity = [F.cosine_similarity(x[:, 0], x[:, 1], dim=-1).mean() for x in (prediction, target)]
    left, right = (prediction[:, c].pow(2).mean() for c in range(2))
    return torch.abs(similarity[0] - similarity[1]) + torch.abs(left - right) / (left + right + 1e-8)


# Safety ---------------------------------------------------------------------------------------

@torch.no_grad()
def find_collapse(generator):
    """Return a description of the failure, or None when the probe rooms look healthy."""
    generator.eval()
    irs = generator(torch.tensor(PROBE_ROOMS, device=DEVICE)).float().cpu().numpy()
    generator.train()
    for i, ir in enumerate(irs):
        if np.abs(ir).max() < 0.01:
            return f"probe {i} is silent"
        spectrum = np.abs(np.fft.rfft(ir[0]))
        centroid = np.sum(np.fft.rfftfreq(IR_LENGTH, 1 / 48000) * spectrum) / (spectrum.sum() + 1e-8)
        if not 50 <= centroid <= 15_000:
            return f"probe {i} has its spectral centroid at {centroid:.0f} Hz"
        if np.corrcoef(ir)[0, 1] > 0.9999:
            return f"probe {i} is mono"
    if np.abs(irs[0] - irs[2]).mean() < 1e-4:
        return "every room sounds the same"
    return None


def save(path, modules, epoch, metrics):
    temporary = path.with_suffix(".tmp")
    torch.save({"epoch": epoch, "metrics": metrics,
                **{f"{name}_state": module.state_dict() for name, module in modules.items()}}, temporary)
    temporary.replace(path)


def load(path, modules):
    state = torch.load(path, map_location=DEVICE)
    for name, module in modules.items():
        module.load_state_dict(state[f"{name}_state"])
    return state["epoch"], state["metrics"]


# Training -------------------------------------------------------------------------------------

def endless(loader):
    while True:
        yield from loader


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--synthetic", type=Path, required=True)
    parser.add_argument("--real", type=Path, required=True)
    parser.add_argument("--generator", type=Path, required=True, help="stage-one checkpoint")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--warmup", type=int, default=10, help="epochs that train only the discriminators")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--checkpoint-every", type=int, default=10)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    generator = ConditionalGenerator().to(DEVICE)
    generator.load_state_dict(torch.load(args.generator, map_location=DEVICE)["model_state_dict"])
    mpd, msd = MultiPeriodDiscriminator().to(DEVICE), MultiScaleDiscriminator().to(DEVICE)
    discriminator_parameters = [*mpd.parameters(), *msd.parameters()]
    opt_g = torch.optim.AdamW(generator.parameters(), lr=LR_GENERATOR, betas=BETAS)
    opt_d = torch.optim.AdamW(discriminator_parameters, lr=LR_DISCRIMINATOR, betas=BETAS)
    schedules = [torch.optim.lr_scheduler.ExponentialLR(o, LR_DECAY) for o in (opt_g, opt_d)]
    modules = {"generator": generator, "mpd": mpd, "msd": msd, "opt_g": opt_g, "opt_d": opt_d}

    options = dict(batch_size=args.batch_size, shuffle=True, drop_last=True,
                   num_workers=args.workers, pin_memory=DEVICE == "cuda")
    real_loader = DataLoader(RealRooms(args.real), **options)
    synthetic = endless(DataLoader(SyntheticRooms(args.synthetic), **options))

    start, best = 0, float("inf")
    latest = args.out / "latest.pt"
    if latest.exists():
        epoch, metrics = load(latest, modules)
        start, best = epoch + 1, metrics["best"]
        print(f"resuming at epoch {start}")

    def judge(audio):
        """Scores and feature maps from both discriminators, concatenated."""
        (mpd_scores, mpd_features), (msd_scores, msd_features) = mpd(audio), msd(audio)
        return mpd_scores + msd_scores, mpd_features + msd_features

    consecutive_nan = rollbacks = 0
    for epoch in range(start, args.epochs):
        began, d_losses, g_losses = time.time(), [], []
        warming_up = epoch < args.warmup
        progress = max(0.0, (epoch - 1 - args.warmup) / (args.epochs - args.warmup))
        w_adversarial, w_stft, w_waveform = (a + (b - a) * progress for a, b in (ADVERSARIAL, STFT, WAVEFORM))

        for real in real_loader:
            real = real.to(DEVICE)
            features, target = (x.to(DEVICE) for x in next(synthetic))
            begin = torch.randint(0, IR_LENGTH - SEGMENT, (1,)).item()
            segment = slice(begin, begin + SEGMENT)

            with torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=DEVICE == "cuda"):
                fake = generator(features)
                real_scores, _ = judge(real[:, :, segment])
                fake_scores, _ = judge(fake[:, :, segment].detach())
                d_loss = discriminator_loss(real_scores, fake_scores)
            opt_d.zero_grad()
            d_loss.backward()
            torch.nn.utils.clip_grad_norm_(discriminator_parameters, 1.0)
            opt_d.step()
            d_losses.append(d_loss.item())
            if warming_up:
                continue

            with torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=DEVICE == "cuda"):
                fake_scores, fake_features = judge(fake[:, :, segment])
                _, real_features = judge(real[:, :, segment])
                g_loss = (w_adversarial * adversarial_loss(fake_scores)
                          + FEATURE_MATCHING * feature_matching_loss(real_features, fake_features)
                          + w_stft * stft_loss(fake, target)
                          + w_waveform * F.l1_loss(fake.float(), target.float())
                          + COHERENCE * stereo_loss(fake, target))

            if torch.isnan(g_loss) or torch.isnan(d_loss):
                consecutive_nan += 1
                if consecutive_nan >= MAX_CONSECUTIVE_NAN:
                    if rollbacks == MAX_ROLLBACKS or not latest.exists():
                        raise SystemExit("training diverged")
                    load(latest, modules)
                    rollbacks, consecutive_nan = rollbacks + 1, 0
                    print(f"NaN: rolled back to the last checkpoint ({rollbacks}/{MAX_ROLLBACKS})")
                continue
            consecutive_nan = 0
            opt_g.zero_grad()
            g_loss.backward()
            torch.nn.utils.clip_grad_norm_(generator.parameters(), 1.0)
            opt_g.step()
            g_losses.append(g_loss.item())

        seconds = time.time() - began
        if warming_up:
            print(f"warm-up {epoch}: D {np.mean(d_losses):.4f} ({seconds:.0f} s)")
            continue
        for schedule in schedules:
            schedule.step()

        average = float(np.mean(g_losses)) if g_losses else float("inf")
        improved = average < best
        best = min(best, average)
        print(f"epoch {epoch}: D {np.mean(d_losses):.4f}  G {average:.4f}  ({seconds:.0f} s)")
        if epoch % args.checkpoint_every == 0 and (problem := find_collapse(generator)):
            print(f"WARNING: generator collapse, {problem}")

        metrics = {"D_loss": float(np.mean(d_losses)), "G_loss": average, "best": best}
        save(latest, modules, epoch, metrics)
        if improved:
            save(args.out / "best.pt", modules, epoch, metrics)
        if epoch % args.checkpoint_every == 0:
            save(args.out / f"epoch{epoch:04d}.pt", modules, epoch, metrics)


if __name__ == "__main__":
    main()
