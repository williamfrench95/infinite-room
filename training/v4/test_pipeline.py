"""Runs the whole pipeline on a handful of rooms: simulate, prepare, train both stages, export.

It checks that the code works end to end, not that the model is any good.

    python test_pipeline.py
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from model import ConditionalGenerator

HERE = Path(__file__).resolve().parent


def run(script, *arguments):
    print(f"\n$ {script}", *arguments, flush=True)
    subprocess.run([sys.executable, HERE / script, *map(str, arguments)], check=True)


def main():
    parameters = sum(p.numel() for p in ConditionalGenerator().parameters())
    assert parameters == 34_809_818, parameters

    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        run("generate_dataset.py", "--out", work / "synthetic", "--count", 4, "--workers", 2)
        features = np.load(work / "synthetic/features_v4.npy")
        assert features.shape == (4, 16) and np.isfinite(features).all()

        # Stand-ins for measured rooms: decaying noise. The third is too dry and must be rejected.
        (work / "recordings").mkdir()
        rng = np.random.default_rng(0)
        for name, seconds in (("a", 0.8), ("b", 1.6), ("dry", 0.1)):
            t = np.arange(3 * 44_100) / 44_100
            noise = rng.standard_normal((len(t), 2)) * 10 ** (-3 * t / seconds)[:, None]
            sf.write(work / "recordings" / f"{name}.wav", 0.3 * noise / np.abs(noise).max(), 44_100)
        run("prepare_real_irs.py", "--input", work / "recordings", "--out", work / "real")
        assert sorted(p.stem for p in (work / "real").glob("*.npy")) == ["a", "b"]

        run("train_regression.py", "--data", work / "synthetic", "--out", work / "regression",
            "--epochs", 1, "--batch-size", 2, "--workers", 0)
        adversarial = ("--synthetic", work / "synthetic", "--real", work / "real",
                       "--generator", work / "regression/best.pt", "--out", work / "adversarial",
                       "--warmup", 1, "--batch-size", 2, "--workers", 0, "--checkpoint-every", 1)
        run("train_adversarial.py", *adversarial, "--epochs", 2)
        run("train_adversarial.py", *adversarial, "--epochs", 3)      # resumes from latest.pt
        run("export_onnx.py", work / "adversarial/best.pt", work / "model.onnx")
    print("\nPASS")


if __name__ == "__main__":
    main()
