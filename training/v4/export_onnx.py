"""Export a checkpoint from either stage to the ONNX file the plugin loads.

The export is checked against PyTorch before the script reports success.

    python export_onnx.py runs/adversarial/best.pt ../../Resources/reverb_model_v7.onnx
"""
import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from model import ConditionalGenerator

TOLERANCE = 1e-4
PROBE = [[8.0, 10.0, 3.2, 1.4, *[0.45] * 6, 2.0, 3.0, 1.5, 6.0, 7.0, 1.5]]


def load_generator(path):
    state = torch.load(path, map_location="cpu")
    model = ConditionalGenerator()
    model.load_state_dict(state.get("generator_state") or state["model_state_dict"])
    return model


def export(model, path):
    """Write the ONNX file and return its largest deviation from PyTorch."""
    model.eval()         # batch norm must use its running statistics
    features = torch.tensor(PROBE)
    torch.onnx.export(model, (features,), str(path), opset_version=14, dynamo=False,
                      input_names=["features"], output_names=["ir"])
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        expected = model(features).numpy()
    return float(np.abs(session.run(["ir"], {"features": features.numpy()})[0] - expected).max())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    error = export(load_generator(args.checkpoint), args.output)
    print(f"{args.output}: {args.output.stat().st_size / 1e6:.0f} MB, max error {error:.1e}")
    if error > TOLERANCE:
        raise SystemExit("export does not match PyTorch")


if __name__ == "__main__":
    main()
