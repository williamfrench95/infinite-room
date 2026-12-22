"""Measure how long the network's rooms really decay, for the calibration table.

The network's early decay is not quite the T60 it is given. The plugin inverts this table to find
the value to give it. For each size (row) and T60 given (column) the output is notched, its slow
late floor is removed by enforcing a decay of twice the given T60, and the T20 decay is measured.

If the model changes, run this and paste the rows into ir::calib::kMeasured in
Source/model/RoomMapper.h and CALIB_MEASURED in roommap.py.

    python calibrate_t60.py ../../Resources/reverb_model_v7.onnx
"""
import sys

import numpy as np
import onnxruntime as ort

from condition import enforce_decay
from irmetrics import notch_filter, schroeder_t60, upsampler_notch_freqs
from roommap import CALIB_FED, CALIB_MEASURED, CALIB_SIZES, features_for_fed

FS = 48000


def measure(session, size, t60):
    features = np.array([features_for_fed(size, t60)], dtype=np.float32)
    ir = session.run(["ir"], {"features": features})[0][0].astype(np.float64)
    ir = enforce_decay(notch_filter(ir, FS, upsampler_notch_freqs(FS)), FS, 2 * t60)
    return np.nanmean([schroeder_t60(channel, FS) for channel in ir])


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    session = ort.InferenceSession(sys.argv[1], providers=["CPUExecutionProvider"])
    table = np.array([[measure(session, size, t60) for t60 in CALIB_FED] for size in CALIB_SIZES])
    for row in table:
        print("{ " + ", ".join(f"{value:.3f}f" for value in row) + " },")
    print(f"largest change from the current table: {np.abs(table - np.array(CALIB_MEASURED)).max():.3f} s")


if __name__ == "__main__":
    main()
