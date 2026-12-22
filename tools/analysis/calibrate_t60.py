"""Regenerate the model's T60 calibration grid (roommap.CALIB_MEASURED).

The table is the model's NATURAL EARLY DECAY with only the late floor removed.
For each size knob (rows) and fed T60 (columns): feed kFed seconds through the
consistent mapping (positions 0.3/0.7/0.7/0.3, no calibration), notch the
k*fs/16 comb, run enforce_decay with target = 2*fed (removes the slow late
floor while leaving the natural early decay), NO damping, then measure the
mean-of-L/R Schroeder T20x3.  Prints the grid (rows=size, cols=fed) and its
diff against the current table, and optionally writes a CSV.  Paste the rows
into ir::calib::kMeasured in Source/RoomMapper.h and CALIB_MEASURED in
roommap.py when the model changes.

CLI:
  python calibrate_t60.py --model <onnx> [--out grid.csv]
"""
import sys
import numpy as np

import irmetrics
import roommap
import model_probe
import condition

SR = model_probe.SR
NOTCH_FREQS = model_probe.NOTCH_FREQS


def measure_grid(sess, in_name):
    grid = []
    for size in roommap.CALIB_SIZES:
        row = []
        for fed in roommap.CALIB_FED:
            feat = roommap.features_for_fed(size, fed)
            ir, _ = model_probe.infer(sess, in_name, feat)
            y = irmetrics.notch_filter(ir, SR, NOTCH_FREQS)
            y = condition._enforce_decay(y, SR, 2.0 * fed)  # remove the late floor only
            t = [irmetrics.schroeder_t60(y[c], SR) for c in range(y.shape[0])]
            row.append(float(np.nanmean(t)))
        grid.append(row)
    return grid


def print_grid(grid):
    print('rows = size knob %s; cols = fed T60 %s'
          % (list(roommap.CALIB_SIZES), list(roommap.CALIB_FED)))
    for size, row in zip(roommap.CALIB_SIZES, grid):
        print('%.1f: %s' % (size, ' '.join('%.3f' % v for v in row)))


def print_diff(grid):
    print('\ndiff vs current roommap.CALIB_MEASURED (new - old):')
    for size, row, old in zip(roommap.CALIB_SIZES, grid, roommap.CALIB_MEASURED):
        print('%.1f: %s' % (size, ' '.join('%+.3f' % (v - o) for v, o in zip(row, old))))


def write_csv(path, grid):
    with open(path, 'w') as fh:
        fh.write('size,' + ','.join('%.1f' % f for f in roommap.CALIB_FED) + '\n')
        for size, row in zip(roommap.CALIB_SIZES, grid):
            fh.write('%.1f,' % size + ','.join('%.3f' % v for v in row) + '\n')


def main(argv):
    args = argv[1:]

    def get(flag, default=None):
        return args[args.index(flag) + 1] if flag in args else default

    model = get('--model')
    out = get('--out')
    if not model:
        print(__doc__)
        return 2
    sess, in_name = model_probe.make_session(model)
    grid = measure_grid(sess, in_name)
    print_grid(grid)
    print_diff(grid)
    if out:
        write_csv(out, grid)
        print('wrote', out)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
