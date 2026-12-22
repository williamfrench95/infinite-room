# Analysis scripts

Python measurements of impulse responses and of the network. They found the problems that the
plugin's conditioning solves, and they produce its calibration table.

```bash
pip install -r requirements.txt
```

| Script | |
|---|---|
| `irmetrics.py <wav or folder>` | Decay (Schroeder T20), onset, tail tones and stereo correlation |
| `input_sensitivity.py <onnx>` | Which of the 16 inputs change the network's output |
| `calibrate_t60.py <onnx>` | Decay the network gives against the decay it is asked for |
| `clicks.py <wav>` | Finds clicks, in the output of `InfiniteRoomHostTest --stress` |
| `condition.py` | Python version of `Source/model/IRConditioner.cpp`, used by `calibrate_t60.py` and `training/evaluate.py` |
| `roommap.py` | Python version of `Source/model/RoomMapper.h` |
