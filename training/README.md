# Training

The code for the model in the plugin: a conditional generator trained by regression, then
fine-tuned adversarially. It is the project's fourth model version, hence [`v4/`](v4).

These are cleaned-up versions of the scripts behind the plugin's model. Server paths and
monitoring are gone; the architecture, losses and hyperparameters are the originals. The
datasets and checkpoints are not included.

## The pipeline (`v4/`)

```mermaid
flowchart LR
    A["generate_dataset.py<br/>25,000 simulated rooms"] --> C["train_regression.py<br/>stage one"]
    C --> D["train_adversarial.py<br/>stage two"]
    A --> D
    B["prepare_real_irs.py<br/>1,187 measured rooms"] --> D
    D --> E["export_onnx.py<br/>checked against PyTorch"]
    E --> F["Plugin"]
```

```bash
pip install -r requirements.txt
cd v4
python test_pipeline.py        # every step on a handful of rooms, on CPU

python generate_dataset.py --out data/synthetic
python prepare_real_irs.py --input recordings/ --out data/real
python train_regression.py --data data/synthetic --out runs/regression
python train_adversarial.py --synthetic data/synthetic --real data/real \
    --generator runs/regression/best.pt --out runs/adversarial
python export_onnx.py runs/adversarial/best.pt ../../Resources/reverb_model_v7.onnx
```

### Data

**Simulated.** 25,000 shoebox rooms from pyroomacoustics, using image sources for the early
part and ray tracing for the tail. Rooms are 3–15 × 3–20 × 2.5–6 m with a T60 of 0.5–4.0 s,
recorded by a stereo pair 17 cm apart. The original generator script was not kept, so this
one is rebuilt from its written record. Re-simulating four rooms of the original set gives
matching early reflections and decay curves within 0.3 dB.

**Measured.** 3,595 recordings scanned, 1,984 inside the T60 range, 1,187 used after
rejecting mono and unreadable files. Sources: Sampled Acoustics, OpenAIR, EchoThief,
PastToFuture Reverbs and OpenSLR 28. They are not redistributed here; each has its own
terms.

### Model and losses

A two-layer MLP turns 16 features into a 256 × 256 sequence, and nine transposed-convolution
stages with residual blocks upsample it to 120,000 stereo samples. The MLP holds 96.6 % of
the 34.8 M parameters.

| Stage | Loss | Result |
|---|---|---|
| One | Multi-resolution STFT + waveform L1 + 0.1 × stereo cross-correlation | best epoch 160, loss 0.1025 |
| Two | LSGAN with period and scale discriminators + feature matching, anchored by spectral, waveform and stereo losses to the simulated room | best generator loss at epoch 261 of 500; 87 minutes on one H200 |

The measured rooms have no feature labels, so they are used only as "real" examples for the
discriminators, unpaired. The simulated rooms keep the generator tied to its controls.

## What I learned

- **Regression first.** A separate GAN experiment, a 16.9 M-parameter generator with FiLM
  conditioning, collapsed to a 10 kHz sine wave at epoch 13. The shipped model started its
  adversarial stage from a converged regression model and did not collapse.
- **Transposed convolutions leave tones.** The outputs carry tones at multiples of fs/16.
  The plugin notches them out.
- **The dataset set the ceiling.** All six absorption bands shared one value, so the model
  ignores them, and no amount of training on that data could fix it.
- **Loss was the wrong thing to watch.** The defects that mattered, decay error and tonal
  tails, only showed up in acoustic measurements. Those now live in
  [`tools/analysis`](../tools/analysis).
