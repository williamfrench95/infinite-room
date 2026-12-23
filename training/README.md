# Training

The code for the model in the plugin: a conditional generator trained by regression, then
fine-tuned adversarially.

These are cleaned-up versions of the scripts behind the plugin's model. Server paths and
monitoring are gone; the architecture, losses and hyperparameters are the originals. The
datasets and checkpoints are not included.

## The pipeline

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
python test_pipeline.py        # every step on a handful of rooms, on CPU

python generate_dataset.py --out data/synthetic
python prepare_real_irs.py --input recordings/ --out data/real
python train_regression.py --data data/synthetic --out runs/regression
python train_adversarial.py --synthetic data/synthetic --real data/real \
    --generator runs/regression/best.pt --out runs/adversarial
python export_onnx.py runs/adversarial/best.pt ../Resources/reverb_model_v7.onnx
python evaluate.py ../Resources/reverb_model_v7.onnx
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

### Evaluation

`evaluate.py` simulates 200 rooms from a separate seed and compares each response with the
simulation (medians, about six minutes on a laptop):

| | T60 error | Decay curve error | Early reflections, correlation | C50 error | Octave band error |
|---|---|---|---|---|---|
| Noise | 23 % | 4.4 dB | 0.80 | 0.5 dB | 0.4 dB |
| Network | 7 % | 1.9 dB | 0.75 | 1.0 dB | 1.4 dB |
| Noise, true decay | 0 % | 1.3 dB | 0.80 | 1.7 dB | 0.4 dB |
| Plugin, true decay | 2 % | 1.2 dB | 0.75 | 1.7 dB | 1.6 dB |

The baseline is white noise with an exponential decay, starting when the direct sound arrives.
A simulated room does not decay exactly as asked. The first two rows know only what was asked;
the last two get the decay the simulation turned out to have, because the plugin enforces the
decay on its knob. "Early reflections" compares the level in each of the first 80 ms.

- The network learned how the geometry changes the decay. That is where it beats the formula.
- Its early reflections are no closer to the simulation than noise, and its tonal balance is
  worse.
- Once the decay is known, the noise does about as well. On these measures the network adds
  little to the plugin beyond the decay. Whether it sounds better needs a listening test.

## What I learned

- **Regression first.** A separate GAN experiment, a 16.9 M-parameter generator with FiLM
  conditioning, collapsed to a 10 kHz sine wave at epoch 13. The shipped model started its
  adversarial stage from a converged regression model and did not collapse.
- **Transposed convolutions leave a signature.** The outputs carry tones at multiples of fs/16
  and repeat themselves every 768 or 1024 samples, which sounds metallic. The plugin keeps the
  levels and replaces the waveform.
- **The dataset set the ceiling.** All six absorption bands shared one value. The model never
  saw a room that absorbs highs and lows differently, so it cannot make one, and no amount of
  training on that data could fix it.
- **Hold rooms back from the start.** There was no validation split, so the best epoch was
  chosen on the training loss. [`evaluate.py`](evaluate.py) came later.
- **Loss was the wrong thing to watch.** The defects that mattered, decay error and tonal
  tails, only showed up in acoustic measurements. Those now live in
  [`tools/analysis`](../tools/analysis).
