# Controlled SHD Config A

## Architecture

All four arms use 700 input channels mapped to 88 sites, six event letters, a 32-dimensional state at each site, and ten queries from 100 to 1,000 ms. The state is concatenated with four parity-specific count and recency features. The classifier applies the original feature scaling followed by `Linear(3168, 256) → GELU → Dropout(0.1) → Linear(256, 20)`.

| Arm | State update | Trainable parameters |
| --- | --- | ---: |
| ADD | First-order additive state | 816,880 |
| TM-Sym | Symmetric delayed pair interaction | 817,372 |
| EWS-2 | Exponentially decayed, immediate pair interaction | 817,372 |
| TM-Dir | Directed delayed pair interaction | 817,372 |

The [model definitions](shd_config_a/model.py) implement all four networks with the shared classifier. The [segmented scan](shd_config_a/scan.py) supplies the affine scan and its gradient. The [training update](shd_config_a/optimization.py) accumulates one recording at a time over the registered batch of 16.

## Training input

Download and extract the official training file. Pass the resulting HDF5 to `--train-source`. The trainer accepts the registered bytes of the 8,156-recording training split and reconstructs integer microseconds relative to the first event. The registered archive and extracted HDF5 have these digests. [Official SHD training ZIP](https://zenkelab.org/datasets/shd/shd_train.h5.zip)

| File | SHA-256 |
| --- | --- |
| `shd_train.h5.zip` | `d21bf17b71bededa52cc9134717b2bfee25dc4a99a94c1807be9a3c4f9697dc4` |
| `shd_train.h5` | `2bddb4bd46732f09982b7d1631b7c29c19853c73d3d240e3eb32bba909bdd6c1` |

An existing copy of the prepared training cache is also accepted. It must contain the six files with the hashes listed in [the input loader](shd_config_a/data.py). Preflight uses the original training-side speaker split with speaker 3 held out. The formal fit uses all 8,156 recordings at the fixed endpoint.

## Run the four arms

```bash
for arm in ADD TM-Sym EWS-2 TM-Dir; do
  for seed in 23 1 2; do
    python -m benchmarks.audio_spiking.shd_config_a.train train --train-source data/shd/shd_train.h5 --arm "$arm" --seed "$seed" --device cuda
  done
done
```

Each arm runs 44 epochs with AdamW, learning rate 0.001, weight decay 0.0001, gradient clipping at 1, and label smoothing 0.05. The loss is the equally weighted mean of ten query cross-entropies. Config A augments each recording with time scaling, channel translation and event deletion.

Run the same command again to resume from the latest full epoch. The output folder contains `FIT_LOCK.json`, `RESUME.pt`, `CURVE.json`, `FINAL.pt` and `RESULT.json`. The reference Ridge entry point remains under `benchmarks.audio_spiking.shd`.

The original comparison continued ADD from authenticated epoch-16 checkpoints and used archived 44-epoch TM-Dir checkpoints. Fresh runs use the same registered recipe. If you have the original epoch-16 ADD checkpoint, `--archived-add /path/to/checkpoint.pt` verifies its seed-specific hash and restores its optimizer and sampling states on CUDA. Checkpoint assets and original result provenance are tracked separately in their release records.
