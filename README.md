# Learning Without Clocks: Partition-Invariant Neural Networks

[![Preprint](https://img.shields.io/badge/arXiv-2610.37823-b31b1b.svg)](https://arxiv.org/abs/2610.37823)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Runtime](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](pyproject.toml)

**Han Wang, Jingyuan Bao, Juntao Wu, Saiao Zhou, Yuman Nie**

Hefei Institutes of Physical Science, Chinese Academy of Sciences, and University of Science and Technology of China

CFE layers evolve in physical time and apply commuting event updates. Partition boundaries and the serialization of a tie group preserve the result. A delayed trace lets the layer retain event order, with an effect that goes to zero as two timestamps converge. The executable checks cover exact drift, affine scan, TM hierarchy, a finite additive-state collision, interpolated crossings, and the closed point-process compensator.

## Quick start

```bash
python -m pip install -e ".[test]"
python -m pytest tests
python -m theory_checks.run_all_theory_checks
python scripts/recompute_public_tables.py
```

GCC or Clang is required for native tests. The loader builds the C libraries on first use with strict floating-point flags.

```python
import torch
from lwc import CFELayer

layer = CFELayer(n_channels=3).double()
t = torch.tensor([100, 100, 250, 500])
c = torch.tensor([0, 2, 1, 0])
m = torch.tensor([0.6, 0.1, 0.3, 0.8], dtype=torch.float64)
whole = layer(t, c, m, end_us=750)
packet = layer.scan_packets([(t[:1], c[:1], m[:1]), (t[1:], c[1:], m[1:])], end_us=750)
tie = torch.tensor([1, 0, 2, 3])
assert torch.equal(whole, packet) and torch.equal(whole, layer(t[tie], c[tie], m[tie], end_us=750))
```

## Results and comparison protocols

The benchmark table keeps first blind evaluations, frozen amendments on previously evaluated panels, and grouped holdouts separate. CFE and ADD designate ordered and matched additive constructions where training provenance supports that attribution.

| Dataset | Protocol | Representative result | Reference |
|---|---|---|---|
| N-Cars | First official evaluation | 8,127/8,607 (94.42%) | Event-SSM 78.60%, centered voxel model 93.18% |
| Speech Commands v2 | First official evaluation, 11,005 utterances per rate | CFE 86.76% at 8 kHz, 89.24% at 44.1 kHz | Fixed-window DS-CNN 40.66% / 5.57%. Rate-scaled DS-CNN 88.61% / 91.05% |
| PhysioNet 2012 | First evaluation, 4,000 cases per cohort | ADD AUROC 82.67% / 84.29% | GRU AUROC 78.66% / 79.86% |
| WISDM | Seven held-out people | Watch 75.50%, dual-stream 70.59%, phone 37.63% person-equal macro-F1 | MultiRocket 72.76%, 70.49%, 34.51% respectively. Phone estimator reconstructed on CPU |
| SSC | Archived official evaluation | 18,139/20,382 (89.00%) | ESSM-wide 17,947/20,382 |
| DVS Gesture | Archived official evaluation | 1 s 234/264, full 251/264 | Separate matched-window comparisons |
| UCI HAR | Frozen amendment, 2,947 windows | ADD 2,820/2,947 (95.69%) | Archived CFE 2,767/2,947 |
| DVS-Lip | Frozen amendment, 4,975 clips | Full word 73.11%, 500 ms 33.55% | Matched MSTP ensemble 72.28% / 32.86% |
| SHD | Frozen amendment, 2,264 clips | ADD at 1 s 2,158/2,264 (95.32%) | Archived 1 s ensemble 2,075/2,264 |
| NinaPro DB2 | Separate repetition holdout and bidirectional transfer | ADD 2,091/3,824 and 2,077/4,289 within person | TCN 3,061/3,824 and 3,000/4,289 |
| MIT STAG | Forward and reverse holdout | 128/256 sites: 805/3,453 and 994/5,700 | Full 548 sites: 1,050/3,453 and 1,011/5,700 |
| BTS3 V2 | Eight held-out objects | Three-finger load kernel 812/920 | Matched MLP 797/920 |
| BioTac Basic | Four held-out objects | CoP-ADD and CoP-CFE 80/111 | Mean features 79/111 |
| NeuTouch | Held-out acquisition blocks | Waiting-evidence model 77/80 | Taxel-ADD 76/80 |

Physical two-stage gating preserved predictions in the audited benchmark panels. The synthetic harness verifies the certificate independently and reports mean, P50, P80 and P95 latency with alternating execution order.

## Reproduce and mount

1. Use `python -m benchmarks.audio_spiking.speech_commands_rates evidence` to inspect the six-rate record. The 14 entry points and source layouts are listed in [data preparation](benchmarks/DATA_PREPARATION.md).
2. Download the desired weight ZIPs to a local directory and run `python scripts/verify_checkpoints.py --asset-dir downloads --checkpoint-root checkpoints`. Add `--dataset dvs_lip` to mount just that dataset. The checkpoint manifest lists the required ZIP parts and file hashes. BTS3 V2, BioTac Basic and NeuTouch currently have released evidence without separate checkpoint bundles.
3. Use `score` for an independently locked prediction/label pair. Use `train` for the supplied reference Ridge head on prepared features. The reference trainer and portable CFE site illustrate the method. The released evidence preserves the original protocol, and the pretrained pipelines have architecture-specific preprocessing.

The report command rebuilds the 14 benchmark rows and the included reproducible intervals from privacy-safe statistics. Full source-aligned predictions may be kept separately when redistribution terms restrict them.

## Citation

```bibtex
@article{wang2026learning,
  title = {Learning Without Clocks: Partition-Invariant Neural Networks},
  author = {Wang, Han and Bao, Jingyuan and Wu, Juntao and Zhou, Saiao and Nie, Yuman},
  journal = {arXiv preprint arXiv:2610.37823},
  year = {2026},
  doi = {10.48550/arXiv.2610.37823}
}
```
