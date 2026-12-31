# Learning Without Clocks: Tie Invariance and the State Cost of Event Order

[![Preprint](https://img.shields.io/badge/arXiv-2610.37823-b31b1b.svg)](https://arxiv.org/abs/2610.37823)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Runtime](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](pyproject.toml)

**Han Wang, Yiling Ma, Jingyuan Bao, Wanjia Huang, Juntao Wu, Saiao Zhou, and Yuman Nie**

Han Wang and Yiling Ma contributed equally. Yuman Nie is the corresponding author.

Hefei Institutes of Physical Science, Chinese Academy of Sciences · Yale University · University of Science and Technology of China

How can a model ignore the order in which simultaneous events are stored and still tell which event arrived first at positive lag? The clock-free event (CFE) layer writes an impulse at each arrival and reads a delayed trace. The trace starts at zero, so the updates commute at a tie. At positive lag, the trace records the influence of earlier arrivals.

The revised manuscript studies the state needed to accumulate a recency-weighted causal pair sum. Under the stated continuity assumptions, three real coordinates per site are necessary and sufficient for the scalar target. The repository includes checks for exact drift, the affine scan, the time-mediated hierarchy, a finite additive-state collision, interpolated crossings and the closed-form point-process compensator.

## Guide to the revised manuscript

Theorem 18 and Proposition S2 give a uniqueness result for suffix-observable continuous realizations of the zero-tie-weight target. The canonical map on reachable states is a homeomorphism on every bounded-count horizon. On the full reachable set, the map is a homeomorphism exactly when it is proper. Section S8.8 distinguishes openness in the ambient manifold from relative openness in the reachable set and gives a smooth counterexample in three dimensions.

| Question | Main text | Supplement |
|---|---|---|
| What makes ties and packet boundaries harmless? | Sections 3–4 and Table 5(a) | Table S0, Tables S2 and S2A, Fig. S6B |
| When is a pair accumulator necessary? | Section 4.4, Theorems 16 and 18 | Sections S8.6 and S8.8, Tables S2B and S2C |
| How do layer depth and direction affect accuracy? | Tables 2 and 3 | Tables S1A–S1C, S5, S5B and S5C |
| How do complete systems compare? | Table 4 and Section 6.5 | Tables S3, S4 and S8B, Section S13 and Tables S12, S12B and S12C |
| How do timing perturbations and skipping affect predictions? | Table 5(b), Fig. 9(d) and Section 6.7 | Tables S6-A, S6-B, S7, S10, S10B and S11 |

- **SHD.** With a single streaming layer, directed pairs improve accuracy over the additive control by 14.08 percentage points when recordings have equal weight and 6.49 points when speakers have equal weight. A second first-order layer nearly closes the gap at higher state cost. In the segmented full system, the invariance guarantee covers the CFE state for a fixed marked stream. Moving a readout boundary can change the prediction.
- **DVS128 Gesture.** On 264 official test clips, directed reads reduce same-arm opposite-direction errors relative to symmetric reads at 50, 100 and 200 ms. The 209 development clips are evaluated separately.
- **Certified execution.** On five bounded-residual panels, the outward-rounded FP32 guard yields 1.78–2.32× single-core speedups with zero observed top-1 changes across 34,305 recordings. Each comparison uses the same model's full two-stage execution. For N-Cars, Fig. 9(d) reports the earlier idle-workstation run (2.38×, Table S6-A). The strict FP32 timing is 2.32× (Table S10). Table S10B reports a separate single-seed sweep.

## Code and pretrained models

See [the checkpoint guide and example](CHECKPOINTS.md) for model selection, file counts, inference inputs, and limitations. This offline distribution builds on the v1.0.1 source tree. Checkpoints are embedded under [checkpoints](checkpoints/INDEX.csv), with 114 weights for 8 datasets and evidence across 14. The [optional five-fold and additional weights](https://drive.google.com/drive/folders/1Km9Tgh5fFgt5K6V2mxFckBfjvlStB1iu) extend the bundle to 252 assets across 12 datasets. See [restoration instructions](CHECKPOINTS.md) for assembling the full ZIP. The [SHD four-arm recipe](benchmarks/audio_spiking/SHD_CONFIG_A.md) includes the complete classifier and the fit-only training entry point.

## Quick start

```bash
python -m pip install -e ".[test]"
python scripts/verify_checkpoints.py --checkpoint-root checkpoints
python scripts/smoke_pretrained.py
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

The table below describes the archived benchmark release used by the reproduction commands. The revised manuscript reports additional controlled experiments in separate tables. In particular, the archived Gesture scores below come from a different model than the four-arm comparison in Table 3(b).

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

## Reproduction scope

The [preparation guide](benchmarks/DATA_PREPARATION.md) lists the benchmark entry points. Use the evidence command for archived records, for example `python -m benchmarks.audio_spiking.speech_commands_rates evidence`. The benchmark CLI's generic training option fits a reference Ridge model on prepared features. The SHD Config A trainer is separate. Raw recordings, full training pipelines for every dataset, and original machines are outside this archive. The pretrained modules provide inference on appropriately prepared inputs. See the checkpoint guide for dependencies, statistical conventions, and external estimators.

## Citation

```bibtex
@article{wang2026learning,
  title = {Learning Without Clocks: Tie Invariance and the State Cost of Event Order},
  author = {Wang, Han and Ma, Yiling and Bao, Jingyuan and Huang, Wanjia and Wu, Juntao and Zhou, Saiao and Nie, Yuman},
  journal = {arXiv preprint arXiv:2610.37823},
  year = {2026},
  doi = {10.48550/arXiv.2610.37823}
}
```
