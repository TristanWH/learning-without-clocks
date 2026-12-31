# Download and benchmark layout

Download data under each provider's terms and keep the official test split separate. Prepared data are mounted below `--data-root` (or `LWC_DATA_ROOT`). Each dataset has its own directory named by the module's data key, for example `speech_commands_v2`. Verify the external checkpoint archive before use.

| Dataset | Official source | Module |
|---|---|---|
| N-Cars | [Prophesee Automotive](https://www.prophesee.ai/dataset-n-cars/) | `event_vision.ncars` |
| DVS Gesture | [IBM DVS128 Gesture](https://research.ibm.com/interactive/dvsgesture/) | `event_vision.dvs_gesture` |
| DVS-Lip | [DVS-Lip authors](https://sites.google.com/view/event-based-lipreading) | `event_vision.dvs_lip` |
| SHD | [Zenke Lab](https://zenkelab.org/resources/spiking-heidelberg-datasets-shd/) | `audio_spiking.shd` |
| SSC | [Zenke Lab](https://zenkelab.org/resources/spiking-heidelberg-datasets-shd/) | `audio_spiking.ssc` |
| Speech Commands v2 | [TensorFlow dataset](https://www.tensorflow.org/datasets/catalog/speech_commands) | `audio_spiking.speech_commands_rates` |
| PhysioNet 2012 | [PhysioNet Challenge 2012](https://physionet.org/content/challenge-2012/1.0.0/) | `clinical_tpp.physionet2012` |
| UCI HAR | [UCI HAR](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) | `inertial_emg.uci_har` |
| WISDM | [UCI WISDM](https://archive.ics.uci.edu/dataset/507/wisdm+smartphone+and+smartwatch+activity+and+biometrics+dataset) | `inertial_emg.wisdm_wearable` |
| NinaPro DB2 | [NinaPro DB2](https://ninapro.hevs.ch/instructions/DB2.html) | `inertial_emg.ninapro_db2` |
| BioTac Basic | [Authors' slip detection software and data references](https://github.com/3dperceptionlab/biotac-slip-detection) | `tactile.biotac` |
| BTS3 | [BioTac SP stability set](https://github.com/3dperceptionlab/biotacsp-stability-set-v2) | `tactile.bts3` |
| NeuTouch | [VT-SNN authors](https://github.com/yayaneath/VT-SNN) | `tactile.neutouch` |
| MIT STAG | [MIT STAG project](https://stag.csail.mit.edu/) | `tactile.mit_stag` |

Call modules as `python -m benchmarks.<module> <mode>`.

- `evidence` reads the released, fixed scorecard. No sensor files are opened.
- `score` reads `predictions.npz` with string `ids` plus named `[N,C]` or `[N,S,C]` score arrays, and `labels.npz` with the same IDs, integer `labels`, and optional `group`. Place the matching release and prediction lock under the mounted checkpoint root for that dataset.
- `train` fits a reference Ridge head with fit-only scaling from `fit_features.npz`; evaluate the result using `dev_features.npz`. Both contain `x` and integer `labels`. This baseline accepts prepared features and does not choose the archive's frozen folds, augmentation schedule, or source-specific preprocessing.

For end-to-end training of the controlled SHD comparison, use the separate [Config A entry point](audio_spiking/SHD_CONFIG_A.md) with the verified training HDF5.

For event streams use microseconds and preserve chronological order. For SC-v2, the six conditions are 8, 12, 16, 24 and 44.1 kHz and an 8-to-16 kHz resampling control. Report fixed-sample and rate-scaled framing separately. For multi-cohort clinical and grouped human studies, use the grouping and scoring unit recorded in the released protocol.
