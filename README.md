# EEG acquisition-layer impersonation attack and defense

Gradient-free, physically-constrained attack on EEG-based identification
models via sampling-rate and per-channel gain manipulation, plus a static
adversarial-training defense. Evaluated with FAR/FRR/EER across BED,
DREAMER, BIDS and Cho2017, on CNN, LSTM, CNN-LSTM, GNB, ICAConvNet and
Wavelet-ResNet.

## Layout

- `config.py` - all shared constants (seeds, splits, gain bounds, iteration budget)
- `impersonation_fs_attack.py` - base loaders, splitting, victim model training
- `adaptive_impersonation_attack.py` - the attack (hill-climb over fs + gains)
- `adversarial_training_defense.py` - the defense (static adversarial training)
- `far_frr_eer_analysis.py` - security metrics (FAR/FRR/EER, DET curves, bootstrap CI)
- `gnb_baseline.py`, `icaconvnet.py`, `wavelet_resnet.py` - classical + extension architectures
- `old/` - scripts from the earlier sampling-rate-optimization project, not part of this pipeline

## Setup

```
pip install -r requirements.txt
```

## Running on a different session

Every orchestration function takes `session_idx` (default 0). Each dataset
has multiple sessions/trials available (`config.DATASET_UNITS`); this
selects which one the whole run uses, e.g. `session_idx=1` runs on the
second available session instead of the first.

## Future work

1. **Replicate across sessions.** Every result so far uses one session
   per dataset (`session_idx=0`). Rerun the core attack/defense finding
   on each dataset's other available sessions to confirm it is not an
   artifact of which session was picked.

2. **Cross-session train/test split.** Train on one session, test on
   another, instead of splitting within one session. An early exploratory
   check (`results/multi-BED-crosssession/`) found these models collapse
   to near-chance across sessions with zero attack effort, consistent
   with published findings on EEG identification (Özdenizci et al. 2019
   report a similar drop). Running this properly, on the current
   pipeline, turns an assumed limitation into an evidenced one.
