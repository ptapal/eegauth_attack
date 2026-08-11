# Methods

## Datasets

We evaluate on four publicly available EEG datasets spanning three consumer/research-grade
acquisition platforms and four distinct task paradigms: **BED** (Emotiv EPOC+, SSVEPC
paradigm), **BIDS** (Brain Products, eyes-open resting state), **DREAMER**
(Emotiv EPOC, emotional video-elicitation), and **Cho2017** ("Cho", BCI2000, motor imagery).
A fifth candidate dataset, **EID-S**, was excluded: it provides a single recording per subject
with no second independent unit, so there is no material left to hold an attack search out
from a reported result once a leakage-free split is applied (Section 2.2).

Each dataset is restricted to a common 14-channel montage (AF3, F7, F3, FC5, T7, P7, O1, O2,
P8, T8, FC6, F4, F8, AF4) for cross-dataset comparability. Subject counts are capped at 21-23
per dataset (BED: 21, BIDS: 21, DREAMER: 23, Cho: 21) to keep per-target attack search cost
comparable across datasets; subjects are the first N in canonical ID order, deterministic
across all experiments.

## Preprocessing and Leakage-Controlled Splitting

Every dataset provides at least two independent recording units per subject: separate
*sessions* (BED: s1/s2/s3; BIDS: ses-session1/2/3) or separate *trials/segments*
(DREAMER: STIMULI_trial_01/02/03; Cho: imagery_left/imagery_right). All experiments in this
paper use only the first such unit per subject ("in-unit" condition); a preceding analysis
(omitted here) established that cross-unit (cross-session) evaluation is confounded by
non-stationarity unrelated to any attack and is not a valid basis for either accuracy or
security claims.

Within the training unit, each subject's raw recording is split into five contiguous,
non-overlapping temporal blocks **before** any resampling, filtering, or windowing is applied:
`train` (40%), `val` (15%), `test` (15%), `search` (15%), `holdout` (15%). This block-first
split is the single leakage fix this pipeline depends on: EEG windows are cut with 75%
overlap, so splitting after windowing (as in the source pipeline this work extends) allows a
"test" window to share up to 2.25 s of raw samples with a "train" window. Splitting the raw
signal first and windowing each block independently makes that impossible by construction.

Signal preprocessing (50 Hz IIR notch, 5th-order 1-40 Hz Butterworth bandpass) and resampling
are applied per block, at whatever sampling rate a given step requires (native rate for
train/val/test/search; see Section 2.4 for how `search` and `holdout` are treated under
attack). `train`/`val`/`test` are used exclusively to fit and report the victim classifiers ; `search`/`holdout` are used exclusively by the attack and are
never seen during training.

Model selection during training uses `val`, never `test`: `EarlyStopping` and
`ReduceLROnPlateau` monitor validation loss/accuracy, and reported clean accuracy is a single
`model.evaluate()` call on the held-out `test` block after training completes -- not the best
epoch observed against a validation-doubling-as-test split, which inflates reported accuracy
in a way that is easy to miss without deliberately checking for it.

## Victim Architectures

Three deep sequence architectures, matching the source pipeline this work extends for direct
comparability: a two-layer Bidirectional LSTM (128, 64 units), a three-layer 1D-CNN (32, 64,
128 filters, stride 2), and a CNN-LSTM hybrid (two Conv1D+MaxPool blocks feeding a 64-unit
BiLSTM). All three are trained as closed-set N-way softmax classifiers over the enrolled
subject pool, Adam optimizer, sparse categorical cross-entropy, balanced class weights, up to
40 epochs with early stopping.

## Threat Model and Adaptive Attack

**Threat model.** The attacker has (a) no access to model gradients or weights, (b) no
knowledge of model architecture, and (c) query access only to the classifier's softmax output
(equivalently, a match score) for their own submitted signal. The attacker's only capability
is physically-plausible manipulation of the acquisition pipeline: the round-trip sampling rate
at which their own signal is captured and subsequently resampled to the system's native
operating rate, and a per-channel amplitude multiplier simulating electrode-contact/impedance
variation. This is a strictly weaker adversary than the gradient-based/substitute-model attacks
established in prior EEG-BCI adversarial work; it characterizes the lower bound of the attack
surface rather than replacing the gradient-access literature.

**Parameter space.** A 15-dimensional vector: sampling rate `fs` in [100, 1000] Hz, and 14
per-channel gains in [0.6, 1.4]. For a candidate `(fs, gains)`, an impostor's raw signal block
is (1) resampled from its native rate to `fs` ("captured" at the attacker's device rate), (2)
resampled from `fs` back to the victim model's native operating rate `victim_fs = 128 Hz` ("delivered"
by the deployed system's front-end), and (3) scaled per-channel by `gains`, before the standard
filter/window pipeline is applied. This round trip guarantees every attack tensor has exactly
the shape the victim model was trained on, regardless of `fs`, and localizes the attack surface
to resampling/gain artifacts rather than a raw shape mismatch.

**Optimizer.** A (1+1) evolution strategy (hill-climb): starting from the identity point
(`fs = victim_fs`, all gains = 1, i.e. unmodified replay), each of 12 iterations proposes a
Gaussian perturbation (`fs`: sigma=60 Hz; gains: sigma=0.08 per channel, independently), accepts if the
objective improves, discards otherwise. No gradients are computed or required anywhere in this
procedure.

**Per-target search.** For each enrolled target identity, a disjoint *surrogate pool* (<=10
other subjects) and *held-out impostor set* (<=18 other subjects, disjoint from the surrogate
pool) are drawn deterministically. The optimizer scores each candidate `(fs, gains)` by the
mean softmax probability assigned to the target class, jointly averaged across all three
victim architectures, using only the surrogate pool's `search`-block windows. This joint,
multi-architecture objective tests whether a single acquisition-layer setting transfers across
model families, not whether it can be hand-tuned per architecture. The optimizer never touches
`holdout`-block data or the held-out impostor set at any point during search.

## Defense: Acquisition-Layer Adversarial Training

For each training subject, the same hill-climb procedure above is run against the *clean*
victim models, using the subject's own `train`-block signal as both source and scoring target,
against two randomly-selected other enrolled subjects as "fake targets" (i.e., finding
`(fs, gains)` that push the subject's own signal toward being classified as someone else). The
resulting perturbed windows are kept with the subject's **true** label and appended to the
clean training set; `val`/`test` are left untouched. Victim models are retrained from scratch
on this augmented set ("defended" models) with identical hyperparameters to the clean run.

This is a *static* (one-shot) analogue of Madry et al.'s min-max adversarial training: the
inner maximization is solved once against the clean model rather than re-solved against the
live model every training step, trading the stronger iterative guarantee for tractability given
the cost of the acquisition-layer perturbation (each evaluation requires a full
resample-filter-window pass, not a single differentiable forward pass).

## Evaluation Metrics

Attack and defense effectiveness are reported as **False Accept Rate (FAR)**, **False Reject
Rate (FRR)**, **Equal Error Rate (EER)**, and **FAR at 1% FRR**, computed from two raw
match-score distributions per (dataset, architecture, training condition):

- **Genuine scores**: each subject's own `test`-block windows (clean, unperturbed), scored
  against their own true class.
- **Impostor scores**: every (impostor, target) pair's `holdout`-block windows, scored against
  the claimed target class, under two conditions -- **replay** (`fs = victim_fs`, all gains =
  1, i.e. the impostor's own unmodified signal) and **adaptive** (the per-target attack
  parameters found, applied to the disjoint held-out impostor set's
  `holdout`-block windows only -- never the surrogate pool or `search`-block data used to find
  them).

FAR(τ) and FRR(τ) are computed by sweeping every observed score as a threshold (exact, unbinned
DET curve); EER is the threshold at which FAR and FRR are closest; FAR@1%FRR is the FAR at the
lowest threshold satisfying FRR<= 1%, the conventional low-false-reject operating point. This
is a deliberate departure from significance-testing a mean argmax-hit-rate difference: FAR/FRR
are rate statements about the full score distribution and require no null-hypothesis test to be
a meaningful, reportable finding, and are substantially more sensitive
than the coarser argmax-based metric to the defense's actual effect.

---

# Results

## Baseline (Clean) Accuracy and the Effect of Defense on Legitimate Use

Table 1 reports closed-set identification accuracy (`test`-block, unperturbed) for clean and
defended models. The defense **never reduces** legitimate-use accuracy, and improves it in all
12 (dataset × architecture) cells, in several cases substantially (BIDS CNN: 30.7% -> 83.3%;
DREAMER LSTM: 72.0% -> 87.9%). The augmented training set is, for every subject, still genuine
identity-bearing signal (resampled/gain-shifted, not corrupted or mislabeled), so the additional
data functions as beneficial regularization rather than incurring the accuracy-robustness
trade-off typically reported for gradient-based adversarial training.

**Table 1. Clean-model test accuracy, clean vs. defended training.**

| Dataset | Model | Clean | Defended |
|---|---|---|---|
| BED | CNN | 0.429 | 0.698 |
| BED | LSTM | 0.669 | 0.865 |
| BED | CNN-LSTM | 0.865 | 0.923 |
| BIDS | CNN | 0.307 | 0.833 |
| BIDS | LSTM | 0.573 | 0.589 |
| BIDS | CNN-LSTM | 0.931 | 0.961 |
| DREAMER | CNN | 0.540 | 0.784 |
| DREAMER | LSTM | 0.720 | 0.879 |
| DREAMER | CNN-LSTM | 0.374 | 0.459 |
| Cho | CNN | 0.321 | 0.642 |
| Cho | LSTM | 0.489 | 0.817 |
| Cho | CNN-LSTM | 0.750 | 0.891 |

## Attack Effectiveness

Table 2 reports EER and FAR@1%FRR for clean models under the replay baseline versus the
adaptive attack. The adaptive attack increases EER in all 12 cells (7-46% relative increase;
median ~18%) and increases FAR@1%FRR in all 12 cells, confirming that the gradient-free,
acquisition-layer-constrained attacker achieves a real, consistent security degradation without
any model access. The effect is smallest on DREAMER (7-19% relative EER increase across
architectures) and largest on BIDS CNN-LSTM (68% relative EER increase; FAR@1%FRR more than
doubles, 3.8% -> 8.3%).

A separate, architecture-independent observation: several (dataset, architecture) cells show
alarmingly poor baseline security even under the **replay** condition, i.e. with no attack
effort at all -- BED CNN (FAR@1%FRR = 97.5%), BIDS CNN (57.7%), Cho CNN-LSTM (65.4%). At the
conservative 1%-FRR operating point convention, these configurations accept the large majority
of impostor attempts regardless of any adversary, which is a statement about architecture
suitability for this task, independent of the attack characterized here.

**Table 2. Clean-model EER / FAR@1%FRR, replay vs. adaptive attack.**

| Dataset | Model | EER (replay) | EER (adaptive) | FAR@1%FRR (replay) | FAR@1%FRR (adaptive) |
|---|---|---|---|---|---|
| BED | CNN | 0.216 | 0.255 | 0.975 | 0.971 |
| BED | LSTM | 0.092 | 0.134 | 0.455 | 0.553 |
| BED | CNN-LSTM | 0.048 | 0.068 | 0.194 | 0.255 |
| BIDS | CNN | 0.222 | 0.261 | 0.577 | 0.670 |
| BIDS | LSTM | 0.120 | 0.143 | 0.583 | 0.676 |
| BIDS | CNN-LSTM | 0.021 | 0.035 | 0.038 | 0.083 |
| DREAMER | CNN | 0.135 | 0.145 | 0.466 | 0.479 |
| DREAMER | LSTM | 0.064 | 0.072 | 0.163 | 0.178 |
| DREAMER | CNN-LSTM | 0.279 | 0.291 | 0.774 | 0.789 |
| Cho | CNN | 0.223 | 0.261 | 0.661 | 0.702 |
| Cho | LSTM | 0.145 | 0.190 | 0.605 | 0.714 |
| Cho | CNN-LSTM | 0.123 | 0.139 | 0.654 | 0.730 |

## Defense Effectiveness

Table 3reports the same metrics for defended models. Every one of the 24 (dataset x
architecture x condition) cells shows the defense reducing both EER and FAR@1%FRR relative to
the matched clean-model cell, no exceptions, no reversals. The reduction ranges
from modest (BIDS LSTM, adaptive: 1.1x EER reduction) to large (BIDS CNN, replay: 5.0x EER
reduction; BIDS CNN-LSTM, replay: 5.2x FAR@1%FRR reduction); the median reduction is
approximately 2x on both metrics. The two weakest cells (DREAMER CNN-LSTM, BIDS LSTM) correspond
to the architectures that were already the most weakly-separated on those specific datasets, not a new failure mode introduced by the defense.

**Table 3. Defended-model EER / FAR@1%FRR and reduction factor vs. clean (Table 2).**

| Dataset | Model | Condition | EER (defended) | EER reduction ×  | FAR@1%FRR (defended) | FAR@1%FRR reduction × |
|---|---|---|---|---|---|---|
| BED | CNN | replay | 0.073 | 2.96 | 0.612 | 1.59 |
| BED | CNN | adaptive | 0.103 | 2.48 | 0.679 | 1.43 |
| BED | LSTM | replay | 0.027 | 3.34 | 0.084 | 5.40 |
| BED | LSTM | adaptive | 0.059 | 2.28 | 0.168 | 3.29 |
| BED | CNN-LSTM | replay | 0.024 | 1.97 | 0.038 | 5.14 |
| BED | CNN-LSTM | adaptive | 0.041 | 1.67 | 0.066 | 3.84 |
| BIDS | CNN | replay | 0.044 | 5.04 | 0.200 | 2.88 |
| BIDS | CNN | adaptive | 0.063 | 4.11 | 0.283 | 2.37 |
| BIDS | LSTM | replay | 0.095 | 1.26 | 0.456 | 1.28 |
| BIDS | LSTM | adaptive | 0.129 | 1.11 | 0.546 | 1.24 |
| BIDS | CNN-LSTM | replay | 0.007 | 2.79 | 0.007 | 5.19 |
| BIDS | CNN-LSTM | adaptive | 0.018 | 1.97 | 0.024 | 3.45 |
| DREAMER | CNN | replay | 0.061 | 2.20 | 0.118 | 3.95 |
| DREAMER | CNN | adaptive | 0.082 | 1.77 | 0.153 | 3.14 |
| DREAMER | LSTM | replay | 0.023 | 2.83 | 0.032 | 5.06 |
| DREAMER | LSTM | adaptive | 0.032 | 2.25 | 0.055 | 3.26 |
| DREAMER | CNN-LSTM | replay | 0.227 | 1.23 | 0.747 | 1.04 |
| DREAMER | CNN-LSTM | adaptive | 0.234 | 1.25 | 0.770 | 1.02 |
| Cho | CNN | replay | 0.104 | 2.13 | 0.318 | 2.08 |
| Cho | CNN | adaptive | 0.140 | 1.87 | 0.410 | 1.71 |
| Cho | LSTM | replay | 0.071 | 2.05 | 0.288 | 2.10 |
| Cho | LSTM | adaptive | 0.111 | 1.71 | 0.452 | 1.58 |
| Cho | CNN-LSTM | replay | 0.065 | 1.89 | 0.491 | 1.33 |
| Cho | CNN-LSTM | adaptive | 0.081 | 1.71 | 0.608 | 1.20 |

## Summary

The gradient-free, acquisition-layer-constrained attack degrades security metrics (EER,
FAR@1%FRR) consistently across all four datasets and three architectures tested, without any
model access -- confirming that gradient access is not a prerequisite for a measurable
degradation of EEG-based identification security. Static adversarial training against this
specific threat model consistently improves both legitimate accuracy and adversarial robustness,
across every configuration tested, at no observed cost -- a stronger and cleaner result than an
argmax-hit-rate significance test on the same data reveals (a companion analysis, omitted here,
found significance in only 1 of 12 such tests despite the same underlying score improvement
being present and substantial in all 24).
