"""Classical GNB baseline on AR + band-power features, adapted from n400_wireless_auth."""

import os
import sys
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.signal import welch
from sklearn.naive_bayes import GaussianNB

sys.path.insert(0, '/Users/a1234/n400_wireless_auth')

from config import MAX_TIME, SEED, DEFAULT_SURROGATE_POOL_SIZE, DEFAULT_HOLDOUT_POOL_SIZE, FS_BOUNDS, GAIN_BOUNDS, DATASET_GAIN_BOUNDS, FS_STEP, GAIN_STEP, AR_ORDER, BANDS, N_SEGMENTS, SEGMENT_MS, DATASET_UNITS, DEFAULT_ITERATIONS
from adaptive_impersonation_attack import (
    _identity_params, _params_to_fs_gains, _split_impostors, _window_block_adaptive,
)
from impersonation_fs_attack import (
    _make_raw_loader, split_unit_blocks,
    load_split_windows,
)
from far_frr_eer_analysis import compute_far_frr_eer, bootstrap_eer_ci

ITERATIONS = DEFAULT_ITERATIONS


def _autocorr(x: np.ndarray, max_lag: int) -> np.ndarray:
    x = x - np.mean(x)
    n = len(x)
    result = np.correlate(x, x, mode="full")
    mid = len(result) // 2
    r = result[mid:mid + max_lag + 1]
    return r / n


def yule_walker_ar(x: np.ndarray, order: int) -> np.ndarray:
    r = _autocorr(x, order)
    if r[0] <= 0:
        return np.zeros(order)
    a = np.zeros(order + 1)
    a[0] = 1.0
    e = r[0]
    for k in range(1, order + 1):
        acc = r[k] + np.sum(a[1:k] * r[k - 1:0:-1])
        reflect = -acc / e
        a_prev = a.copy()
        a[k] = reflect
        for i in range(1, k):
            a[i] = a_prev[i] + reflect * a_prev[k - i]
        e = e * (1 - reflect ** 2)
        if e <= 1e-12:
            e = 1e-12
    return a[1:]


def _band_power(segment: np.ndarray, fs: float, low: float, high: float) -> float:
    if len(segment) < 4:
        return 0.0
    freqs, psd = welch(segment, fs=fs, nperseg=len(segment))
    mask = (freqs >= low) & (freqs <= high)
    if not np.any(mask):
        idx = int(np.argmin(np.abs(freqs - (low + high) / 2)))
        return float(psd[idx])
    return float(np.mean(psd[mask]))


def extract_channel_features(signal: np.ndarray, fs: float) -> np.ndarray:
    feats = list(yule_walker_ar(signal, AR_ORDER))
    total_power = np.var(signal)
    norm = total_power if total_power > 0 else 1.0
    seg_len = max(int(SEGMENT_MS / 1000 * fs), 1)
    for s in range(N_SEGMENTS):
        segment = signal[s * seg_len:(s + 1) * seg_len]
        for lo, hi in BANDS.values():
            feats.append(_band_power(segment, fs, lo, hi) / norm)
    for lo, hi in BANDS.values():
        feats.append(_band_power(signal, fs, lo, hi) / norm)
    return np.array(feats)


def extract_window_features(window: np.ndarray, fs: float) -> np.ndarray:
    return np.concatenate([extract_channel_features(window[:, ch], fs) for ch in range(window.shape[1])])


def extract_batch_features(X: np.ndarray, fs: float) -> np.ndarray:
    return np.array([extract_window_features(w, fs) for w in X]) if X.size else np.empty((0, 0))


def fit_gnb(genuine_feats: np.ndarray, background_feats: np.ndarray) -> GaussianNB:
    X = np.vstack([genuine_feats, background_feats])
    y = np.concatenate([np.ones(len(genuine_feats)), np.zeros(len(background_feats))])
    model = GaussianNB()
    model.fit(X, y)
    return model


def gnb_score(model: GaussianNB, feats: np.ndarray) -> np.ndarray:
    if feats.size == 0:
        return np.empty((0,))
    return model.predict_proba(feats)[:, 1]


def hill_climb_gnb(
    raw_loader, target: int, surrogates: List[int], unit, gnb_model: GaussianNB, victim_fs: float,
    iterations: int, seed: int, max_time: float, gain_bounds: Tuple[float, float] = GAIN_BOUNDS,
) -> np.ndarray:
    rng = np.random.RandomState(seed)

    def score_params(params):
        fs, gains = _params_to_fs_gains(params)
        scores = []
        for s in surrogates:
            blocks = split_unit_blocks(raw_loader, s, unit, max_time=max_time)
            if blocks is None:
                continue
            chunk, orig_fs = blocks['search']
            X = _window_block_adaptive(chunk, orig_fs, fs, victim_fs, gains)
            if X.size == 0:
                continue
            feats = extract_batch_features(X, victim_fs)
            scores.extend(gnb_score(gnb_model, feats).tolist())
        return float(np.mean(scores)) if scores else 0.0

    best_params = _identity_params(victim_fs)
    best_score = score_params(best_params)
    for _ in range(iterations):
        step = np.empty_like(best_params)
        step[0] = rng.normal(0, FS_STEP)
        step[1:] = rng.normal(0, GAIN_STEP, size=best_params.shape[0] - 1)
        candidate = best_params + step
        candidate[0] = np.clip(candidate[0], *FS_BOUNDS)
        candidate[1:] = np.clip(candidate[1:], *gain_bounds)
        score = score_params(candidate)
        if score > best_score:
            best_params, best_score = candidate, score
    return best_params


def run_gnb_baseline(
    dataset: str = 'BED',
    data_root: str = 'data/BED',
    subjects: List[int] = tuple(range(1, 22)),
    task: str = 'SSVEPC',
    victim_fs: float = 128.0,
    max_time: float = MAX_TIME,
    iterations: int = ITERATIONS,
    surrogate_pool_size: int = DEFAULT_SURROGATE_POOL_SIZE,
    holdout_pool_size: int = DEFAULT_HOLDOUT_POOL_SIZE,
    out_dir: str = 'results/impersonation',
    gain_bounds: Tuple[float, float] = None,
    session_idx: int = 0,
):
    subjects = list(subjects)
    os.makedirs(out_dir, exist_ok=True)
    if gain_bounds is None:
        gain_bounds = DATASET_GAIN_BOUNDS[dataset.upper()]
    raw_loader = _make_raw_loader(dataset, data_root, task)
    unit = DATASET_UNITS[dataset][session_idx]
    label = task if dataset in ('BED', 'BIDS') else dataset

    print(f"\n=== [{dataset}] GNB: loading train/test blocks and extracting features ===", flush=True)
    splits = load_split_windows(raw_loader, subjects, victim_fs, unit, max_time=max_time)
    X_train, y_train = splits['train']
    X_test, y_test = splits['test']
    feats_train = extract_batch_features(X_train, victim_fs)
    feats_test = extract_batch_features(X_test, victim_fs)
    print(f"[gnb] train features: {feats_train.shape}, test features: {feats_test.shape}", flush=True)

    print(f"\n=== [{dataset}] GNB: fitting per-target genuine-vs-background models ===", flush=True)
    gnb_models: Dict[int, GaussianNB] = {}
    for target in subjects:
        genuine_mask = y_train == target
        background_mask = ~genuine_mask
        gnb_models[target] = fit_gnb(feats_train[genuine_mask], feats_train[background_mask])
    print(f"[gnb] fit {len(gnb_models)} per-target models", flush=True)

    genuine_scores: Dict[int, np.ndarray] = {}
    for target in subjects:
        mask = y_test == target
        genuine_scores[target] = gnb_score(gnb_models[target], feats_test[mask])

    print(f"\n=== [{dataset}] GNB: per-target adaptive attack search + scoring (gain_bounds={gain_bounds}) ===", flush=True)
    replay_impostor_scores, adaptive_impostor_scores = [], []
    for target in subjects:
        surrogates, holdout_impostors = _split_impostors(target, subjects, surrogate_pool_size, holdout_pool_size, SEED)
        best_params = hill_climb_gnb(
            raw_loader, target, surrogates, unit, gnb_models[target], victim_fs,
            iterations=iterations, seed=0, max_time=max_time, gain_bounds=gain_bounds,
        )
        fs_adapt, gains_adapt = _params_to_fs_gains(best_params)
        fs_replay, gains_replay = _params_to_fs_gains(_identity_params(victim_fs))
        for impostor in holdout_impostors:
            blocks = split_unit_blocks(raw_loader, impostor, unit, max_time=max_time)
            if blocks is None:
                continue
            chunk, orig_fs = blocks['holdout']
            X_replay = _window_block_adaptive(chunk, orig_fs, fs_replay, victim_fs, gains_replay)
            X_adapt = _window_block_adaptive(chunk, orig_fs, fs_adapt, victim_fs, gains_adapt)
            replay_impostor_scores.extend(gnb_score(gnb_models[target], extract_batch_features(X_replay, victim_fs)).tolist())
            adaptive_impostor_scores.extend(gnb_score(gnb_models[target], extract_batch_features(X_adapt, victim_fs)).tolist())
        print(f"[gnb] target={target} done", flush=True)

    all_genuine = np.concatenate(list(genuine_scores.values())) if genuine_scores else np.empty((0,))
    replay_impostor_scores = np.array(replay_impostor_scores)
    adaptive_impostor_scores = np.array(adaptive_impostor_scores)

    rows = []
    for cond_label, impostor_scores in (('replay', replay_impostor_scores), ('adaptive', adaptive_impostor_scores)):
        eer, far_at_1pct, det_df = compute_far_frr_eer(all_genuine, impostor_scores)
        det_df.to_csv(os.path.join(out_dir, f'{dataset}_{label}_gnb_{cond_label}_det_curve.csv'), index=False)
        rows.append({'model': 'GNB', 'condition': cond_label, 'eer': eer, 'far_at_1pct_frr': far_at_1pct,
                     'n_genuine': len(all_genuine), 'n_impostor': len(impostor_scores)})
        print(f"[gnb] {cond_label}: EER={eer:.4f} FAR@1%FRR={far_at_1pct:.4f}", flush=True)

    np.savez(
        os.path.join(out_dir, f'{dataset}_{label}_gnb_raw_scores.npz'),
        genuine=all_genuine, replay=replay_impostor_scores, adaptive=adaptive_impostor_scores,
    )
    ci = bootstrap_eer_ci(all_genuine, replay_impostor_scores, adaptive_impostor_scores)
    rows.append({'model': 'GNB', 'condition': 'bootstrap_ci', **ci})
    sig = 'SIGNIFICANT' if ci['diff_significant'] else 'not distinguishable from 0'
    print(f"[gnb] bootstrap: diff={ci['diff_mean']:.4f} 95% CI=[{ci['diff_ci_lo']:.4f}, {ci['diff_ci_hi']:.4f}] -> {sig}", flush=True)

    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(out_dir, f'{dataset}_{label}_gnb_far_frr_eer_summary.csv'), index=False)
    print(f"\n=== [{dataset}] GNB summary ===", flush=True)
    print(summary.to_string(index=False), flush=True)
    print('\n=== GNB_BASELINE_COMPLETE ===', flush=True)
    return summary


def run_all_gnb_baseline(
    bed_root: str = 'data/BED',
    dreamer_root: str = 'data/DREAMER',
    bed_subjects: List[int] = tuple(range(1, 22)),
    dreamer_subjects: List[int] = tuple(range(1, 24)),
    bids_subjects: List[int] = tuple(range(1, 22)),
    cho_subjects: List[int] = tuple(range(1, 22)),
    task_bed: str = 'SSVEPC',
    task_bids: str = 'eyesopen',
    max_time: float = MAX_TIME,
    iterations: int = ITERATIONS,
    out_dir: str = 'results/impersonation',
    datasets: Tuple[str, ...] = ('BED', 'DREAMER', 'BIDS', 'CHO'),
):
    results = {}
    if 'BED' in datasets:
        results['BED'] = run_gnb_baseline('BED', bed_root, subjects=list(bed_subjects), task=task_bed,
                                           max_time=max_time, iterations=iterations, out_dir=out_dir)
    if 'DREAMER' in datasets:
        results['DREAMER'] = run_gnb_baseline('DREAMER', dreamer_root, subjects=list(dreamer_subjects),
                                               max_time=max_time, iterations=iterations, out_dir=out_dir)
    if 'BIDS' in datasets:
        results['BIDS'] = run_gnb_baseline('BIDS', subjects=list(bids_subjects), task=task_bids,
                                            max_time=max_time, iterations=iterations, out_dir=out_dir)
    if 'CHO' in datasets:
        results['CHO'] = run_gnb_baseline('CHO', subjects=list(cho_subjects),
                                           max_time=max_time, iterations=iterations, out_dir=out_dir)
    print('\n=== GNB_ALL_DATASETS_COMPLETE ===', flush=True)
    return results


if __name__ == '__main__':
    run_gnb_baseline()
