"""Adaptive per-target impersonation attack: gradient-free hill-climb over attack_fs and per-channel gain."""

import os
import random
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from config import (
    SEED, N_CHANNELS, FS_BOUNDS, GAIN_BOUNDS, DATASET_GAIN_BOUNDS, FS_STEP, GAIN_STEP,
    DEFAULT_ITERATIONS, DEFAULT_SURROGATE_POOL_SIZE, DEFAULT_HOLDOUT_POOL_SIZE, DEFAULT_N_SEEDS,
    N_BOOTSTRAP, MAX_TIME, DATASET_UNITS,
)
from impersonation_fs_attack import (
    _make_raw_loader, split_unit_blocks, resample_eeg, _filter_and_window,
    load_split_windows, train_victim_model_from_splits, predict_subject_labels,
)


def _window_block_adaptive(
    eeg_block: np.ndarray, orig_fs: float, attack_fs: float, victim_fs: float, gains: np.ndarray,
) -> np.ndarray:
    if eeg_block.shape[0] < 10:
        return np.empty((0,))
    captured = resample_eeg(eeg_block, orig_fs, attack_fs)
    delivered = resample_eeg(captured, attack_fs, victim_fs)
    delivered = delivered * gains[np.newaxis, :]
    return _filter_and_window(delivered, victim_fs)


def _params_to_fs_gains(params: np.ndarray) -> Tuple[float, np.ndarray]:
    return float(params[0]), params[1:]


def _clip_params(params: np.ndarray, gain_bounds: Tuple[float, float] = GAIN_BOUNDS) -> np.ndarray:
    params = params.copy()
    params[0] = np.clip(params[0], *FS_BOUNDS)
    params[1:] = np.clip(params[1:], *gain_bounds)
    return params


def _identity_params(victim_fs: float, n_channels: int = N_CHANNELS) -> np.ndarray:
    return np.concatenate([[victim_fs], np.ones(n_channels)])


def _propose(params: np.ndarray, rng: np.random.RandomState, gain_bounds: Tuple[float, float] = GAIN_BOUNDS) -> np.ndarray:
    step = np.empty_like(params)
    step[0] = rng.normal(0, FS_STEP)
    step[1:] = rng.normal(0, GAIN_STEP, size=params.shape[0] - 1)
    return _clip_params(params + step, gain_bounds)


def _random_draw(victim_fs: float, seed: int, n_channels: int = N_CHANNELS, gain_bounds: Tuple[float, float] = GAIN_BOUNDS) -> np.ndarray:
    # control: same proposal step as hill-climb's first move, never scored
    rng = np.random.RandomState(seed)
    return _propose(_identity_params(victim_fs, n_channels), rng, gain_bounds)


def _score_params(
    raw_loader, target: int, surrogates: List[int], unit, params: np.ndarray,
    victim_models: Dict[str, tuple], victim_fs: float, max_time: float,
) -> float:
    fs, gains = _params_to_fs_gains(params)
    per_model_probs = []
    for impostor in surrogates:
        blocks = split_unit_blocks(raw_loader, impostor, unit, max_time=max_time)
        if blocks is None:
            continue
        chunk, orig_fs = blocks['search']
        X = _window_block_adaptive(chunk, orig_fs, fs, victim_fs, gains)
        if X.size == 0:
            continue
        n_ch = X.shape[2]
        for model_type, (model, scaler, le) in victim_models.items():
            Xs = scaler.transform(X.reshape(-1, n_ch)).reshape(X.shape)
            probs = model.predict(Xs, verbose=0)
            target_idx = le.transform([target])[0]
            per_model_probs.append(float(np.mean(probs[:, target_idx])))
    return float(np.mean(per_model_probs)) if per_model_probs else 0.0


def hill_climb_attack(
    raw_loader, target: int, surrogates: List[int], unit, victim_models: Dict[str, tuple],
    victim_fs: float, iterations: int, seed: int, max_time: float = MAX_TIME,
    gain_bounds: Tuple[float, float] = GAIN_BOUNDS,
) -> np.ndarray:
    rng = np.random.RandomState(seed)
    best_params = _identity_params(victim_fs)
    best_score = _score_params(raw_loader, target, surrogates, unit, best_params, victim_models, victim_fs, max_time)
    for _ in range(iterations):
        candidate = _propose(best_params, rng, gain_bounds)
        score = _score_params(raw_loader, target, surrogates, unit, candidate, victim_models, victim_fs, max_time)
        if score > best_score:
            best_params, best_score = candidate, score
    return best_params


def _evaluate_params_on_holdout(
    raw_loader, target: int, holdout_impostors: List[int], unit, victim_models: Dict[str, tuple],
    victim_fs: float, params: np.ndarray, condition: str, seed, max_time: float,
) -> List[dict]:
    fs, gains = _params_to_fs_gains(params)
    rows = []
    for impostor in holdout_impostors:
        blocks = split_unit_blocks(raw_loader, impostor, unit, max_time=max_time)
        if blocks is None:
            continue
        chunk, orig_fs = blocks['holdout']
        X = _window_block_adaptive(chunk, orig_fs, fs, victim_fs, gains)
        if X.size == 0:
            continue
        for model_type, (model, scaler, le) in victim_models.items():
            preds = predict_subject_labels(model, scaler, le, X)
            rows.append({
                'condition': condition, 'seed': seed, 'target': target, 'impostor': impostor, 'model': model_type,
                'impersonation_success': float(np.mean(preds == target)), 'n_windows': len(preds),
            })
    return rows


def _split_impostors(
    target: int, subjects: List[int], surrogate_pool_size: int, holdout_pool_size: int, seed: int,
) -> Tuple[List[int], List[int]]:
    # disjoint surrogate/holdout identity split, both capped so cost stays flat as N grows
    others = [s for s in subjects if s != target]
    rng = random.Random(seed + target)
    rng.shuffle(others)
    k = min(surrogate_pool_size, len(others) // 2)
    surrogates, rest = others[:k], others[k:]
    return surrogates, rest[:holdout_pool_size]


def _bootstrap_ci_mean_diff(a: np.ndarray, b: np.ndarray, n_boot: int = N_BOOTSTRAP, seed: int = SEED) -> Tuple[float, float, float]:
    rng = np.random.RandomState(seed)
    diff = a - b
    n = len(diff)
    boot_means = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.randint(0, n, size=n)
        boot_means[i] = diff[idx].mean()
    return float(diff.mean()), float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))


def compute_paired_stats(eval_df: pd.DataFrame) -> pd.DataFrame:
    per_target = (
        eval_df.groupby(['model', 'condition', 'target'])['impersonation_success']
        .mean()
        .reset_index()
    )
    rows = []
    for model in per_target['model'].unique():
        wide = per_target[per_target['model'] == model].pivot(index='target', columns='condition', values='impersonation_success')
        for cond_a, cond_b in [('adaptive_attack', 'random_params'), ('random_params', 'replay_baseline'), ('adaptive_attack', 'replay_baseline')]:
            if cond_a not in wide.columns or cond_b not in wide.columns:
                continue
            paired = wide[[cond_a, cond_b]].dropna()
            if len(paired) < 2:
                continue
            a, b = paired[cond_a].values, paired[cond_b].values
            mean_diff, ci_lo, ci_hi = _bootstrap_ci_mean_diff(a, b)
            try:
                stat, p = wilcoxon(a, b)
            except ValueError:
                stat, p = np.nan, np.nan
            rows.append({
                'model': model, 'comparison': f'{cond_a} - {cond_b}', 'n_targets': len(paired),
                'mean_a': float(a.mean()), 'mean_b': float(b.mean()), 'mean_diff': mean_diff,
                'ci95_lo': ci_lo, 'ci95_hi': ci_hi, 'wilcoxon_p': float(p) if p == p else np.nan,
            })
    return pd.DataFrame(rows)


def run_adaptive_experiment(
    dataset: str,
    data_root: str = '',
    subjects: List[int] = (),
    task: str = None,
    victim_fs: float = 128.0,
    model_types: Tuple[str, ...] = ('CNN', 'LSTM', 'CNN-LSTM'),
    iterations: int = DEFAULT_ITERATIONS,
    n_seeds: int = DEFAULT_N_SEEDS,
    surrogate_pool_size: int = DEFAULT_SURROGATE_POOL_SIZE,
    holdout_pool_size: int = DEFAULT_HOLDOUT_POOL_SIZE,
    out_dir: str = 'results/impersonation',
    epochs: int = 20,
    max_time: float = MAX_TIME,
    gain_bounds: Tuple[float, float] = None,
    session_idx: int = 0,
):
    dataset = dataset.upper()
    subjects = list(subjects)
    os.makedirs(out_dir, exist_ok=True)
    if gain_bounds is None:
        gain_bounds = DATASET_GAIN_BOUNDS[dataset]

    units = DATASET_UNITS[dataset]
    raw_loader = _make_raw_loader(dataset, data_root, task)
    train_unit = units[session_idx]
    label = task if dataset in ('BED', 'BIDS') else dataset

    print(f"\n=== [{dataset}] Training victim models on {train_unit} "
          f"(fs={victim_fs} Hz, max_time={max_time}s, n_subjects={len(subjects)}) ===")
    splits = load_split_windows(raw_loader, subjects, victim_fs, train_unit, max_time=max_time)
    victim_models = {}
    for model_type in model_types:
        model, scaler, le, test_acc = train_victim_model_from_splits(splits, subjects, model_type, epochs=epochs)
        if model is None:
            print(f"[skip] {model_type}: no data")
            continue
        victim_models[model_type] = (model, scaler, le)
        print(f"[victim] {model_type} held-out ({train_unit} test block) accuracy = {test_acc:.4f}")
    if not victim_models:
        print("No victim models trained, aborting.")
        return None

    print(f"\n=== [{dataset}] Adaptive hill-climb per target "
          f"(in_unit={train_unit}, iterations={iterations}, n_seeds={n_seeds}, "
          f"surrogate_pool<= {surrogate_pool_size}, holdout_pool<= {holdout_pool_size}, "
          f"gain_bounds={gain_bounds}) ===")
    eval_rows = []
    for target in subjects:
        surrogates, holdout_impostors = _split_impostors(target, subjects, surrogate_pool_size, holdout_pool_size, SEED)
        if not surrogates or not holdout_impostors:
            continue

        eval_rows.extend(_evaluate_params_on_holdout(
            raw_loader, target, holdout_impostors, train_unit, victim_models, victim_fs,
            _identity_params(victim_fs), 'replay_baseline', seed=0, max_time=max_time,
        ))

        adaptive_success, random_success = [], []
        for s in range(n_seeds):
            best_params = hill_climb_attack(
                raw_loader, target, surrogates, train_unit, victim_models, victim_fs,
                iterations=iterations, seed=s, max_time=max_time, gain_bounds=gain_bounds,
            )
            rows = _evaluate_params_on_holdout(
                raw_loader, target, holdout_impostors, train_unit, victim_models, victim_fs,
                best_params, 'adaptive_attack', seed=s, max_time=max_time,
            )
            eval_rows.extend(rows)
            adaptive_success.append(np.mean([r['impersonation_success'] for r in rows]) if rows else np.nan)

            random_params = _random_draw(victim_fs, seed=s, gain_bounds=gain_bounds)
            rows = _evaluate_params_on_holdout(
                raw_loader, target, holdout_impostors, train_unit, victim_models, victim_fs,
                random_params, 'random_params', seed=s, max_time=max_time,
            )
            eval_rows.extend(rows)
            random_success.append(np.mean([r['impersonation_success'] for r in rows]) if rows else np.nan)

        print(f"[target={target}] adaptive={np.nanmean(adaptive_success):.4f}±{np.nanstd(adaptive_success):.4f}  "
              f"random={np.nanmean(random_success):.4f}±{np.nanstd(random_success):.4f}  "
              f"(n_seeds={n_seeds}, n_holdout_impostors={len(holdout_impostors)})")

    eval_df = pd.DataFrame(eval_rows)
    eval_df.to_csv(os.path.join(out_dir, f'{dataset}_{label}_adaptive_v2_holdout_raw.csv'), index=False)

    stats_df = compute_paired_stats(eval_df)
    stats_df.to_csv(os.path.join(out_dir, f'{dataset}_{label}_adaptive_v2_stats.csv'), index=False)

    print(f"\n=== [{dataset}] Paired stats across targets (n_seeds={n_seeds} per condition per target) ===")
    with pd.option_context('display.width', 160, 'display.max_columns', None):
        print(stats_df.to_string(index=False))

    return eval_df, stats_df


def run_all_adaptive(
    bed_root: str = 'data/BED',
    dreamer_root: str = 'data/DREAMER',
    bed_subjects: List[int] = tuple(range(1, 22)),
    dreamer_subjects: List[int] = tuple(range(1, 24)),
    bids_subjects: List[int] = tuple(range(1, 61)),
    cho_subjects: List[int] = tuple(range(1, 53)),
    task_bed: str = 'SSVEPC',
    task_bids: str = 'eyesopen',
    iterations: int = DEFAULT_ITERATIONS,
    n_seeds: int = DEFAULT_N_SEEDS,
    epochs: int = 20,
    max_time: float = MAX_TIME,
    out_dir: str = 'results/impersonation',
    datasets: Tuple[str, ...] = ('BED', 'DREAMER', 'BIDS', 'CHO'),
    session_idx: int = 0,
):
    results = {}
    if 'BED' in datasets:
        results['BED'] = run_adaptive_experiment('BED', bed_root, subjects=list(bed_subjects), task=task_bed,
                                                  iterations=iterations, n_seeds=n_seeds, epochs=epochs, max_time=max_time, out_dir=out_dir, session_idx=session_idx)
    if 'DREAMER' in datasets:
        results['DREAMER'] = run_adaptive_experiment('DREAMER', dreamer_root, subjects=list(dreamer_subjects),
                                                      iterations=iterations, n_seeds=n_seeds, epochs=epochs, max_time=max_time, out_dir=out_dir, session_idx=session_idx)
    if 'BIDS' in datasets:
        results['BIDS'] = run_adaptive_experiment('BIDS', subjects=list(bids_subjects), task=task_bids,
                                                   iterations=iterations, n_seeds=n_seeds, epochs=epochs, max_time=max_time, out_dir=out_dir, session_idx=session_idx)
    if 'CHO' in datasets:
        results['CHO'] = run_adaptive_experiment('CHO', subjects=list(cho_subjects),
                                                  iterations=iterations, n_seeds=n_seeds, epochs=epochs, max_time=max_time, out_dir=out_dir, session_idx=session_idx)
    return results


if __name__ == '__main__':
    run_all_adaptive()
