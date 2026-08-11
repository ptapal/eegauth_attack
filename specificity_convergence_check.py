"""Two diagnostics: convergence speed, and cross-target specificity (does a perturbation boost only its tuned-for target, or any target)."""

import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from config import MAX_TIME, DEFAULT_SURROGATE_POOL_SIZE, DEFAULT_HOLDOUT_POOL_SIZE, SEED, GAIN_BOUNDS, DATASET_GAIN_BOUNDS, DATASET_UNITS
from adaptive_impersonation_attack import (
    _identity_params, _propose, _params_to_fs_gains, _score_params, _split_impostors,
    _window_block_adaptive,
)
from impersonation_fs_attack import (
    _make_raw_loader, split_unit_blocks,
    load_split_windows, train_victim_model_from_splits,
)


def hill_climb_attack_traced(
    raw_loader, target: int, surrogates: List[int], unit, victim_models: Dict[str, tuple],
    victim_fs: float, iterations: int, seed: int, max_time: float = MAX_TIME,
    gain_bounds: Tuple[float, float] = GAIN_BOUNDS,
) -> Tuple[np.ndarray, List[float]]:
    rng = np.random.RandomState(seed)
    best_params = _identity_params(victim_fs)
    best_score = _score_params(raw_loader, target, surrogates, unit, best_params, victim_models, victim_fs, max_time)
    trajectory = [best_score]
    for _ in range(iterations):
        candidate = _propose(best_params, rng, gain_bounds)
        score = _score_params(raw_loader, target, surrogates, unit, candidate, victim_models, victim_fs, max_time)
        if score > best_score:
            best_params, best_score = candidate, score
        trajectory.append(best_score)
    return best_params, trajectory


# scores one found (fs, gains) against every candidate target, reusing the same predict() output

def evaluate_cross_target(
    raw_loader, source_target: int, holdout_impostors: List[int], unit,
    victim_models: Dict[str, tuple], victim_fs: float, params: np.ndarray,
    all_targets: List[int], max_time: float = MAX_TIME,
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
        n_ch = X.shape[2]
        for model_type, (model, scaler, le) in victim_models.items():
            Xs = scaler.transform(X.reshape(-1, n_ch)).reshape(X.shape)
            probs = model.predict(Xs, verbose=0)
            for candidate_target in all_targets:
                if candidate_target == impostor:
                    continue
                idx = le.transform([candidate_target])[0]
                rows.append({
                    'source_target': source_target, 'scored_target': candidate_target,
                    'is_on_target': candidate_target == source_target,
                    'impostor': impostor, 'model': model_type,
                    'mean_prob': float(np.mean(probs[:, idx])),
                })
    return rows


def compute_specificity_stats(cross_df: pd.DataFrame) -> pd.DataFrame:
    per_pair = cross_df.groupby(['model', 'source_target', 'is_on_target'])['mean_prob'].mean().reset_index()
    rows = []
    for model in per_pair['model'].unique():
        sub = per_pair[per_pair['model'] == model]
        on = sub[sub['is_on_target']].set_index('source_target')['mean_prob']
        off = sub[~sub['is_on_target']].set_index('source_target')['mean_prob']
        paired = pd.concat([on.rename('on_target'), off.rename('off_target')], axis=1).dropna()
        if len(paired) < 2:
            continue
        a, b = paired['on_target'].values, paired['off_target'].values
        try:
            stat, p = wilcoxon(a, b)
        except ValueError:
            stat, p = np.nan, np.nan
        rows.append({
            'model': model, 'n_targets': len(paired),
            'mean_on_target_prob': float(a.mean()), 'mean_off_target_prob': float(b.mean()),
            'mean_diff': float((a - b).mean()), 'wilcoxon_p': float(p) if p == p else np.nan,
        })
    return pd.DataFrame(rows)


def run_specificity_and_convergence_check(
    dataset: str,
    data_root: str = '',
    subjects: List[int] = (),
    task: str = None,
    victim_fs: float = 128.0,
    model_types: Tuple[str, ...] = ('CNN', 'LSTM', 'CNN-LSTM'),
    iterations: int = 30,
    n_seeds: int = 5,
    surrogate_pool_size: int = DEFAULT_SURROGATE_POOL_SIZE,
    holdout_pool_size: int = DEFAULT_HOLDOUT_POOL_SIZE,
    epochs: int = 20,
    max_time: float = MAX_TIME,
    out_dir: str = 'results/impersonation',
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
          f"(fs={victim_fs} Hz, max_time={max_time}s, n_subjects={len(subjects)}) ===", flush=True)
    splits = load_split_windows(raw_loader, subjects, victim_fs, train_unit, max_time=max_time)
    victim_models = {}
    for model_type in model_types:
        model, scaler, le, test_acc = train_victim_model_from_splits(splits, subjects, model_type, epochs=epochs)
        if model is None:
            print(f"[skip] {model_type}: no data", flush=True)
            continue
        victim_models[model_type] = (model, scaler, le)
        print(f"[victim] {model_type} held-out ({train_unit} test block) accuracy = {test_acc:.4f}", flush=True)
    if not victim_models:
        print("No victim models trained, aborting.", flush=True)
        return None

    print(f"\n=== [{dataset}] Specificity + convergence check "
          f"(in_unit={train_unit}, iterations={iterations}, n_seeds={n_seeds}, n_targets={len(subjects)}, "
          f"gain_bounds={gain_bounds}) ===", flush=True)
    convergence_rows, cross_rows = [], []
    for target in subjects:
        surrogates, holdout_impostors = _split_impostors(target, subjects, surrogate_pool_size, holdout_pool_size, SEED)
        if not surrogates or not holdout_impostors:
            continue

        target_on, target_off = [], []
        for s in range(n_seeds):
            best_params, trajectory = hill_climb_attack_traced(
                raw_loader, target, surrogates, train_unit, victim_models, victim_fs,
                iterations=iterations, seed=s, max_time=max_time, gain_bounds=gain_bounds,
            )
            for it, score in enumerate(trajectory):
                convergence_rows.append({'target': target, 'seed': s, 'iteration': it, 'best_score_so_far': score})

            seed_rows = evaluate_cross_target(
                raw_loader, target, holdout_impostors, train_unit, victim_models, victim_fs,
                best_params, subjects, max_time=max_time,
            )
            for r in seed_rows:
                r['seed'] = s
            cross_rows.extend(seed_rows)
            target_on.extend(r['mean_prob'] for r in seed_rows if r['is_on_target'])
            target_off.extend(r['mean_prob'] for r in seed_rows if not r['is_on_target'])

        print(f"[target={target}] on_target_holdout_prob={np.mean(target_on) if target_on else float('nan'):.4f}  "
              f"off_target_holdout_prob={np.mean(target_off) if target_off else float('nan'):.4f}  "
              f"(n_seeds={n_seeds})", flush=True)

    convergence_df = pd.DataFrame(convergence_rows)
    convergence_df.to_csv(os.path.join(out_dir, f'{dataset}_{label}_convergence.csv'), index=False)

    cross_df = pd.DataFrame(cross_rows)
    cross_df.to_csv(os.path.join(out_dir, f'{dataset}_{label}_cross_target.csv'), index=False)

    spec_stats = compute_specificity_stats(cross_df)
    spec_stats.to_csv(os.path.join(out_dir, f'{dataset}_{label}_specificity_stats.csv'), index=False)

    print(f"\n=== [{dataset}] Convergence: mean best-score-so-far by iteration ===", flush=True)
    conv_summary = convergence_df.groupby('iteration')['best_score_so_far'].mean()
    print(conv_summary.to_string(), flush=True)

    print(f"\n=== [{dataset}] Cross-target specificity (on-target vs. mean off-target, paired by target) ===", flush=True)
    with pd.option_context('display.width', 160, 'display.max_columns', None):
        print(spec_stats.to_string(index=False), flush=True)

    return convergence_df, cross_df, spec_stats


def run_all_specificity_checks(
    bed_root: str = 'data/BED',
    bed_subjects: List[int] = tuple(range(1, 22)),
    bids_subjects: List[int] = tuple(range(1, 22)),
    task_bed: str = 'SSVEPC',
    task_bids: str = 'eyesopen',
    iterations: int = 30,
    n_seeds: int = 5,
    epochs: int = 20,
    max_time: float = MAX_TIME,
    out_dir: str = 'results/impersonation',
):
    results = {}
    results['BED'] = run_specificity_and_convergence_check(
        'BED', bed_root, subjects=list(bed_subjects), task=task_bed,
        iterations=iterations, n_seeds=n_seeds, epochs=epochs, max_time=max_time, out_dir=out_dir,
    )
    results['BIDS'] = run_specificity_and_convergence_check(
        'BIDS', subjects=list(bids_subjects), task=task_bids,
        iterations=iterations, n_seeds=n_seeds, epochs=epochs, max_time=max_time, out_dir=out_dir,
    )
    print('\n=== SPECIFICITY_CONVERGENCE_CHECK COMPLETE ===', flush=True)
    return results


if __name__ == '__main__':
    run_all_specificity_checks()
