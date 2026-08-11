"""Extends the 12-iteration convergence check to a longer budget, search-trajectory only, no holdout evaluation."""

import os
from typing import List

import numpy as np
import pandas as pd

from config import MAX_TIME, DEFAULT_SURROGATE_POOL_SIZE, DEFAULT_HOLDOUT_POOL_SIZE, SEED, GAIN_BOUNDS, DATASET_GAIN_BOUNDS, DATASET_UNITS
from adaptive_impersonation_attack import _split_impostors
from specificity_convergence_check import hill_climb_attack_traced
from impersonation_fs_attack import _make_raw_loader, load_split_windows, train_victim_model_from_splits


def run_extended_convergence(
    dataset: str = 'BED',
    data_root: str = 'data/BED',
    subjects: List[int] = tuple(range(1, 22)),
    task: str = 'SSVEPC',
    victim_fs: float = 128.0,
    model_types=('CNN', 'LSTM', 'CNN-LSTM'),
    epochs: int = 20,
    max_time: float = MAX_TIME,
    iterations: int = 30,
    surrogate_pool_size: int = DEFAULT_SURROGATE_POOL_SIZE,
    holdout_pool_size: int = DEFAULT_HOLDOUT_POOL_SIZE,
    out_dir: str = 'results/impersonation',
    gain_bounds: List[float] = None,
    session_idx: int = 0,
):
    subjects = list(subjects)
    os.makedirs(out_dir, exist_ok=True)
    if gain_bounds is None:
        gain_bounds = DATASET_GAIN_BOUNDS[dataset.upper()]
    raw_loader = _make_raw_loader(dataset, data_root, task)
    unit = DATASET_UNITS[dataset][session_idx]

    print(f"\n=== [{dataset}] Training CLEAN models for extended convergence check ===", flush=True)
    splits = load_split_windows(raw_loader, subjects, victim_fs, unit, max_time=max_time)
    victim_models = {}
    for mt in model_types:
        model, scaler, le, test_acc = train_victim_model_from_splits(splits, subjects, mt, epochs=epochs)
        victim_models[mt] = (model, scaler, le)
        print(f"[clean] {mt} legit test accuracy = {test_acc:.4f}", flush=True)

    print(f"\n=== [{dataset}] Hill-climb search, iterations={iterations}, gain_bounds={gain_bounds} ===", flush=True)
    rows = []
    for target in subjects:
        surrogates, _ = _split_impostors(target, subjects, surrogate_pool_size, holdout_pool_size, SEED)
        _, trajectory = hill_climb_attack_traced(
            raw_loader, target, surrogates, unit, victim_models, victim_fs,
            iterations=iterations, seed=0, max_time=max_time, gain_bounds=gain_bounds,
        )
        for it, score in enumerate(trajectory):
            rows.append({'target': target, 'iteration': it, 'best_score_so_far': score})
        print(f"[conv] target={target} final={trajectory[-1]:.4f} (12-iter was {trajectory[12] if len(trajectory) > 12 else 'n/a'})", flush=True)

    conv_df = pd.DataFrame(rows)
    conv_df.to_csv(os.path.join(out_dir, f'{dataset}_{task}_convergence_extended.csv'), index=False)

    summary = conv_df.groupby('iteration')['best_score_so_far'].mean()
    print(f"\n=== [{dataset}] Mean best-score-so-far by iteration (0-{iterations}) ===", flush=True)
    print(summary.to_string(), flush=True)

    # report % of final gain achieved by iteration 12
    start = summary.iloc[0]
    final = summary.iloc[-1]
    at_12 = summary.iloc[12] if len(summary) > 12 else final
    total_gain = final - start
    gain_at_12 = at_12 - start
    pct_at_12 = 100.0 * gain_at_12 / total_gain if total_gain > 0 else float('nan')
    print(f"\n[conv] gain at iteration 12: {pct_at_12:.1f}% of total gain achieved by iteration {iterations}", flush=True)

    print('\n=== CONVERGENCE_EXTENDED_COMPLETE ===', flush=True)
    return conv_df


if __name__ == '__main__':
    run_extended_convergence()
