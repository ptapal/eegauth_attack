"""Checks whether BIDS/Cho's first-N-by-subject-ID subsampling to 21 subjects happens to be an atypical subset, by comparing against random subsets."""

import os
import random
from typing import List

import numpy as np
import pandas as pd

from config import MAX_TIME, DATASET_UNITS
from impersonation_fs_attack import _make_raw_loader, load_split_windows, train_victim_model_from_splits


def run_subject_shuffle_ablation(
    dataset: str,
    data_root: str,
    full_pool_size: int,
    n_subjects: int = 21,
    n_shuffles: int = 3,
    task: str = None,
    victim_fs: float = 128.0,
    model_types=('CNN', 'LSTM', 'CNN-LSTM'),
    epochs: int = 20,
    max_time: float = MAX_TIME,
    out_dir: str = 'results/impersonation',
    base_seed: int = 1000,
    session_idx: int = 0,
):
    os.makedirs(out_dir, exist_ok=True)
    raw_loader = _make_raw_loader(dataset, data_root, task)
    unit = DATASET_UNITS[dataset][session_idx]
    full_pool = list(range(1, full_pool_size + 1))

    rows = []
    # shuffle 0 is the first-N subset used elsewhere
    subsets = {0: full_pool[:n_subjects]}
    rng = random.Random(base_seed)
    for i in range(1, n_shuffles + 1):
        subsets[i] = rng.sample(full_pool, n_subjects)

    for shuffle_id, subjects in subsets.items():
        print(f"\n=== [{dataset}] shuffle={shuffle_id} subjects={sorted(subjects)[:5]}... (n={len(subjects)}) ===", flush=True)
        splits = load_split_windows(raw_loader, subjects, victim_fs, unit, max_time=max_time)
        for mt in model_types:
            model, scaler, le, test_acc = train_victim_model_from_splits(splits, subjects, mt, epochs=epochs)
            rows.append({'dataset': dataset, 'shuffle': shuffle_id, 'model': mt, 'legit_test_accuracy': test_acc})
            print(f"[shuffle={shuffle_id}] {mt} legit test accuracy = {test_acc:.4f}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, f'{dataset}_subject_shuffle_ablation.csv'), index=False)

    print(f"\n=== [{dataset}] Accuracy by model across shuffles (mean ± std) ===", flush=True)
    summary = df.groupby('model')['legit_test_accuracy'].agg(['mean', 'std', 'min', 'max'])
    print(summary.to_string(), flush=True)
    return df


def run_all_shuffle_ablations(
    n_subjects: int = 21,
    n_shuffles: int = 3,
    epochs: int = 20,
    max_time: float = MAX_TIME,
    out_dir: str = 'results/impersonation',
):
    results = {}
    results['BIDS'] = run_subject_shuffle_ablation(
        'BIDS', data_root='', full_pool_size=60, n_subjects=n_subjects, n_shuffles=n_shuffles,
        task='eyesopen', epochs=epochs, max_time=max_time, out_dir=out_dir,
    )
    results['CHO'] = run_subject_shuffle_ablation(
        'CHO', data_root='', full_pool_size=52, n_subjects=n_subjects, n_shuffles=n_shuffles,
        task='CHO', epochs=epochs, max_time=max_time, out_dir=out_dir,
    )
    print('\n=== SUBJECT_SHUFFLE_ABLATION_COMPLETE ===', flush=True)
    return results


if __name__ == '__main__':
    run_all_shuffle_ablations()
