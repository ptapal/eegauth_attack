"""Static adversarial training defense: gradient-free analogue of Madry et al. 2017."""

import json
import os
import random
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from config import MAX_TIME, SEED, DEFAULT_SURROGATE_POOL_SIZE, DEFAULT_HOLDOUT_POOL_SIZE, GAIN_BOUNDS, DATASET_GAIN_BOUNDS, DATASET_UNITS
from adaptive_impersonation_attack import (
    _identity_params, _propose, _params_to_fs_gains, _random_draw, _split_impostors,
    _window_block_adaptive, hill_climb_attack, _evaluate_params_on_holdout,
    compute_paired_stats,
)
from impersonation_fs_attack import (
    _make_raw_loader, split_unit_blocks,
    load_split_windows, train_victim_model_from_splits,
)


def _score_params_self(
    raw_loader, subj: int, fake_target: int, unit, block_name: str, params: np.ndarray,
    victim_models: Dict[str, tuple], victim_fs: float, max_time: float,
) -> float:
    fs, gains = _params_to_fs_gains(params)
    blocks = split_unit_blocks(raw_loader, subj, unit, max_time=max_time)
    if blocks is None:
        return 0.0
    chunk, orig_fs = blocks[block_name]
    X = _window_block_adaptive(chunk, orig_fs, fs, victim_fs, gains)
    if X.size == 0:
        return 0.0
    n_ch = X.shape[2]
    probs_list = []
    for model_type, (model, scaler, le) in victim_models.items():
        Xs = scaler.transform(X.reshape(-1, n_ch)).reshape(X.shape)
        probs = model.predict(Xs, verbose=0)
        idx = le.transform([fake_target])[0]
        probs_list.append(float(np.mean(probs[:, idx])))
    return float(np.mean(probs_list)) if probs_list else 0.0


def hill_climb_self(
    raw_loader, subj: int, fake_target: int, unit, block_name: str,
    victim_models: Dict[str, tuple], victim_fs: float, iterations: int, seed: int, max_time: float,
    gain_bounds: Tuple[float, float] = GAIN_BOUNDS,
) -> np.ndarray:
    rng = np.random.RandomState(seed)
    best_params = _identity_params(victim_fs)
    best_score = _score_params_self(raw_loader, subj, fake_target, unit, block_name, best_params, victim_models, victim_fs, max_time)
    for _ in range(iterations):
        candidate = _propose(best_params, rng, gain_bounds)
        score = _score_params_self(raw_loader, subj, fake_target, unit, block_name, candidate, victim_models, victim_fs, max_time)
        if score > best_score:
            best_params, best_score = candidate, score
    return best_params


def generate_adversarial_augmentation(
    raw_loader, subjects: List[int], unit, victim_models: Dict[str, tuple], victim_fs: float,
    k_targets: int = 2, iterations: int = 30, seed: int = SEED, max_time: float = MAX_TIME,
    gain_bounds: Tuple[float, float] = GAIN_BOUNDS,
) -> Tuple[np.ndarray, np.ndarray]:
    aug_X, aug_y = [], []
    rng = random.Random(seed)
    for s in subjects:
        others = [t for t in subjects if t != s]
        fake_targets = rng.sample(others, min(k_targets, len(others)))
        for j, ft in enumerate(fake_targets):
            best_params = hill_climb_self(
                raw_loader, s, ft, unit, 'train', victim_models, victim_fs,
                iterations=iterations, seed=seed * 1000 + s * 10 + j, max_time=max_time, gain_bounds=gain_bounds,
            )
            fs, gains = _params_to_fs_gains(best_params)
            blocks = split_unit_blocks(raw_loader, s, unit, max_time=max_time)
            if blocks is None:
                continue
            chunk, orig_fs = blocks['train']
            X = _window_block_adaptive(chunk, orig_fs, fs, victim_fs, gains)
            if X.size == 0:
                continue
            aug_X.append(X)
            aug_y.append(np.full(X.shape[0], s, dtype=int))
        print(f"[augment] subject={s} done ({len(fake_targets)} fake targets)", flush=True)
    if not aug_X:
        return np.empty((0,)), np.empty((0,))
    return np.concatenate(aug_X, axis=0), np.concatenate(aug_y, axis=0)


def build_augmented_splits(
    clean_splits: Dict[str, Tuple[np.ndarray, np.ndarray]], aug_X: np.ndarray, aug_y: np.ndarray,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    # only train gets augmented, val/test stay clean for a fair comparison
    X_train, y_train = clean_splits['train']
    if aug_X.size > 0:
        X_train = np.concatenate([X_train, aug_X], axis=0)
        y_train = np.concatenate([y_train, aug_y], axis=0)
    return {'train': (X_train, y_train), 'val': clean_splits['val'], 'test': clean_splits['test']}


def attack_and_evaluate(
    raw_loader, subjects: List[int], unit, victim_models: Dict[str, tuple], victim_fs: float,
    n_seeds: int, iterations: int, surrogate_pool_size: int, holdout_pool_size: int, max_time: float,
    gain_bounds: Tuple[float, float] = GAIN_BOUNDS,
) -> pd.DataFrame:
    eval_rows = []
    for target in subjects:
        surrogates, holdout_impostors = _split_impostors(target, subjects, surrogate_pool_size, holdout_pool_size, SEED)
        if not surrogates or not holdout_impostors:
            continue
        eval_rows.extend(_evaluate_params_on_holdout(
            raw_loader, target, holdout_impostors, unit, victim_models, victim_fs,
            _identity_params(victim_fs), 'replay_baseline', seed=0, max_time=max_time,
        ))
        for s in range(n_seeds):
            best_params = hill_climb_attack(
                raw_loader, target, surrogates, unit, victim_models, victim_fs,
                iterations=iterations, seed=s, max_time=max_time, gain_bounds=gain_bounds,
            )
            eval_rows.extend(_evaluate_params_on_holdout(
                raw_loader, target, holdout_impostors, unit, victim_models, victim_fs,
                best_params, 'adaptive_attack', seed=s, max_time=max_time,
            ))
            random_params = _random_draw(victim_fs, seed=s, gain_bounds=gain_bounds)
            eval_rows.extend(_evaluate_params_on_holdout(
                raw_loader, target, holdout_impostors, unit, victim_models, victim_fs,
                random_params, 'random_params', seed=s, max_time=max_time,
            ))
        print(f"[attack] target={target} done", flush=True)
    return pd.DataFrame(eval_rows)


def compute_defense_effect(combined_df: pd.DataFrame) -> pd.DataFrame:
    sub = combined_df[combined_df['condition'] == 'adaptive_attack']
    per_target = sub.groupby(['model', 'training', 'target'])['impersonation_success'].mean().reset_index()
    rows = []
    for model in per_target['model'].unique():
        wide = per_target[per_target['model'] == model].pivot(index='target', columns='training', values='impersonation_success')
        if 'clean' not in wide.columns or 'defended' not in wide.columns:
            continue
        paired = wide[['clean', 'defended']].dropna()
        if len(paired) < 2:
            continue
        a, b = paired['clean'].values, paired['defended'].values
        try:
            stat, p = wilcoxon(a, b)
        except ValueError:
            stat, p = np.nan, np.nan
        rows.append({
            'model': model, 'n_targets': len(paired),
            'mean_clean_attack_success': float(a.mean()), 'mean_defended_attack_success': float(b.mean()),
            'reduction': float(a.mean() - b.mean()), 'wilcoxon_p': float(p) if p == p else np.nan,
        })
    return pd.DataFrame(rows)


def run_defense_experiment(
    dataset: str = 'BED',
    data_root: str = 'data/BED',
    subjects: List[int] = tuple(range(1, 22)),
    task: str = 'SSVEPC',
    victim_fs: float = 128.0,
    model_types: Tuple[str, ...] = ('CNN', 'LSTM', 'CNN-LSTM'),
    epochs: int = 20,
    max_time: float = MAX_TIME,
    k_targets: int = 2,
    aug_iterations: int = 30,
    attack_iterations: int = 30,
    attack_n_seeds: int = 3,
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
    train_unit = DATASET_UNITS[dataset][session_idx]

    legit_rows = []

    print(f"\n=== [{dataset}] Training CLEAN baseline models on {train_unit} ===", flush=True)
    clean_splits = load_split_windows(raw_loader, subjects, victim_fs, train_unit, max_time=max_time)
    clean_models = {}
    for mt in model_types:
        model, scaler, le, test_acc = train_victim_model_from_splits(clean_splits, subjects, mt, epochs=epochs)
        clean_models[mt] = (model, scaler, le)
        legit_rows.append({'training': 'clean', 'model': mt, 'legit_test_accuracy': test_acc})
        print(f"[clean] {mt} legit test accuracy = {test_acc:.4f}", flush=True)

    print(f"\n=== [{dataset}] Generating adversarial training augmentation "
          f"(k_targets={k_targets}, iterations={aug_iterations}, gain_bounds={gain_bounds}) ===", flush=True)
    aug_X, aug_y = generate_adversarial_augmentation(
        raw_loader, subjects, train_unit, clean_models, victim_fs,
        k_targets=k_targets, iterations=aug_iterations, max_time=max_time, gain_bounds=gain_bounds,
    )
    print(f"[augment] generated {aug_X.shape[0]} adversarial training windows", flush=True)

    print(f"\n=== [{dataset}] Training DEFENDED models (clean + adversarial augmentation) ===", flush=True)
    aug_splits = build_augmented_splits(clean_splits, aug_X, aug_y)
    defended_models = {}
    for mt in model_types:
        model, scaler, le, test_acc = train_victim_model_from_splits(aug_splits, subjects, mt, epochs=epochs)
        defended_models[mt] = (model, scaler, le)
        legit_rows.append({'training': 'defended', 'model': mt, 'legit_test_accuracy': test_acc})
        print(f"[defended] {mt} legit test accuracy = {test_acc:.4f}", flush=True)

    legit_df = pd.DataFrame(legit_rows)
    legit_df.to_csv(os.path.join(out_dir, f'{dataset}_{task}_defense_legit_accuracy.csv'), index=False)

    print(f"\n=== [{dataset}] Attacking CLEAN models (n_seeds={attack_n_seeds}) ===", flush=True)
    clean_eval = attack_and_evaluate(
        raw_loader, subjects, train_unit, clean_models, victim_fs,
        attack_n_seeds, attack_iterations, surrogate_pool_size, holdout_pool_size, max_time, gain_bounds=gain_bounds,
    )
    clean_eval['training'] = 'clean'

    print(f"\n=== [{dataset}] Attacking DEFENDED models (n_seeds={attack_n_seeds}) ===", flush=True)
    defended_eval = attack_and_evaluate(
        raw_loader, subjects, train_unit, defended_models, victim_fs,
        attack_n_seeds, attack_iterations, surrogate_pool_size, holdout_pool_size, max_time, gain_bounds=gain_bounds,
    )
    defended_eval['training'] = 'defended'

    combined = pd.concat([clean_eval, defended_eval], ignore_index=True)
    combined.to_csv(os.path.join(out_dir, f'{dataset}_{task}_defense_holdout_raw.csv'), index=False)

    print(f"\n=== [{dataset}] Paired stats, CLEAN models ===", flush=True)
    stats_clean = compute_paired_stats(clean_eval)
    stats_clean.to_csv(os.path.join(out_dir, f'{dataset}_{task}_defense_stats_clean.csv'), index=False)
    with pd.option_context('display.width', 160, 'display.max_columns', None):
        print(stats_clean.to_string(index=False), flush=True)

    print(f"\n=== [{dataset}] Paired stats, DEFENDED models ===", flush=True)
    stats_defended = compute_paired_stats(defended_eval)
    stats_defended.to_csv(os.path.join(out_dir, f'{dataset}_{task}_defense_stats_defended.csv'), index=False)
    with pd.option_context('display.width', 160, 'display.max_columns', None):
        print(stats_defended.to_string(index=False), flush=True)

    print(f"\n=== [{dataset}] DEFENSE EFFECT: adaptive_attack success, clean vs. defended training ===", flush=True)
    defense_effect = compute_defense_effect(combined)
    defense_effect.to_csv(os.path.join(out_dir, f'{dataset}_{task}_defense_effect.csv'), index=False)
    with pd.option_context('display.width', 160, 'display.max_columns', None):
        print(defense_effect.to_string(index=False), flush=True)

    summary = {
        'dataset': dataset, 'task': task, 'n_subjects': len(subjects),
        'attack_n_seeds': attack_n_seeds, 'attack_iterations': attack_iterations,
        'k_targets': k_targets, 'aug_iterations': aug_iterations, 'gain_bounds': list(gain_bounds),
        'n_adversarial_training_windows': int(aug_X.shape[0]),
        'legit_accuracy': legit_df.set_index(['training', 'model'])['legit_test_accuracy'].unstack(0).to_dict(orient='index'),
        'defense_effect': defense_effect.set_index('model').to_dict(orient='index'),
        'stats_clean': stats_clean.to_dict(orient='records'),
        'stats_defended': stats_defended.to_dict(orient='records'),
    }
    with open(os.path.join(out_dir, f'{dataset}_{task}_defense_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2, default=float)

    print('\n=== DEFENSE_EXPERIMENT COMPLETE ===', flush=True)
    return combined, defense_effect


if __name__ == '__main__':
    run_defense_experiment()
