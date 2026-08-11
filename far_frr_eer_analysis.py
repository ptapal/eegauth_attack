"""Score-based security evaluation: FAR, FRR, EER, from genuine and impostor score distributions."""

import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from config import MAX_TIME, SEED, DEFAULT_SURROGATE_POOL_SIZE, DEFAULT_HOLDOUT_POOL_SIZE, GAIN_BOUNDS, DATASET_GAIN_BOUNDS, DATASET_UNITS
from adaptive_impersonation_attack import (
    _identity_params, _params_to_fs_gains, _split_impostors, _window_block_adaptive,
    hill_climb_attack,
)
from adversarial_training_defense import generate_adversarial_augmentation, build_augmented_splits
from impersonation_fs_attack import (
    _make_raw_loader, split_unit_blocks,
    load_split_windows, train_victim_model_from_splits,
)


def collect_genuine_scores(
    victim_models: Dict[str, tuple], splits: Dict[str, Tuple[np.ndarray, np.ndarray]],
) -> Dict[str, np.ndarray]:
    X_test, y_test = splits['test']
    scores = {mt: [] for mt in victim_models}
    for model_type, (model, scaler, le) in victim_models.items():
        n_ch = X_test.shape[2]
        Xs = scaler.transform(X_test.reshape(-1, n_ch)).reshape(X_test.shape)
        probs = model.predict(Xs, verbose=0)
        for i, subj in enumerate(y_test):
            idx = le.transform([subj])[0]
            scores[model_type].append(float(probs[i, idx]))
    return {mt: np.array(v) for mt, v in scores.items()}


def collect_impostor_scores(
    raw_loader, subjects: List[int], unit, victim_models: Dict[str, tuple], victim_fs: float,
    target_to_params: Dict[int, np.ndarray], holdout_impostors_by_target: Dict[int, List[int]],
    max_time: float,
) -> Dict[str, np.ndarray]:
    scores = {mt: [] for mt in victim_models}
    for target in subjects:
        fs, gains = _params_to_fs_gains(target_to_params[target])
        for impostor in holdout_impostors_by_target[target]:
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
                idx = le.transform([target])[0]
                scores[model_type].extend(probs[:, idx].tolist())
    return {mt: np.array(v) for mt, v in scores.items()}


def compute_far_frr_eer(genuine_scores: np.ndarray, impostor_scores: np.ndarray) -> Tuple[float, float, pd.DataFrame]:
    # exact DET curve, every observed score swept as a threshold
    if genuine_scores.size == 0 or impostor_scores.size == 0:
        return float('nan'), float('nan'), pd.DataFrame(columns=['threshold', 'far', 'frr'])
    thresholds = np.unique(np.concatenate([genuine_scores, impostor_scores]))
    rows = []
    for tau in thresholds:
        far = float(np.mean(impostor_scores >= tau))
        frr = float(np.mean(genuine_scores < tau))
        rows.append({'threshold': float(tau), 'far': far, 'frr': frr})
    det_df = pd.DataFrame(rows)
    eer_idx = (det_df['far'] - det_df['frr']).abs().idxmin()
    eer = float((det_df.loc[eer_idx, 'far'] + det_df.loc[eer_idx, 'frr']) / 2)
    near = det_df[det_df['frr'] <= 0.01]
    if len(near) > 0:
        far_at_1pct_frr = float(near['far'].min())
    else:
        idx = (det_df['frr'] - 0.01).abs().idxmin()
        far_at_1pct_frr = float(det_df.loc[idx, 'far'])
    return eer, far_at_1pct_frr, det_df


def _fast_eer(genuine_scores: np.ndarray, impostor_scores: np.ndarray) -> float:
    # EER only, O(n log n), for the bootstrap loop which calls this thousands of times
    if genuine_scores.size == 0 or impostor_scores.size == 0:
        return float('nan')
    thresholds = np.unique(np.concatenate([genuine_scores, impostor_scores]))
    sorted_impostor = np.sort(impostor_scores)
    sorted_genuine = np.sort(genuine_scores)
    far = 1.0 - np.searchsorted(sorted_impostor, thresholds, side='left') / len(sorted_impostor)
    frr = np.searchsorted(sorted_genuine, thresholds, side='left') / len(sorted_genuine)
    i = int(np.argmin(np.abs(far - frr)))
    return float((far[i] + frr[i]) / 2)


def bootstrap_eer_ci(
    genuine: np.ndarray, impostor_replay: np.ndarray, impostor_adaptive: np.ndarray,
    n_boot: int = 2000, seed: int = SEED,
) -> dict:
    # paired on the genuine draw, so this gives a direct CI on (EER_adaptive - EER_replay)
    rng = np.random.RandomState(seed)
    n_gen, n_rep, n_ada = len(genuine), len(impostor_replay), len(impostor_adaptive)
    eer_replay_boot = np.empty(n_boot)
    eer_adaptive_boot = np.empty(n_boot)
    if n_gen == 0 or n_rep == 0 or n_ada == 0:
        nan = float('nan')
        return {k: nan for k in (
            'eer_replay_mean', 'eer_replay_ci_lo', 'eer_replay_ci_hi',
            'eer_adaptive_mean', 'eer_adaptive_ci_lo', 'eer_adaptive_ci_hi',
            'diff_mean', 'diff_ci_lo', 'diff_ci_hi',
        )} | {'diff_significant': False}
    for b in range(n_boot):
        gen_b = genuine[rng.randint(0, n_gen, size=n_gen)]
        rep_b = impostor_replay[rng.randint(0, n_rep, size=n_rep)]
        ada_b = impostor_adaptive[rng.randint(0, n_ada, size=n_ada)]
        eer_replay_boot[b] = _fast_eer(gen_b, rep_b)
        eer_adaptive_boot[b] = _fast_eer(gen_b, ada_b)
    diff_boot = eer_adaptive_boot - eer_replay_boot
    diff_lo, diff_hi = float(np.percentile(diff_boot, 2.5)), float(np.percentile(diff_boot, 97.5))
    return {
        'eer_replay_mean': float(np.mean(eer_replay_boot)),
        'eer_replay_ci_lo': float(np.percentile(eer_replay_boot, 2.5)),
        'eer_replay_ci_hi': float(np.percentile(eer_replay_boot, 97.5)),
        'eer_adaptive_mean': float(np.mean(eer_adaptive_boot)),
        'eer_adaptive_ci_lo': float(np.percentile(eer_adaptive_boot, 2.5)),
        'eer_adaptive_ci_hi': float(np.percentile(eer_adaptive_boot, 97.5)),
        'diff_mean': float(np.mean(diff_boot)),
        'diff_ci_lo': diff_lo,
        'diff_ci_hi': diff_hi,
        'diff_significant': bool(diff_lo > 0 or diff_hi < 0),
    }


def evaluate_far_frr_eer(
    raw_loader, subjects: List[int], unit, victim_models: Dict[str, tuple], victim_fs: float,
    splits: Dict[str, Tuple[np.ndarray, np.ndarray]],
    iterations: int, surrogate_pool_size: int, holdout_pool_size: int, max_time: float,
    out_dir: str, file_prefix: str,
    save_raw_scores: bool = False,
    gain_bounds: Tuple[float, float] = GAIN_BOUNDS,
) -> pd.DataFrame:
    genuine = collect_genuine_scores(victim_models, splits)

    target_to_params_replay: Dict[int, np.ndarray] = {}
    target_to_params_adaptive: Dict[int, np.ndarray] = {}
    holdout_impostors_by_target: Dict[int, List[int]] = {}
    for target in subjects:
        surrogates, holdout_impostors = _split_impostors(target, subjects, surrogate_pool_size, holdout_pool_size, SEED)
        holdout_impostors_by_target[target] = holdout_impostors
        target_to_params_replay[target] = _identity_params(victim_fs)
        target_to_params_adaptive[target] = hill_climb_attack(
            raw_loader, target, surrogates, unit, victim_models, victim_fs,
            iterations=iterations, seed=0, max_time=max_time, gain_bounds=gain_bounds,
        )
        print(f"[far-frr] target={target} attack params found", flush=True)

    replay_scores = collect_impostor_scores(
        raw_loader, subjects, unit, victim_models, victim_fs,
        target_to_params_replay, holdout_impostors_by_target, max_time,
    )
    adaptive_scores = collect_impostor_scores(
        raw_loader, subjects, unit, victim_models, victim_fs,
        target_to_params_adaptive, holdout_impostors_by_target, max_time,
    )

    rows = []
    for model_type in victim_models:
        for label, impostor_scores in (('replay', replay_scores[model_type]), ('adaptive', adaptive_scores[model_type])):
            eer, far_at_1pct, det_df = compute_far_frr_eer(genuine[model_type], impostor_scores)
            det_df.to_csv(os.path.join(out_dir, f'{file_prefix}_{model_type}_{label}_det_curve.csv'), index=False)
            rows.append({
                'model': model_type, 'condition': label, 'eer': eer, 'far_at_1pct_frr': far_at_1pct,
                'n_genuine': len(genuine[model_type]), 'n_impostor': len(impostor_scores),
            })
            print(f"[far-frr] {model_type} {label}: EER={eer:.4f} FAR@1%FRR={far_at_1pct:.4f}", flush=True)

        if save_raw_scores:
            np.savez(
                os.path.join(out_dir, f'{file_prefix}_{model_type}_raw_scores.npz'),
                genuine=genuine[model_type], replay=replay_scores[model_type], adaptive=adaptive_scores[model_type],
            )
            ci = bootstrap_eer_ci(genuine[model_type], replay_scores[model_type], adaptive_scores[model_type])
            ci['model'] = model_type
            rows.append({'model': model_type, 'condition': 'bootstrap_ci', **ci})
            sig = 'SIGNIFICANT' if ci['diff_significant'] else 'not distinguishable from 0'
            print(f"[far-frr] {model_type} bootstrap: diff={ci['diff_mean']:.4f} "
                  f"95% CI=[{ci['diff_ci_lo']:.4f}, {ci['diff_ci_hi']:.4f}] -> {sig}", flush=True)
    return pd.DataFrame(rows)


def run_far_frr_eer_experiment(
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

    print(f"\n=== [{dataset}] Training CLEAN models (gain_bounds={gain_bounds}) ===", flush=True)
    clean_splits = load_split_windows(raw_loader, subjects, victim_fs, train_unit, max_time=max_time)
    clean_models = {}
    for mt in model_types:
        model, scaler, le, test_acc = train_victim_model_from_splits(clean_splits, subjects, mt, epochs=epochs)
        clean_models[mt] = (model, scaler, le)
        legit_rows.append({'training': 'clean', 'model': mt, 'legit_test_accuracy': test_acc})
        print(f"[clean] {mt} legit test accuracy = {test_acc:.4f}", flush=True)

    print(f"\n=== [{dataset}] Generating adversarial training augmentation ===", flush=True)
    aug_X, aug_y = generate_adversarial_augmentation(
        raw_loader, subjects, train_unit, clean_models, victim_fs,
        k_targets=k_targets, iterations=aug_iterations, max_time=max_time, gain_bounds=gain_bounds,
    )
    defended_splits = build_augmented_splits(clean_splits, aug_X, aug_y)

    print(f"\n=== [{dataset}] Training DEFENDED models ===", flush=True)
    defended_models = {}
    for mt in model_types:
        model, scaler, le, test_acc = train_victim_model_from_splits(defended_splits, subjects, mt, epochs=epochs)
        defended_models[mt] = (model, scaler, le)
        legit_rows.append({'training': 'defended', 'model': mt, 'legit_test_accuracy': test_acc})
        print(f"[defended] {mt} legit test accuracy = {test_acc:.4f}", flush=True)

    legit_df = pd.DataFrame(legit_rows)
    legit_df.to_csv(os.path.join(out_dir, f'{dataset}_{task}_far_frr_legit_accuracy.csv'), index=False)

    print(f"\n=== [{dataset}] FAR/FRR/EER, CLEAN models ===", flush=True)
    clean_far = evaluate_far_frr_eer(
        raw_loader, subjects, train_unit, clean_models, victim_fs, clean_splits,
        attack_iterations, surrogate_pool_size, holdout_pool_size, max_time,
        out_dir, f'{dataset}_{task}_clean', gain_bounds=gain_bounds,
    )
    clean_far['training'] = 'clean'

    print(f"\n=== [{dataset}] FAR/FRR/EER, DEFENDED models ===", flush=True)
    defended_far = evaluate_far_frr_eer(
        raw_loader, subjects, train_unit, defended_models, victim_fs, defended_splits,
        attack_iterations, surrogate_pool_size, holdout_pool_size, max_time,
        out_dir, f'{dataset}_{task}_defended', gain_bounds=gain_bounds,
    )
    defended_far['training'] = 'defended'

    combined = pd.concat([clean_far, defended_far], ignore_index=True)
    combined.to_csv(os.path.join(out_dir, f'{dataset}_{task}_far_frr_eer_summary.csv'), index=False)

    print(f"\n=== [{dataset}] FAR/FRR/EER summary ===", flush=True)
    with pd.option_context('display.width', 160, 'display.max_columns', None):
        print(combined.to_string(index=False), flush=True)

    print('\n=== FAR_FRR_EER_EXPERIMENT COMPLETE ===', flush=True)
    return combined


if __name__ == '__main__':
    run_far_frr_eer_experiment()
