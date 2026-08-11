"""FS based impersonation attack on the identification pipeline, across BED, DREAMER, BIDS and CHO."""

import os
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.signal import resample_poly
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv1D, LSTM, Dense, Dropout, BatchNormalization, SpatialDropout1D,
    Flatten, Bidirectional, LeakyReLU,
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

from config import SEED, WINDOW_SEC, OVERLAP, MAX_TIME, FIVE_WAY_FRACTIONS, DATASET_UNITS
from filters import apply_notch_filter, bandpass_filter
from hybrid import build_cnn_lstm_model
from icaconvnet import build_icaconvnet
from bids_utils import load_task as bids_load_task
from cho_utils import load_subject_segment as cho_load_segment

DEFAULT_FS_GRID = list(range(100, 1001, 50))

RawLoader = Callable[..., Optional[Tuple[np.ndarray, float]]]


def estimate_fs_from_timestamps(t: np.ndarray) -> float:
    diffs = np.diff(t.astype(float))
    diffs = diffs[~np.isnan(diffs)]
    if len(diffs) == 0:
        raise ValueError("Time array too short to estimate fs.")
    return 1.0 / np.mean(diffs)


def resample_eeg(eeg: np.ndarray, orig_fs: float, target_fs: float) -> np.ndarray:
    if orig_fs == target_fs:
        return eeg
    up = int(round((target_fs / orig_fs) * 100))
    down = 100
    eeg_rs = resample_poly(eeg, up, down, axis=0)
    return np.nan_to_num(eeg_rs, nan=0.0, posinf=0.0, neginf=0.0)


def cache_raw_loader(loader: RawLoader) -> RawLoader:
    # avoids re-parsing the same file for every fs in the search grid
    cache: Dict[tuple, Optional[Tuple[np.ndarray, float]]] = {}

    def _cached(subj: int, unit, max_time: float = MAX_TIME):
        key = (subj, unit, max_time)
        if key not in cache:
            cache[key] = loader(subj, unit, max_time=max_time)
        return cache[key]
    return _cached


def load_raw_bed_signal(
    data_root: str, subj: int, task: str, session: str, max_time: float = MAX_TIME,
) -> Optional[Tuple[np.ndarray, float]]:
    path = os.path.join(data_root, f"S{subj}", session, "tasks", f"{task}.csv")
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    if "timestamp" not in df.columns:
        return None
    if max_time is not None:
        df = df[df["timestamp"] <= max_time]
    t = df["timestamp"].values.astype(float)
    if len(t) < 10:
        return None
    orig_fs = estimate_fs_from_timestamps(t)
    eeg = df.drop(columns=["timestamp"], errors="ignore").values.astype(float)
    eeg = eeg - np.mean(eeg, axis=0, keepdims=True)
    return eeg, orig_fs


def load_raw_dreamer_signal(
    data_root: str, subj: int, trial_file: str, max_time: float = MAX_TIME,
) -> Optional[Tuple[np.ndarray, float]]:
    path = os.path.join(data_root, f"S{subj}", f"{trial_file}.csv")
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    if "Time_sec" not in df.columns:
        return None
    if max_time is not None:
        df = df[df["Time_sec"] <= max_time]
    t = df["Time_sec"].values.astype(float)
    if len(t) < 10:
        return None
    orig_fs = estimate_fs_from_timestamps(t)
    eeg = df.drop(columns=["Time_sec"], errors="ignore").values.astype(float)
    eeg = eeg - np.mean(eeg, axis=0, keepdims=True)
    return eeg, orig_fs


def load_raw_bids_signal(
    subj: int, session: int, task: str, max_time: float = MAX_TIME,
) -> Optional[Tuple[np.ndarray, float]]:
    eeg, sfreq = bids_load_task(subj, session, task)
    if eeg is None:
        return None
    if max_time is not None:
        n_keep = int(round(max_time * sfreq))
        eeg = eeg[:n_keep, :]
    if eeg.shape[0] < 10:
        return None
    eeg = eeg - np.mean(eeg, axis=0, keepdims=True)
    return eeg, sfreq


def load_raw_cho_signal(
    subj: int, segment: str, max_time: float = MAX_TIME,
) -> Optional[Tuple[np.ndarray, float]]:
    eeg, srate = cho_load_segment(subj, segment, max_time=max_time)
    if eeg is None or eeg.shape[0] < 10:
        return None
    eeg = eeg - np.mean(eeg, axis=0, keepdims=True)
    return eeg, srate


def make_bed_loader(data_root: str, task: str) -> RawLoader:
    def _loader(subj: int, unit: str, max_time: float = MAX_TIME):
        return load_raw_bed_signal(data_root, subj, task, session=unit, max_time=max_time)
    return _loader


def make_dreamer_loader(data_root: str) -> RawLoader:
    def _loader(subj: int, unit: str, max_time: float = MAX_TIME):
        return load_raw_dreamer_signal(data_root, subj, trial_file=unit, max_time=max_time)
    return _loader


def make_bids_loader(task: str) -> RawLoader:
    def _loader(subj: int, unit: int, max_time: float = MAX_TIME):
        return load_raw_bids_signal(subj, session=unit, task=task, max_time=max_time)
    return _loader


def make_cho_loader() -> RawLoader:
    def _loader(subj: int, unit: str, max_time: float = MAX_TIME):
        return load_raw_cho_signal(subj, segment=unit, max_time=max_time)
    return _loader


def _make_raw_loader(dataset: str, data_root: str, task: Optional[str]) -> RawLoader:
    if dataset == 'BED':
        return cache_raw_loader(make_bed_loader(data_root, task or 'SSVEPC'))
    if dataset == 'DREAMER':
        return cache_raw_loader(make_dreamer_loader(data_root))
    if dataset == 'BIDS':
        return cache_raw_loader(make_bids_loader(task or 'eyesopen'))
    if dataset == 'CHO':
        return cache_raw_loader(make_cho_loader())
    raise ValueError(f"Unknown dataset {dataset!r}; expected one of {list(DATASET_UNITS)}")


def _filter_and_window(
    eeg_at_fs: np.ndarray, fs: float, window_sec: float = WINDOW_SEC, overlap: float = OVERLAP,
) -> np.ndarray:
    filtered = np.zeros_like(eeg_at_fs)
    for ch in range(eeg_at_fs.shape[1]):
        x = apply_notch_filter(eeg_at_fs[:, ch], notch_freq=50, fs=fs)
        x = bandpass_filter(x, lowcut=1.0, highcut=40.0, fs=fs)
        filtered[:, ch] = x
    filtered = np.nan_to_num(filtered, nan=0.0, posinf=1e4, neginf=-1e4)
    filtered = np.clip(filtered, -1e4, 1e4)

    window_samples = int(round(window_sec * fs))
    step = max(int(round(window_samples * (1 - overlap))), 1)
    if filtered.shape[0] < window_samples:
        return np.empty((0, window_samples, filtered.shape[1]))

    wins = [filtered[s:s + window_samples, :]
            for s in range(0, filtered.shape[0] - window_samples + 1, step)]
    return np.stack(wins, axis=0)


def _window_block(eeg_block: np.ndarray, target_fs: float, orig_fs: float) -> np.ndarray:
    if eeg_block.shape[0] < 10:
        return np.empty((0,))
    eeg_rs = resample_eeg(eeg_block, orig_fs, target_fs)
    return _filter_and_window(eeg_rs, target_fs)


def _window_block_roundtrip(
    eeg_block: np.ndarray, orig_fs: float, attack_fs: float, victim_fs: float,
) -> np.ndarray:
    # attacker's device captures at attack_fs, system resamples back to victim_fs
    if eeg_block.shape[0] < 10:
        return np.empty((0,))
    captured = resample_eeg(eeg_block, orig_fs, attack_fs)
    delivered = resample_eeg(captured, attack_fs, victim_fs)
    return _filter_and_window(delivered, victim_fs)


def _split_fractions(eeg: np.ndarray, fractions=FIVE_WAY_FRACTIONS) -> Dict[str, np.ndarray]:
    n = eeg.shape[0]
    out, start = {}, 0
    for name, frac in fractions:
        end = start + int(round(n * frac))
        out[name] = eeg[start:end]
        start = end
    return out


def split_unit_blocks(
    raw_loader: RawLoader, subj: int, unit, max_time: float = MAX_TIME,
) -> Optional[Dict[str, Tuple[np.ndarray, float]]]:
    # kept raw so search/holdout can be resampled to arbitrary attack_fs later
    loaded = raw_loader(subj, unit, max_time=max_time)
    if loaded is None:
        return None
    eeg, orig_fs = loaded
    return {name: (chunk, orig_fs) for name, chunk in _split_fractions(eeg).items()}


def load_split_windows(
    raw_loader: RawLoader, subjects: List[int], target_fs: float, train_unit,
    max_time: float = MAX_TIME,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    Xs = {'train': [], 'val': [], 'test': []}
    ys = {'train': [], 'val': [], 'test': []}
    for subj in subjects:
        blocks = split_unit_blocks(raw_loader, subj, train_unit, max_time=max_time)
        if blocks is None:
            continue
        for split in ('train', 'val', 'test'):
            chunk, orig_fs = blocks[split]
            win = _window_block(chunk, target_fs, orig_fs)
            if win.shape[0] == 0:
                continue
            Xs[split].append(win)
            ys[split].append(np.full(win.shape[0], subj, dtype=int))
    out = {}
    for split in ('train', 'val', 'test'):
        if Xs[split]:
            out[split] = (np.concatenate(Xs[split], axis=0), np.concatenate(ys[split], axis=0))
        else:
            out[split] = (np.empty((0,)), np.empty((0,)))
    return out


def build_lstm(input_shape, num_classes):
    return Sequential([
        Bidirectional(LSTM(128, return_sequences=True), input_shape=input_shape),
        Dropout(0.5),
        BatchNormalization(),
        Bidirectional(LSTM(64)),
        Dropout(0.3),
        Dense(32, activation='relu'),
        Dense(num_classes, activation='softmax'),
    ])


def build_cnn(input_shape, num_classes):
    return Sequential([
        Conv1D(32, kernel_size=5, strides=2, padding='same', input_shape=input_shape),
        LeakyReLU(alpha=0.1),
        BatchNormalization(),
        SpatialDropout1D(0.3),
        Conv1D(64, kernel_size=3, strides=2, padding='same'),
        LeakyReLU(alpha=0.1),
        BatchNormalization(),
        SpatialDropout1D(0.25),
        Conv1D(128, kernel_size=3, strides=2, padding='same'),
        LeakyReLU(alpha=0.1),
        BatchNormalization(),
        Flatten(),
        Dense(32, activation='relu'),
        Dropout(0.5),
        Dense(num_classes, activation='softmax'),
    ])


def build_model(model_type: str, input_shape, num_classes: int):
    if model_type == 'LSTM':
        m = build_lstm(input_shape, num_classes)
    elif model_type == 'CNN':
        m = build_cnn(input_shape, num_classes)
    elif model_type == 'CNN-LSTM':
        m = build_cnn_lstm_model(input_shape, num_classes)
    elif model_type == 'ICACONVNET':
        m = build_icaconvnet(input_shape, num_classes)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")
    m.compile(optimizer=Adam(0.001), loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return m


def train_victim_model_from_splits(
    splits: Dict[str, Tuple[np.ndarray, np.ndarray]], subjects: List[int], model_type: str,
    epochs: int = 40, batch_size: int = 32,
):
    (X_train, y_train) = splits['train']
    (X_val, y_val) = splits['val']
    (X_test, y_test) = splits['test']
    if X_train.size == 0 or X_val.size == 0 or X_test.size == 0:
        return None, None, None, 0.0

    le = LabelEncoder().fit(subjects)
    y_train_enc = le.transform(y_train)
    y_val_enc = le.transform(y_val)
    y_test_enc = le.transform(y_test)

    n_ch = X_train.shape[2]
    scaler = StandardScaler().fit(X_train.reshape(-1, n_ch))

    def scale(X):
        return scaler.transform(X.reshape(-1, n_ch)).reshape(X.shape)

    X_train, X_val, X_test = scale(X_train), scale(X_val), scale(X_test)

    model = build_model(model_type, (X_train.shape[1], X_train.shape[2]), len(le.classes_))
    class_weights = compute_class_weight('balanced', classes=np.unique(y_train_enc), y=y_train_enc)
    cw = dict(enumerate(class_weights))

    model.fit(
        X_train, y_train_enc,
        validation_data=(X_val, y_val_enc),
        epochs=epochs, batch_size=batch_size, class_weight=cw, verbose=0,
        callbacks=[
            EarlyStopping(monitor='val_accuracy', patience=5, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3),
        ],
    )

    test_acc = model.evaluate(X_test, y_test_enc, verbose=0)[1]
    return model, scaler, le, float(test_acc)


_attack_window_cache: Dict[tuple, np.ndarray] = {}


def attack_windows_for(
    raw_loader: RawLoader, subj: int, unit, block_name: str, attack_fs: float, victim_fs: float,
    max_time: float = MAX_TIME,
) -> np.ndarray:
    blocks = split_unit_blocks(raw_loader, subj, unit, max_time=max_time)
    if blocks is None:
        return np.empty((0,))
    chunk, orig_fs = blocks[block_name]
    return _window_block_roundtrip(chunk, orig_fs, attack_fs, victim_fs)


def _cached_attack_windows(
    raw_loader: RawLoader, subj: int, unit, block_name: str, attack_fs: float, victim_fs: float,
    max_time: float = MAX_TIME,
) -> np.ndarray:
    key = (unit, block_name, subj, round(float(attack_fs), 3), victim_fs, max_time)
    if key not in _attack_window_cache:
        _attack_window_cache[key] = attack_windows_for(
            raw_loader, subj, unit, block_name, attack_fs, victim_fs, max_time=max_time,
        )
    return _attack_window_cache[key]


def predict_subject_labels(model, scaler, le, X: np.ndarray) -> np.ndarray:
    n_ch = X.shape[2]
    Xs = scaler.transform(X.reshape(-1, n_ch)).reshape(X.shape)
    preds_enc = np.argmax(model.predict(Xs, verbose=0), axis=1)
    return le.inverse_transform(preds_enc)


def search_adversarial_fs(
    get_attack_X: Callable[[int, float], np.ndarray],
    victim_models: Dict[str, tuple], subjects: List[int], fs_grid: List[int],
) -> pd.DataFrame:
    rows = []
    for fs in fs_grid:
        per_model_rates = {mt: [] for mt in victim_models}
        for impostor in subjects:
            X = get_attack_X(impostor, fs)
            if X.size == 0:
                continue
            for model_type, (model, scaler, le) in victim_models.items():
                preds = predict_subject_labels(model, scaler, le, X)
                for target in subjects:
                    if target == impostor:
                        continue
                    per_model_rates[model_type].append(float(np.mean(preds == target)))
        summary = {mt: (float(np.mean(r)) if r else 0.0) for mt, r in per_model_rates.items()}
        joint = float(np.mean(list(summary.values()))) if summary else 0.0
        rows.append({'fs': fs, 'joint_success': joint, **summary})
        print(f"[search] fs={fs} Hz -> joint impersonation success={joint:.3f} ({summary})")
    return pd.DataFrame(rows)


def evaluate_attack_holdout(
    get_attack_X: Callable[[int, float], np.ndarray],
    victim_models: Dict[str, tuple], subjects: List[int], attack_fs: float, baseline_fs: float,
) -> pd.DataFrame:
    rows = []
    for label, fs in (('replay_baseline', baseline_fs), ('adversarial_fs', attack_fs)):
        for impostor in subjects:
            X = get_attack_X(impostor, fs)
            if X.size == 0:
                continue
            for model_type, (model, scaler, le) in victim_models.items():
                preds = predict_subject_labels(model, scaler, le, X)
                for target in subjects:
                    if target == impostor:
                        continue
                    rows.append({
                        'attack': label, 'fs': fs, 'model': model_type,
                        'target': target, 'impostor': impostor,
                        'impersonation_success': float(np.mean(preds == target)),
                        'n_windows': len(preds),
                    })
    return pd.DataFrame(rows)


def run_experiment(
    dataset: str,
    data_root: str = '',
    subjects: List[int] = (),
    task: Optional[str] = None,
    victim_fs: float = 128.0,
    model_types: Tuple[str, ...] = ('CNN', 'LSTM', 'CNN-LSTM'),
    fs_grid: List[int] = DEFAULT_FS_GRID,
    out_dir: str = 'results/impersonation',
    epochs: int = 40,
    max_time: float = MAX_TIME,
    session_idx: int = 0,
):
    dataset = dataset.upper()
    subjects = list(subjects)
    os.makedirs(out_dir, exist_ok=True)
    _attack_window_cache.clear()

    units = DATASET_UNITS[dataset]
    raw_loader = _make_raw_loader(dataset, data_root, task)
    train_unit = units[session_idx]
    cross_search_unit = units[(session_idx + 1) % len(units)]
    cross_holdout_unit = units[-1]
    label = task if dataset in ('BED', 'BIDS') else dataset

    print(f"\n=== [{dataset}] Training victim models on {train_unit} "
          f"(fs={victim_fs} Hz, max_time={max_time}s, n_subjects={len(subjects)}) ===")
    splits = load_split_windows(raw_loader, subjects, victim_fs, train_unit, max_time=max_time)
    victim_models, legit_rows = {}, []
    for model_type in model_types:
        model, scaler, le, test_acc = train_victim_model_from_splits(splits, subjects, model_type, epochs=epochs)
        if model is None:
            print(f"[skip] {model_type}: no data")
            continue
        victim_models[model_type] = (model, scaler, le)
        legit_rows.append({'model': model_type, 'legit_test_accuracy': test_acc})
        print(f"[victim] {model_type} held-out ({train_unit} test block) accuracy = {test_acc:.4f}")
    pd.DataFrame(legit_rows).to_csv(os.path.join(out_dir, f'{dataset}_{label}_legit_accuracy.csv'), index=False)
    if not victim_models:
        print("No victim models trained, aborting.")
        return None

    # in_unit isolates fs from cross-unit non-stationarity, cross_unit is the
    # more realistic captured-on-a-different-day scenario, both reported
    conditions = {
        'in_unit': (train_unit, train_unit),
        'cross_unit': (cross_search_unit, cross_holdout_unit),
    }

    all_eval = []
    for cond_name, (search_unit, holdout_unit) in conditions.items():
        print(f"\n=== [{dataset}] [{cond_name}] Searching adversarial fs "
              f"({search_unit}:search, {len(fs_grid)} points) ===")
        search_fn = lambda impostor, fs, u=search_unit: _cached_attack_windows(
            raw_loader, impostor, u, 'search', fs, victim_fs, max_time=max_time)
        search_df = search_adversarial_fs(search_fn, victim_models, subjects, fs_grid)
        search_df.to_csv(os.path.join(out_dir, f'{dataset}_{label}_{cond_name}_fs_search.csv'), index=False)
        best_fs = float(search_df.loc[search_df['joint_success'].idxmax(), 'fs'])
        print(f"[search] [{cond_name}] best joint-transfer fs = {best_fs} Hz")

        print(f"\n=== [{dataset}] [{cond_name}] Held-out evaluation "
              f"({holdout_unit}:holdout, never used for search) ===")
        holdout_fn = lambda impostor, fs, u=holdout_unit: _cached_attack_windows(
            raw_loader, impostor, u, 'holdout', fs, victim_fs, max_time=max_time)
        eval_df = evaluate_attack_holdout(holdout_fn, victim_models, subjects, best_fs, victim_fs)
        eval_df['condition'] = cond_name
        eval_df.to_csv(os.path.join(out_dir, f'{dataset}_{label}_{cond_name}_attack_holdout_results.csv'), index=False)

        print(f"\n=== [{dataset}] [{cond_name}] Mean impersonation success by attack x model (held-out) ===")
        print(eval_df.groupby(['attack', 'model'])['impersonation_success'].mean())
        all_eval.append(eval_df)

    return pd.concat(all_eval, ignore_index=True)


def run_all(
    bed_root: str = 'data/BED',
    dreamer_root: str = 'data/DREAMER',
    bed_subjects: List[int] = tuple(range(1, 22)),
    dreamer_subjects: List[int] = tuple(range(1, 24)),
    task: str = 'SSVEPC',
    fs_grid: List[int] = DEFAULT_FS_GRID,
    epochs: int = 20,
    max_time: float = MAX_TIME,
    out_dir: str = 'results/impersonation',
):
    results = {}
    results['BED'] = run_experiment(
        'BED', bed_root, subjects=list(bed_subjects), task=task,
        fs_grid=fs_grid, epochs=epochs, max_time=max_time, out_dir=out_dir,
    )
    results['DREAMER'] = run_experiment(
        'DREAMER', dreamer_root, subjects=list(dreamer_subjects),
        fs_grid=fs_grid, epochs=epochs, max_time=max_time, out_dir=out_dir,
    )
    return results


def run_all_bids_cho(
    bids_subjects: List[int] = tuple(range(1, 61)),
    cho_subjects: List[int] = tuple(range(1, 53)),
    bids_task: str = 'eyesopen',
    fs_grid: List[int] = DEFAULT_FS_GRID,
    epochs: int = 20,
    max_time: float = MAX_TIME,
    out_dir: str = 'results/impersonation',
):
    results = {}
    results['BIDS'] = run_experiment(
        'BIDS', subjects=list(bids_subjects), task=bids_task,
        fs_grid=fs_grid, epochs=epochs, max_time=max_time, out_dir=out_dir,
    )
    results['CHO'] = run_experiment(
        'CHO', subjects=list(cho_subjects),
        fs_grid=fs_grid, epochs=epochs, max_time=max_time, out_dir=out_dir,
    )
    return results


if __name__ == '__main__':
    run_all()
