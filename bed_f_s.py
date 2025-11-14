"""
resample_based_fs_search.py

Unified, resampling-based pipeline for:
 - comparing recorded_fs (if available), preprocessed_fs (from timestamps),
   and computational fs (searched) via model performance
 - resampling EEG to target fs (so comparisons are physically meaningful)
 - windowing in seconds (not samples)
 - deterministic augmentation and reproducible training

Dependencies:
 - numpy, pandas, scipy, scikit-learn, tensorflow, filters.py (apply_notch_filter, bandpass_filter)
 - hybrid.py (build_cnn_lstm_model) if you want Hybrid model
"""

import os
import random
from math import gcd
from typing import Tuple, List, Optional

import numpy as np
import pandas as pd
from scipy.signal import resample
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv1D, LSTM, Dense, Dropout, BatchNormalization, SpatialDropout1D,
    Flatten, Bidirectional, LeakyReLU
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping
import tensorflow as tf

from filters import apply_notch_filter, bandpass_filter
from hybrid import build_cnn_lstm_model

SEED = 42
os.environ['PYTHONHASHSEED'] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)
os.environ['TF_DETERMINISTIC_OPS'] = '1'
tf.config.experimental.enable_op_determinism()

DEFAULT_WINDOW_SEC = 3.0      
DEFAULT_OVERLAP = 0.75
DEFAULT_MAX_TIME = 198.0        
DEFAULT_N_SPLITS = 5
DEFAULT_TEST_SIZE = 0.2         
DEFAULT_AUGMENT_PROB = 0.5
DEFAULT_AUGMENT_STD = 0.02    

def estimate_fs_from_timestamps(time_array: np.ndarray) -> float:
    diffs = np.diff(time_array.astype(float))
    diffs = diffs[~np.isnan(diffs)]
    if len(diffs) == 0:
        raise ValueError("Time array too short to estimate fs.")
    mean_dt = np.mean(diffs)
    return 1.0 / mean_dt

from scipy.signal import resample_poly

def resample_eeg(eeg: np.ndarray, orig_fs: float, target_fs: float) -> np.ndarray:
    if orig_fs == target_fs:
        return eeg

    factor = target_fs / orig_fs
    up = int(round(factor * 100))
    down = 100

    eeg_rs = resample_poly(eeg, up, down, axis=0)

    eeg_rs = np.nan_to_num(eeg_rs, nan=0.0, posinf=0.0, neginf=0.0)

    return eeg_rs

def load_data_resampled(
    data_root: str,
    subjects: int = 8,
    tasks: List[str] = ["SSVEPC", "COGNITIVE", "REST", "EYES"],
    target_fs: float = 128.0,
    window_sec: float = 3.0,
    overlap: float = 0.75,
    max_time: Optional[float] = 198.0,
    augment_prob: float = 0.5,
    augment_std: float = 0.02,
    rng: Optional[np.random.RandomState] = None
) -> Tuple[np.ndarray, np.ndarray, dict]:

    if rng is None:
        rng = np.random.RandomState(SEED)

    X_windows = []
    y_windows = []
    meta = {}

    for subj in range(1, subjects + 1):
        subj_path = os.path.join(data_root, f"S{subj}")
        if not os.path.exists(subj_path):
            print(f"[load] Subject {subj} missing. Skipping.")
            continue

        sessions = sorted([s for s in os.listdir(subj_path) if os.path.isdir(os.path.join(subj_path, s))])
        if not sessions:
            continue
        session_path = os.path.join(subj_path, sessions[0], "tasks")

        n_windows_subj = 0
        for task in tasks:
            task_file = os.path.join(session_path, f"{task}.csv")
            if not os.path.exists(task_file):
                continue

            try:
                df = pd.read_csv(task_file)
                if "timestamp" not in df.columns:
                    print(f"[load] {task_file} missing timestamp. Skipping.")
                    continue

                if max_time is not None:
                    df = df[df["timestamp"] <= max_time]

                timestamps = df["timestamp"].values.astype(float)
                preproc_fs = estimate_fs_from_timestamps(timestamps)
                eeg = df.drop(columns=["timestamp"], errors="ignore").values
                eeg = eeg - np.mean(eeg, axis=0, keepdims=True)
                eeg_rs = resample_eeg(eeg, preproc_fs, target_fs)

                filtered = np.zeros_like(eeg_rs)
                for ch in range(eeg_rs.shape[1]):
                    ch_data = eeg_rs[:, ch]
                    ch_data = apply_notch_filter(ch_data, notch_freq=50, fs=target_fs)
                    ch_data = bandpass_filter(ch_data, lowcut=1.0, highcut=40.0, fs=target_fs)
                    filtered[:, ch] = ch_data
                filtered = np.nan_to_num(filtered, nan=0.0, posinf=1e4, neginf=-1e4)
                filtered = np.clip(filtered, -1e4, 1e4)

                window_samples = int(round(window_sec * target_fs))
                step = max(int(round(window_samples * (1 - overlap))), 1)

                for start in range(0, filtered.shape[0] - window_samples + 1, step):
                    win = filtered[start:start + window_samples, :]
                    X_windows.append(win)
                    y_windows.append(subj)
                    n_windows_subj += 1

                    if rng.rand() < augment_prob:
                        noise = rng.normal(0, augment_std, size=win.shape).astype(win.dtype)
                        X_windows.append(win + noise)
                        y_windows.append(subj)
                        n_windows_subj += 1

            except Exception as e:
                print(f"[load] Error processing S{subj}/{task_file}: {e}")
                continue

        meta[subj] = {'n_windows': n_windows_subj, 'target_fs': target_fs}

    if len(X_windows) == 0:
        return np.empty((0, int(round(window_sec * target_fs)), 0)), np.empty((0,)), meta

    X = np.stack(X_windows, axis=0)
    y = np.array(y_windows, dtype=int)

    return X, y, meta

def build_lstm(input_shape, num_classes):
    return Sequential([
        Bidirectional(LSTM(128, return_sequences=True, input_shape=input_shape)),
        Dropout(0.5),
        BatchNormalization(),
        Bidirectional(LSTM(64)),
        Dropout(0.3),
        Dense(32, activation='relu'),
        Dense(num_classes, activation='softmax')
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
        Dense(num_classes, activation='softmax')
    ])

def evaluate_fs(
    data_root: str,
    target_fs: float,
    model_type: str = 'LSTM',
    subjects: int = 8,
    window_sec: float = DEFAULT_WINDOW_SEC,
    overlap: float = DEFAULT_OVERLAP,
    max_time: float = DEFAULT_MAX_TIME,
    n_splits: int = DEFAULT_N_SPLITS,
    test_size: float = DEFAULT_TEST_SIZE,
    tasks: Optional[List[str]] = None  
) -> Tuple[str, float, float, float]:
    if tasks is None:
        tasks = ["SSVEPC", "COGNITIVE", "REST", "EYES"]
    print(f"[evaluate_fs] Loading data resampled to {target_fs} Hz for model {model_type} ...")
    rng = np.random.RandomState(SEED)
    X, y, meta = load_data_resampled(
        data_root=data_root,
        subjects=subjects,
        target_fs=target_fs,
        window_sec=window_sec,
        overlap=overlap,
        max_time=max_time,
        rng=rng,
        tasks=tasks 
    )

    if X.size == 0:
        print("[evaluate_fs] No windows found. Returning zeros.")
        return model_type, target_fs, 0.0, 0.0

    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    sss = StratifiedShuffleSplit(n_splits=n_splits, test_size=test_size, random_state=SEED)
    accs = []

    for split_id, (train_idx, test_idx) in enumerate(sss.split(X, y_enc)):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y_enc[train_idx], y_enc[test_idx]

        n_time, n_ch = X_train.shape[1], X_train.shape[2]
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train.reshape(-1, n_ch)).reshape(X_train.shape)
        X_test = scaler.transform(X_test.reshape(-1, n_ch)).reshape(X_test.shape)

        input_shape = (X_train.shape[1], X_train.shape[2])
        num_classes = len(le.classes_)

        if model_type == 'LSTM':
            model = build_lstm(input_shape, num_classes)
        elif model_type == 'CNN':
            model = build_cnn(input_shape, num_classes)
        else:
            model = build_cnn_lstm_model(input_shape, num_classes)

        class_weights = compute_class_weight(class_weight='balanced', classes=np.unique(y_train), y=y_train)
        cw_dict = dict(enumerate(class_weights))

        model.compile(optimizer=Adam(0.001), loss='sparse_categorical_crossentropy', metrics=['accuracy'])
        callbacks = [
            EarlyStopping(monitor='val_accuracy', patience=5, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3)
        ]

        history = model.fit(
            X_train, y_train,
            validation_data=(X_test, y_test),
            epochs=40,
            batch_size=32,
            class_weight=cw_dict,
            callbacks=callbacks,
            verbose=0
        )

        val_acc = max(history.history.get('val_accuracy', [0.0]))
        print(f"  Split {split_id+1}: val_acc={val_acc:.4f}")
        accs.append(val_acc)

    mean_acc = float(np.mean(accs))
    std_acc = float(np.std(accs))
    print(f"[evaluate_fs] {model_type} @ {target_fs} Hz -> {mean_acc:.4f} ± {std_acc:.4f}")
    return model_type, target_fs, mean_acc, std_acc

def find_optimal_fs_resample(
    data_root: str,
    model_type: str,
    fs_min: int = 100,
    fs_max: int = 1000,
    tolerance: int = 50,
    **evaluate_kwargs
) -> Tuple[str, int, float, float]:
    best_fs = fs_min
    best_acc = 0.0
    best_std = 0.0

    left, right = fs_min, fs_max
    _, _, mean_l, std_l = evaluate_fs(data_root, left, model_type=model_type, **evaluate_kwargs)
    _, _, mean_r, std_r = evaluate_fs(data_root, right, model_type=model_type, **evaluate_kwargs)
    best_candidate = left if mean_l >= mean_r else right
    best_acc, best_std = (mean_l, std_l) if best_candidate == left else (mean_r, std_r)
    best_fs = best_candidate

    while (right - left) > tolerance:
        mid = (left + right) // 2
        print(f"[search] testing left={left}, mid={mid}, right={right}")

        _, _, mean_mid, std_mid = evaluate_fs(data_root, mid, model_type=model_type, **evaluate_kwargs)

        candidates = {left: (mean_l, std_l), mid: (mean_mid, std_mid), right: (mean_r, std_r)}
        best_candidate = max(candidates, key=lambda k: candidates[k][0])
        best_val = candidates[best_candidate]

        best_fs = best_candidate
        best_acc, best_std = best_val

        if best_candidate == left:
            right = mid
            mean_r, std_r = mean_mid, std_mid
        elif best_candidate == right:
            left = mid
            mean_l, std_l = mean_mid, std_mid
        else: 
            left = left + (mid - left) // 2
            right = mid + (right - mid) // 2
            _, _, mean_l, std_l = evaluate_fs(data_root, left, model_type=model_type, **evaluate_kwargs)
            _, _, mean_r, std_r = evaluate_fs(data_root, right, model_type=model_type, **evaluate_kwargs)

    print(f"[find_optimal_fs_resample] Best approx fs={best_fs} Hz => acc={best_acc:.4f} ± {best_std:.4f}")
    return model_type, best_fs, best_acc, best_std

def find_optimal_fs_for_all_resample(
    data_root: str,
    tasks: List[str] = ["SSVEPC", "COGNITIVE", "REST", "EYES"],
    output_file: str = "optimal_fs_per_task.csv",
    models: List[str] = ['LSTM', 'Hybrid'],
    fs_min: int = 100,
    fs_max: int = 1000,
    tolerance: int = 50,
    subjects: int = 8,
    window_sec: float = DEFAULT_WINDOW_SEC,
    overlap: float = DEFAULT_OVERLAP,
    max_time: float = DEFAULT_MAX_TIME
):
    if not os.path.exists(output_file):
        df = pd.DataFrame(columns=['Task', 'Model', 'Optimal_fs', 'Mean_Accuracy', 'Std'])
        df.to_csv(output_file, index=False)

    for task in tasks:
        print(f"\n=== Task: {task} ===")
        for model_type in models:
            res = find_optimal_fs_resample(
                data_root=data_root,
                model_type=model_type,
                fs_min=fs_min,
                fs_max=fs_max,
                tolerance=tolerance,
                subjects=subjects,
                window_sec=window_sec,
                overlap=overlap,
                max_time=max_time,
                tasks=[task]  # pass single task to loader
            )
            df_row = pd.DataFrame([[task, *res]], columns=['Task', 'Model', 'Optimal_fs', 'Mean_Accuracy', 'Std'])
            df_row.to_csv(output_file, mode='a', header=False, index=False)
            print(f"[save] appended result for task={task}, model={model_type} to {output_file}")

def compute_model_resampled(
    data_root: str,
    target_fs: float,
    model_name: str,
    subjects: int = 8,
    window_sec: float = DEFAULT_WINDOW_SEC,
    overlap: float = DEFAULT_OVERLAP,
    max_time: float = DEFAULT_MAX_TIME,
    n_splits: int = DEFAULT_N_SPLITS
):

    _, _, mean_acc, std_acc = evaluate_fs(
        data_root=data_root,
        target_fs=target_fs,
        model_type=model_name,
        subjects=subjects,
        window_sec=window_sec,
        overlap=overlap,
        max_time=max_time,
        n_splits=n_splits,
        test_size=DEFAULT_TEST_SIZE
    )
    return mean_acc, std_acc

if __name__ == "__main__":
    DATA_ROOT = "data/BED"   
    find_optimal_fs_for_all_resample(DATA_ROOT, models=['CNN', 'LSTM', 'Hybrid'], fs_min=100, fs_max=1000, tolerance=100)