import os
import random
import numpy as np
import pandas as pd
import tensorflow as tf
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
from filters import apply_notch_filter, bandpass_filter
from hybrid import build_cnn_lstm_model
from scipy.signal import resample_poly

# ----------------------------
# Settings — DREAMER
# ----------------------------
SEED = 42
os.environ['PYTHONHASHSEED'] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)
os.environ['TF_DETERMINISTIC_OPS'] = '1'
tf.config.experimental.enable_op_determinism()

DATA_ROOT = "data/DREAMER"
RESULTS_FOLDER = "results/preproc-DREAMER"
os.makedirs(RESULTS_FOLDER, exist_ok=True)

TASKS = ["EMOTION"]
MODELS = ['LSTM', 'CNN-LSTM', 'CNN']

TARGET_FS = 128       # DREAMER fixed sampling rate
WINDOW_SEC = 3.0
OVERLAP = 0.75
MAX_TIME = 198.0
N_SPLITS = 5
BATCH_SIZE = 32
EPOCHS = 40

# ----------------------------
# Resampling
# ----------------------------
def resample_eeg(eeg: np.ndarray, orig_fs: float, target_fs: float) -> np.ndarray:
    if orig_fs == target_fs:
        return eeg
    factor = target_fs / orig_fs
    up = int(round(factor * 100))
    down = 100
    eeg_rs = resample_poly(eeg, up, down, axis=0)
    return np.nan_to_num(eeg_rs, nan=0.0, posinf=0.0, neginf=0.0)

# ----------------------------
# Data Loading (DREAMER)
# ----------------------------
def load_data(subjects: int = 8, target_fs: float = TARGET_FS,
              window_sec: float = WINDOW_SEC, overlap: float = OVERLAP,
              max_time: float = MAX_TIME, augment_prob: float = 0.5,
              augment_std: float = 0.02):

    X_windows, y_windows = [], []
    rng = np.random.RandomState(SEED)

    # DREAMER: only STIMULI_trial_01.csv is used (18 trials exist originally)
    trial_files = [f"STIMULI_trial_{str(i).zfill(2)}.csv" for i in range(1, 2)]

    for subj in range(1, subjects + 1):
        subj_path = os.path.join(DATA_ROOT, f"S{subj}")
        if not os.path.exists(subj_path):
            print(f"[load] Missing subject S{subj}. Skipping.")
            continue

        for trial_file in trial_files:
            path = os.path.join(subj_path, trial_file)
            if not os.path.exists(path):
                continue

            df = pd.read_csv(path)
            if "Time_sec" not in df.columns:
                continue

            df = df[df['Time_sec'] <= max_time].reset_index(drop=True)
            if df.shape[0] < 2:
                continue

            orig_fs = 128  # DREAMER recorded fs = 128
            eeg = df.drop(columns=['Time_sec']).values
            eeg = eeg - np.mean(eeg, axis=0, keepdims=True)

            eeg = resample_eeg(eeg, orig_fs, target_fs)

            # Filtering
            filtered = np.zeros_like(eeg)
            for ch in range(eeg.shape[1]):
                ch_data = apply_notch_filter(eeg[:, ch], notch_freq=50, fs=target_fs)
                ch_data = bandpass_filter(ch_data, lowcut=1.0, highcut=40.0, fs=target_fs)
                filtered[:, ch] = ch_data
            filtered = np.nan_to_num(filtered)
            filtered = np.clip(filtered, -1e4, 1e4)

            window_samples = int(round(window_sec * target_fs))
            step = max(int(window_samples * (1 - overlap)), 1)

            for start in range(0, filtered.shape[0] - window_samples + 1, step):
                win = filtered[start:start + window_samples, :]
                X_windows.append(win)
                y_windows.append(subj)

                if rng.rand() < augment_prob:
                    noise = rng.normal(0, augment_std, size=win.shape)
                    X_windows.append(win + noise)
                    y_windows.append(subj)

    if len(X_windows) == 0:
        return np.empty((0, int(round(window_sec * target_fs)), 0)), np.empty((0,))
    X = np.stack(X_windows, axis=0)
    y = np.array(y_windows, dtype=int)
    return X, y

# ----------------------------
# Models
# ----------------------------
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

# ----------------------------
# Training/Evaluation
# ----------------------------
def compute_model(X, y, model_name, n_splits=N_SPLITS):
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    sss = StratifiedShuffleSplit(n_splits=n_splits, test_size=0.2, random_state=SEED)
    accuracies = []

    for train_idx, test_idx in sss.split(X, y_enc):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y_enc[train_idx], y_enc[test_idx]

        n_time, n_ch = X_train.shape[1], X_train.shape[2]
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train.reshape(-1, n_ch)).reshape(X_train.shape)
        X_test = scaler.transform(X_test.reshape(-1, n_ch)).reshape(X_test.shape)

        num_classes = len(le.classes_)
        input_shape = (n_time, n_ch)

        if model_name == "LSTM":
            model = build_lstm(input_shape, num_classes)
        elif model_name == "CNN":
            model = build_cnn(input_shape, num_classes)
        else:
            model = build_cnn_lstm_model(input_shape, num_classes)

        class_weights = compute_class_weight(class_weight='balanced',
                                             classes=np.unique(y_train),
                                             y=y_train)
        cw = dict(enumerate(class_weights))

        model.compile(optimizer=Adam(0.001),
                      loss='sparse_categorical_crossentropy',
                      metrics=['accuracy'])

        callbacks = [
            EarlyStopping(monitor='val_accuracy', patience=5, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3)
        ]

        model.fit(X_train, y_train,
                  validation_data=(X_test, y_test),
                  epochs=EPOCHS,
                  batch_size=BATCH_SIZE,
                  class_weight=cw,
                  callbacks=callbacks,
                  verbose=0)

        y_pred = np.argmax(model.predict(X_test), axis=1)
        acc = np.mean(y_pred == y_test)
        accuracies.append(acc)

    return np.mean(accuracies), np.std(accuracies)


# ----------------------------
# Main Loop
# ----------------------------
results = []
for task in TASKS:
    X, y = load_data(subjects=8, target_fs=TARGET_FS)
    for model_name in MODELS:
        mean_acc, std_acc = compute_model(X, y, model_name)
        print(f"{task} | {model_name} | {mean_acc:.4f} ± {std_acc:.4f}")
        results.append([TARGET_FS, task, model_name, mean_acc, std_acc])

df_results = pd.DataFrame(results, columns=['f_s', 'Task', 'Model', 'Mean Accuracy', 'Std Accuracy'])
df_results.to_csv(os.path.join(RESULTS_FOLDER, "preproc-fs-DREAMER.csv"), index=False)