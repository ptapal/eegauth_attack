import os
import random
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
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
# Settings
# ----------------------------
SEED = 42
os.environ['PYTHONHASHSEED'] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)
os.environ['TF_DETERMINISTIC_OPS'] = '1'
tf.config.experimental.enable_op_determinism()

DATA_ROOT = "data/BED"
RESULTS_FOLDER = "results/preproc-BED-crosssession"
os.makedirs(RESULTS_FOLDER, exist_ok=True)

TASKS = ["SSVEPC","COGNITIVE", "REST", "EYES"]
MODELS = ['LSTM', 'CNN-LSTM', 'CNN']
WINDOW_SEC = 5.0
OVERLAP = 0.5
N_RUNS = 5
BATCH_SIZE = 32
EPOCHS = 40

# ----------------------------
# Load optimal fs
# ----------------------------
opt_path = "results/optimal_fs_per_task.csv"
df_opt = pd.read_csv(opt_path)
df_opt = df_opt[df_opt["Task"].isin(TASKS)]

csv_path = os.path.join(RESULTS_FOLDER, "cross_session_bed_comparison.csv")
if not os.path.exists(csv_path):
    pd.DataFrame(columns=['f_s', 'Task', 'Model', 'Accuracy']).to_csv(csv_path, index=False)

# ----------------------------
# EEG Utilities
# ----------------------------
def resample_eeg(eeg: np.ndarray, orig_fs: float, target_fs: float) -> np.ndarray:
    if orig_fs == target_fs:
        return eeg
    factor = target_fs / orig_fs
    up = int(round(factor * 100))
    down = 100
    eeg_rs = resample_poly(eeg, up, down, axis=0)
    return np.nan_to_num(eeg_rs, nan=0.0, posinf=0.0, neginf=0.0)

def estimate_fs_from_timestamps(time_array: np.ndarray) -> float:
    diffs = np.diff(time_array.astype(float))
    diffs = diffs[~np.isnan(diffs)]
    if len(diffs) == 0:
        raise ValueError("Time array too short to estimate fs.")
    return 1.0 / np.mean(diffs)

# ----------------------------
# Load cross-session data
# ----------------------------
def load_cross_session_data(task_type: str, target_fs: float, subjects: int = 8,
                            window_sec: float = WINDOW_SEC, overlap: float = OVERLAP,
                            augment_prob: float = 0.5, augment_std: float = 0.02):
    rng = np.random.RandomState(SEED)
    X_train, y_train, X_test, y_test = [], [], [], []

    train_sessions = [0, 1]
    test_sessions = [2]

    for subj in range(1, subjects+1):
        subj_path = os.path.join(DATA_ROOT, f"S{subj}")
        if not os.path.exists(subj_path):
            continue
        sessions = sorted([s for s in os.listdir(subj_path) if os.path.isdir(os.path.join(subj_path, s))])
        if len(sessions) < 3:
            continue

        for sess_idx, session in enumerate(sessions):
            session_path = os.path.join(subj_path, session, "tasks")
            task_file = os.path.join(session_path, f"{task_type}.csv")
            if not os.path.exists(task_file):
                continue
            df = pd.read_csv(task_file)
            if "timestamp" not in df.columns:
                continue
            timestamps = df["timestamp"].values.astype(float)
            orig_fs = estimate_fs_from_timestamps(timestamps)
            eeg = df.drop(columns=["timestamp"], errors="ignore").values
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
                if sess_idx in train_sessions:
                    X_train.append(win)
                    y_train.append(subj)
                    if rng.rand() < augment_prob:
                        noise = rng.normal(0, augment_std, size=win.shape)
                        X_train.append(win + noise)
                        y_train.append(subj)
                elif sess_idx in test_sessions:
                    X_test.append(win)
                    y_test.append(subj)

    X_train = np.stack(X_train, axis=0)
    y_train = np.array(y_train, dtype=int)
    X_test = np.stack(X_test, axis=0)
    y_test = np.array(y_test, dtype=int)
    return X_train, y_train, X_test, y_test

# ----------------------------
# Models
# ----------------------------
def build_lstm(input_shape, num_classes):
    return Sequential([
        Bidirectional(LSTM(128, return_sequences=True), input_shape=input_shape),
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
# Train / Evaluate
# ----------------------------
def train_eval(X_train, y_train, X_test, y_test, model_name, n_runs=N_RUNS):
    accs = []
    for run in range(n_runs):
        n_time, n_ch = X_train.shape[1], X_train.shape[2]
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train.reshape(-1, n_ch)).reshape(X_train.shape)
        X_test_scaled = scaler.transform(X_test.reshape(-1, n_ch)).reshape(X_test.shape)

        num_classes = len(np.unique(y_train))
        input_shape = (n_time, n_ch)

        if model_name == 'LSTM':
            model = build_lstm(input_shape, num_classes)
        elif model_name == 'CNN':
            model = build_cnn(input_shape, num_classes)
        else:
            model = build_cnn_lstm_model(input_shape, num_classes)

        class_weights = compute_class_weight(class_weight='balanced', classes=np.unique(y_train), y=y_train)
        cw_dict = dict(enumerate(class_weights))

        model.compile(optimizer=Adam(0.001), loss='sparse_categorical_crossentropy', metrics=['accuracy'])
        callbacks = [EarlyStopping(monitor='val_accuracy', patience=5, restore_best_weights=True),
                     ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3)]

        model.fit(X_train_scaled, y_train, validation_data=(X_test_scaled, y_test),
                  epochs=EPOCHS, batch_size=BATCH_SIZE, class_weight=cw_dict,
                  callbacks=callbacks, verbose=0)

        y_pred = np.argmax(model.predict(X_test_scaled), axis=1)
        accs.append(np.mean(y_pred == y_test))
    return np.mean(accs), np.std(accs)

# ----------------------------
# Main Loop over optimized fs
# ----------------------------
for _, row in df_opt.iterrows():
    task = row["Task"]
    model_name = row["Model"]
    optimal_fs = float(row["Optimal_fs"])
    print(f"\n=== Running {task} | {model_name} | fs={optimal_fs} ===")
    
    X_train, y_train, X_test, y_test = load_cross_session_data(task, target_fs=optimal_fs)
    mean_acc, std_acc = train_eval(X_train, y_train, X_test, y_test, model_name)
    
    print(f"{task} | {model_name} | {mean_acc:.4f} ± {std_acc:.4f}")
    pd.DataFrame([[optimal_fs, task, model_name, mean_acc]], columns=['f_s', 'Task', 'Model', 'Accuracy']) \
        .to_csv(csv_path, mode='a', header=False, index=False)