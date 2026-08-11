"""Wavelet + ResNet, adapted from Seyfizadeh et al. (2024). Keeps the full CWT time axis instead of their 31-sample truncation, our windows are longer."""
import random
from typing import Dict, List, Tuple

import numpy as np
import pywt
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv2D, BatchNormalization, Activation, Add, Flatten, Dense, GlobalAveragePooling2D
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

from config import MAX_TIME, SEED, GAIN_BOUNDS, N_SCALES, WAVELET
from adaptive_impersonation_attack import (
    _identity_params, _params_to_fs_gains, _propose, _split_impostors, _window_block_adaptive,
)
from impersonation_fs_attack import split_unit_blocks

SCALES = np.arange(1, N_SCALES + 1)


def compute_cwt_scalogram(window: np.ndarray) -> np.ndarray:
    n_timesteps, n_channels = window.shape
    out = np.empty((N_SCALES, n_timesteps, n_channels), dtype=np.float32)
    for c in range(n_channels):
        coeffs, _ = pywt.cwt(window[:, c], SCALES, WAVELET)
        out[:, :, c] = np.abs(coeffs).astype(np.float32)
    return out


def compute_cwt_batch(X: np.ndarray) -> np.ndarray:
    if X.size == 0:
        return np.empty((0, N_SCALES, 0, 0), dtype=np.float32)
    return np.stack([compute_cwt_scalogram(w) for w in X], axis=0)


# ResNet v2, depth 56, matching the paper's Fig. 4

def _resnet_block_v2(x, filters, stride=1, first_in_stage=False):
    shortcut = x
    y = BatchNormalization()(x)
    y = Activation('relu')(y)
    if first_in_stage:
        # project the shortcut too, first block of each stage only
        shortcut = Conv2D(filters, kernel_size=1, strides=stride, padding='same')(y)
    y = Conv2D(filters, kernel_size=3, strides=stride, padding='same')(y)
    y = BatchNormalization()(y)
    y = Activation('relu')(y)
    y = Conv2D(filters, kernel_size=3, strides=1, padding='same')(y)
    return Add()([shortcut, y])


def build_wavelet_resnet(input_shape: Tuple[int, int, int], num_classes: int, n_blocks_per_stage: int = 2):
    # input_shape = (n_scales, n_timesteps, n_channels), a CWT scalogram
    inp = Input(shape=input_shape)
    # stem downsamples the time axis 4x first, full resolution into the residual stack was too slow
    x = Conv2D(16, kernel_size=3, strides=(1, 4), padding='same')(inp)

    for stage_idx, filters in enumerate((64, 128, 256)):
        for block_idx in range(n_blocks_per_stage):
            first = block_idx == 0
            stride = 2 if (first and stage_idx > 0) else 1
            x = _resnet_block_v2(x, filters, stride=stride, first_in_stage=first)

    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    x = GlobalAveragePooling2D()(x)
    out = Dense(num_classes, activation='softmax')(x)

    model = Model(inputs=inp, outputs=out)
    model.compile(optimizer=Adam(learning_rate=0.001), loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model


def train_wavelet_resnet_from_splits(
    splits: Dict[str, Tuple[np.ndarray, np.ndarray]], subjects: List[int],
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

    print(f"[wavelet-resnet] computing CWT scalograms (train={len(X_train)}, val={len(X_val)}, test={len(X_test)} windows)", flush=True)
    Xw_train = compute_cwt_batch(X_train)
    Xw_val = compute_cwt_batch(X_val)
    Xw_test = compute_cwt_batch(X_test)

    model = build_wavelet_resnet(Xw_train.shape[1:], len(le.classes_))
    class_weights = compute_class_weight('balanced', classes=np.unique(y_train_enc), y=y_train_enc)
    cw = dict(enumerate(class_weights))

    model.fit(
        Xw_train, y_train_enc,
        validation_data=(Xw_val, y_val_enc),
        epochs=epochs, batch_size=batch_size, class_weight=cw, verbose=2,
        callbacks=[
            EarlyStopping(monitor='val_accuracy', patience=5, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3),
        ],
    )

    test_acc = model.evaluate(Xw_test, y_test_enc, verbose=0)[1]
    return model, scaler, le, float(test_acc)


# same attack loop as adaptive_impersonation_attack.py, with a CWT transform before every predict

def _score_params_wavelet(
    raw_loader, target: int, surrogates: List[int], unit, params: np.ndarray,
    model, scaler, le, victim_fs: float, max_time: float,
) -> float:
    fs, gains = _params_to_fs_gains(params)
    probs_list = []
    for impostor in surrogates:
        blocks = split_unit_blocks(raw_loader, impostor, unit, max_time=max_time)
        if blocks is None:
            continue
        chunk, orig_fs = blocks['search']
        X = _window_block_adaptive(chunk, orig_fs, fs, victim_fs, gains)
        if X.size == 0:
            continue
        n_ch = X.shape[2]
        Xs = scaler.transform(X.reshape(-1, n_ch)).reshape(X.shape)
        Xw = compute_cwt_batch(Xs)
        probs = model.predict(Xw, verbose=0)
        target_idx = le.transform([target])[0]
        probs_list.append(float(np.mean(probs[:, target_idx])))
    return float(np.mean(probs_list)) if probs_list else 0.0


def hill_climb_attack_wavelet(
    raw_loader, target: int, surrogates: List[int], unit, model, scaler, le,
    victim_fs: float, iterations: int, seed: int, max_time: float = MAX_TIME,
    gain_bounds: Tuple[float, float] = GAIN_BOUNDS,
) -> np.ndarray:
    rng = np.random.RandomState(seed)
    best_params = _identity_params(victim_fs)
    best_score = _score_params_wavelet(raw_loader, target, surrogates, unit, best_params, model, scaler, le, victim_fs, max_time)
    for _ in range(iterations):
        candidate = _propose(best_params, rng, gain_bounds)
        score = _score_params_wavelet(raw_loader, target, surrogates, unit, candidate, model, scaler, le, victim_fs, max_time)
        if score > best_score:
            best_params, best_score = candidate, score
    return best_params


def hill_climb_attack_wavelet_traced(
    raw_loader, target: int, surrogates: List[int], unit, model, scaler, le,
    victim_fs: float, iterations: int, seed: int, max_time: float = MAX_TIME,
    gain_bounds: Tuple[float, float] = GAIN_BOUNDS,
) -> Tuple[np.ndarray, List[float]]:
    rng = np.random.RandomState(seed)
    best_params = _identity_params(victim_fs)
    best_score = _score_params_wavelet(raw_loader, target, surrogates, unit, best_params, model, scaler, le, victim_fs, max_time)
    trajectory = [best_score]
    for _ in range(iterations):
        candidate = _propose(best_params, rng, gain_bounds)
        score = _score_params_wavelet(raw_loader, target, surrogates, unit, candidate, model, scaler, le, victim_fs, max_time)
        if score > best_score:
            best_params, best_score = candidate, score
        trajectory.append(best_score)
    return best_params, trajectory


def collect_genuine_scores_wavelet(model, scaler, le, splits: Dict[str, Tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    X_test, y_test = splits['test']
    n_ch = X_test.shape[2]
    Xs = scaler.transform(X_test.reshape(-1, n_ch)).reshape(X_test.shape)
    Xw = compute_cwt_batch(Xs)
    probs = model.predict(Xw, verbose=0)
    scores = []
    for i, subj in enumerate(y_test):
        idx = le.transform([subj])[0]
        scores.append(float(probs[i, idx]))
    return np.array(scores)


def collect_impostor_scores_wavelet(
    raw_loader, subjects: List[int], unit, model, scaler, le, victim_fs: float,
    target_to_params: Dict[int, np.ndarray], holdout_impostors_by_target: Dict[int, List[int]],
    max_time: float,
) -> np.ndarray:
    scores = []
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
            Xs = scaler.transform(X.reshape(-1, n_ch)).reshape(X.shape)
            Xw = compute_cwt_batch(Xs)
            probs = model.predict(Xw, verbose=0)
            idx = le.transform([target])[0]
            scores.extend(probs[:, idx].tolist())
    return np.array(scores)


# same defense loop as adversarial_training_defense.py, CWT-aware; build_augmented_splits is reused unchanged

def _score_params_self_wavelet(
    raw_loader, subj: int, fake_target: int, unit, block_name: str, params: np.ndarray,
    model, scaler, le, victim_fs: float, max_time: float,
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
    Xs = scaler.transform(X.reshape(-1, n_ch)).reshape(X.shape)
    Xw = compute_cwt_batch(Xs)
    probs = model.predict(Xw, verbose=0)
    idx = le.transform([fake_target])[0]
    return float(np.mean(probs[:, idx]))


def hill_climb_self_wavelet(
    raw_loader, subj: int, fake_target: int, unit, block_name: str,
    model, scaler, le, victim_fs: float, iterations: int, seed: int, max_time: float,
    gain_bounds: Tuple[float, float] = GAIN_BOUNDS,
) -> np.ndarray:
    rng = np.random.RandomState(seed)
    best_params = _identity_params(victim_fs)
    best_score = _score_params_self_wavelet(raw_loader, subj, fake_target, unit, block_name, best_params, model, scaler, le, victim_fs, max_time)
    for _ in range(iterations):
        candidate = _propose(best_params, rng, gain_bounds)
        score = _score_params_self_wavelet(raw_loader, subj, fake_target, unit, block_name, candidate, model, scaler, le, victim_fs, max_time)
        if score > best_score:
            best_params, best_score = candidate, score
    return best_params


def generate_adversarial_augmentation_wavelet(
    raw_loader, subjects: List[int], unit, model, scaler, le, victim_fs: float,
    k_targets: int = 2, iterations: int = 30, seed: int = SEED, max_time: float = MAX_TIME,
    gain_bounds: Tuple[float, float] = GAIN_BOUNDS,
) -> Tuple[np.ndarray, np.ndarray]:
    # raw time-series output, not CWT, so it concatenates with clean_splits['train'] like every other architecture
    aug_X, aug_y = [], []
    rng = random.Random(seed)
    for s in subjects:
        others = [t for t in subjects if t != s]
        fake_targets = rng.sample(others, min(k_targets, len(others)))
        for j, ft in enumerate(fake_targets):
            best_params = hill_climb_self_wavelet(
                raw_loader, s, ft, unit, 'train', model, scaler, le, victim_fs,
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
