import os

import numpy as np
import scipy.io as sio

CHO_ROOT = "Cho/gigadb-datasets/live/pub/10.5524/100001_101000/100295/mat_data"

CHO_EEG_CHANNELS = [
    "Fp1", "AF7", "AF3", "F1", "F3", "F5", "F7", "FT7", "FC5", "FC3", "FC1",
    "C1", "C3", "C5", "T7", "TP7", "CP5", "CP3", "CP1", "P1", "P3", "P5", "P7",
    "P9", "PO7", "PO3", "O1", "Iz", "Oz", "POz", "Pz", "CPz", "Fpz", "Fp2",
    "AF8", "AF4", "AFz", "Fz", "F2", "F4", "F6", "F8", "FT8", "FC6", "FC4",
    "FC2", "FCz", "Cz", "C2", "C4", "C6", "T8", "TP8", "CP6", "CP4", "CP2",
    "P2", "P4", "P6", "P8", "P10", "PO8", "PO4", "O2",
]

TARGET_CHANNELS = ["AF3", "F7", "F3", "FC5", "T7", "P7", "O1",
                    "O2", "P8", "T8", "FC6", "F4", "F8", "AF4"]
TARGET_IDX = [CHO_EEG_CHANNELS.index(ch) for ch in TARGET_CHANNELS]

SEGMENTS = ["imagery_left", "imagery_right"]


def load_subject_segment(subj: int, segment: str, max_time: float = None):
    path = os.path.join(CHO_ROOT, f"s{subj:02d}.mat")
    if not os.path.exists(path):
        return None, None

    d = sio.loadmat(path, simplify_cells=True)["eeg"]
    srate = float(d["srate"])

    raw = d[segment][:64, :]
    eeg = raw[TARGET_IDX, :].T  # (n_samples, 14)

    if max_time is not None:
        n_keep = int(round(max_time * srate))
        eeg = eeg[:n_keep, :]

    return eeg, srate
