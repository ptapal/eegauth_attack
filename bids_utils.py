"""Loader for the OpenNeuro ds004148 test-retest resting and cognitive state EEG dataset (BIDS/), read via MNE."""
import os
import warnings

import mne

BIDS_ROOT = "BIDS"

TARGET_CHANNELS = ["AF3", "F7", "F3", "FC5", "T7", "P7", "O1",
                    "O2", "P8", "T8", "FC6", "F4", "F8", "AF4"]

# only these two tasks have real data on disk, the rest are git-annex placeholders
TASKS = ["eyesopen", "eyesclosed"]


def subject_path(subj: int, session: int, task: str) -> str:
    sub_id = f"sub-{subj:02d}"
    ses_id = f"ses-session{session}"
    fname = f"{sub_id}_{ses_id}_task-{task}_eeg.vhdr"
    return os.path.join(BIDS_ROOT, sub_id, ses_id, "eeg", fname)


def load_task(subj: int, session: int, task: str):
    path = subject_path(subj, session, task)
    if not os.path.exists(path):
        return None, None

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw = mne.io.read_raw_brainvision(path, preload=True, verbose="ERROR")

    if not all(ch in raw.info["ch_names"] for ch in TARGET_CHANNELS):
        return None, None

    data = raw.get_data(picks=TARGET_CHANNELS) * 1e6  # V -> uV, (14, n_samples)
    sfreq = float(raw.info["sfreq"])
    return data.T, sfreq  # (n_samples, 14)
