from scipy.signal import butter, filtfilt, iirnotch, hilbert, welch
import numpy as np
from scipy import signal

def apply_notch_filter(data, notch_freq, fs, quality_factor=20):
    nyq = 0.5 * fs
    freq = notch_freq / nyq
    b, a = signal.iirnotch(w0=freq, Q=quality_factor)
    filtered_data = signal.filtfilt(b, a, data)
    return filtered_data

def bandpass_filter(data, lowcut, highcut, fs, order=5):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    y = filtfilt(b, a, data)
    return y

def extract_relative_bandpower(data, fs):
    bands = {
        "delta": (0.5, 2.75),
        "theta": (3.5, 6.75),
        "low_alpha": (7.5, 9.25),
        "high_alpha": (10, 11.75),
        "low_beta": (13, 16.75),
        "high_beta": (18, 29.75),
        "low_gamma": (31, 39.75),
        "middle_gamma": (41, 49.75),
    }

    freqs, psd = welch(data, fs=fs, nperseg=fs*2) 

    total_power = np.trapz(psd[(freqs >= 0.5) & (freqs <= 50)], 
                           freqs[(freqs >= 0.5) & (freqs <= 50)])

    features = {}
    for band, (low, high) in bands.items():
        idx_band = np.logical_and(freqs >= low, freqs <= high)
        band_power = np.trapz(psd[idx_band], freqs[idx_band])
        features[band] = band_power / total_power if total_power > 0 else 0

    return features