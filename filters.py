from scipy.signal import butter, filtfilt, iirnotch, hilbert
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
