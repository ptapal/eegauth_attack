import os
import random

import numpy as np
import tensorflow as tf

SEED = 42
os.environ['PYTHONHASHSEED'] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)
os.environ['TF_DETERMINISTIC_OPS'] = '1'
tf.config.experimental.enable_op_determinism()

VICTIM_FS = 128.0
WINDOW_SEC = 3.0
OVERLAP = 0.75
MAX_TIME = 150.0

FIVE_WAY_FRACTIONS = [('train', 0.4), ('val', 0.15), ('test', 0.15), ('search', 0.15), ('holdout', 0.15)]

DATASET_UNITS = {
    'BED': ['s1', 's2', 's3'],
    'DREAMER': ['STIMULI_trial_01', 'STIMULI_trial_02', 'STIMULI_trial_03'],
    'BIDS': [1, 2, 3],
    'CHO': ['imagery_left', 'imagery_right'],
}

N_CHANNELS = 14
FS_BOUNDS = (100.0, 1000.0)
FS_STEP = 60.0
GAIN_STEP = 0.08

GAIN_BOUNDS = (0.6, 1.4)
DATASET_GAIN_BOUNDS = {
    'BED': (0.5, 1.5),
    'DREAMER': (0.5, 1.5),
    'BIDS': (0.9, 1.1),
    'CHO': (0.9, 1.1),
}

DEFAULT_ITERATIONS = 30
DEFAULT_SURROGATE_POOL_SIZE = 10
DEFAULT_HOLDOUT_POOL_SIZE = 18
DEFAULT_N_SEEDS = 5
N_BOOTSTRAP = 5000

AR_ORDER = 10
BANDS = {'alpha': (10, 13), 'beta': (13, 30), 'gamma': (30, 50)}
N_SEGMENTS = 5
SEGMENT_MS = 200

N_SCALES = 31
WAVELET = 'morl'
