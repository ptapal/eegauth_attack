from operator import le
import numpy as np
import os
import random, tensorflow as tf
import pandas as pd
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Bidirectional, LSTM, Dense, Dropout, SpatialDropout1D, BatchNormalization
from tensorflow.keras.layers import Conv1D, MaxPooling1D, GlobalAveragePooling1D, InputLayer, Flatten, TimeDistributed
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.layers import LeakyReLU
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping
from sklearn.utils.class_weight import compute_class_weight
from filters import bandpass_filter, apply_notch_filter
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedShuffleSplit
import matplotlib.pyplot as plt
from hybrid import build_cnn_lstm_model

print("import complete")

folder = 'results/preproc-BED'
dataset_name = 'BED'
os.makedirs(folder, exist_ok=True)

SEED = 42
os.environ['PYTHONHASHSEED'] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)
os.environ['TF_DETERMINISTIC_OPS'] = '1'
print("seeds set")

fss = [250]
tasks = ['SSVEPC']
models = ['LSTM', 'CNN-LSTM', 'CNN']
times = ['Preproc_df', 'Preproc_198']
results = []

def load_preprocessed_data(fs, max_time, task_type, subjects=8, window_size=3000, overlap=0.75):  
    X, y = [], []
    base_path = "data/BED"  

    for subj in range(1, subjects + 1):
        subject_path = os.path.join(base_path, f"S{subj}")
        if not os.path.exists(subject_path):
            print(f"Skipping missing subject: S{subj}")
            continue

        sessions = sorted([s for s in os.listdir(subject_path) if os.path.isdir(os.path.join(subject_path, s))])
        if not sessions:
            continue
        session = sessions[0]  # only first session
        session_path = os.path.join(subject_path, session, "tasks")

        task_file = os.path.join(session_path, f"{task_type}.csv")
        if not os.path.exists(task_file):
            continue

        try:
            df = pd.read_csv(task_file)

            if "timestamp" not in df.columns:
                print(f"No timestamp column in {task_file}, skipping")
                continue

            if max_time is not None:
                df = df[df["timestamp"] <= max_time]

            eeg = df.drop(['timestamp'], axis=1, errors='ignore').values
            eeg = eeg - np.mean(eeg, axis=0)  

            step = int(window_size * (1 - overlap))
            for i in range(0, len(eeg) - window_size, step):
                window = eeg[i:i + window_size, :]

                filtered_window = np.zeros_like(window)
                for ch in range(window.shape[1]):
                    ch_data = window[:, ch]
                    ch_data = apply_notch_filter(ch_data, notch_freq=50, fs=fs)
                    ch_data = bandpass_filter(ch_data, lowcut=1, highcut=40, fs=fs)
                    filtered_window[:, ch] = ch_data

                X.append(filtered_window)
                y.append(subj)

                if np.random.rand() > 0.5:
                    noise = np.random.normal(0, 0.02, filtered_window.shape)
                    X.append(filtered_window + noise)
                    y.append(subj)

        except Exception as e:
            print(f"Error processing S{subj}/{task_file}: {str(e)}")
            continue

    return np.array(X), np.array(y)

def load_raw_data(max_time, subjects=8, window_size=3000, overlap=0.75):
    X, y = [], []
    base_path = "data/DREAMER"
    trial_files = [f"STIMULI_trial_{str(i).zfill(2)}.csv" for i in range(1, 2)]  # change to 19 for all sessions
    
    for subj in range(1, subjects+1):
        subject_path = os.path.join(base_path, f"S{subj}")
        if not os.path.exists(subject_path):
            print(f"Skipping missing subject: S{subj}")
            continue
            
        for trial_file in trial_files:
            file_path = os.path.join(subject_path, trial_file)
            if not os.path.exists(file_path):
                continue 
                
            try:
                df = pd.read_csv(file_path)
                if 'Time_sec' not in df.columns:
                    continue

                if max_time is not None: 
                    df = df[df['Time_sec'] <= max_time]    
                eeg = df.drop('Time_sec', axis=1).values
                
                step = int(window_size * (1 - overlap))
                for i in range(0, len(eeg) - window_size, step):
                    window = eeg[i:i+window_size]
                    X.append(window)
                    y.append(subj)
                    
                    if np.random.rand() > 0.5:
                        X.append(window + np.random.normal(0, 0.02, window.shape))
                        y.append(subj)
                        
            except Exception as e:
                print(f"Error processing S{subj}/{trial_file}: {str(e)}")
                continue
                
    return np.array(X), np.array(y)

def load_data(task_type, fs, time):
    '''
    if time == 'Raw_df':
        return load_raw_data(max_time=None)
    '''
    if time == 'Preproc_df':
        return load_preprocessed_data(fs, None, task_type)
        '''
    elif time == 'Raw_198':
        return load_raw_data(max_time=198)
        '''
    elif time == 'Preproc_198':
        return load_preprocessed_data(fs, 198, task_type)

def compute_model(fs, time, model_name, n_splits=5):

    X, y = load_data(task_type, fs, time)
    le = LabelEncoder()
    y = le.fit_transform(y)

    sss = StratifiedShuffleSplit(n_splits=n_splits, test_size=2*len(le.classes_), random_state=SEED)
    accuracies = []

    for train_index, test_index in sss.split(X, y):
        X_train, X_test = X[train_index], X[test_index]
        y_train, y_test = y[train_index], y[test_index]

        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train.reshape(-1, X_train.shape[-1])).reshape(X_train.shape)
        X_test = scaler.transform(X_test.reshape(-1, X_test.shape[-1])).reshape(X_test.shape)

        # choose model
        if model_name == 'LSTM':
            model = Sequential([
                Bidirectional(LSTM(128, return_sequences=True, input_shape=(X_train.shape[1], X_train.shape[2]))),
                Dropout(0.5),
                BatchNormalization(),
                Bidirectional(LSTM(64)),
                Dropout(0.3),
                Dense(32, activation='relu'),
                Dense(len(le.classes_), activation='softmax')
            ])
        elif model_name == 'CNN':
            model = Sequential([
                Conv1D(32, kernel_size=5, strides=2, padding='same', input_shape=(X_train.shape[1], X_train.shape[2])),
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
                Dense(len(le.classes_), activation='softmax')
            ])
        else:
            input_shape = (X_train.shape[1], X_train.shape[2]) 
            num_classes = len(le.classes_)
            model = build_cnn_lstm_model(input_shape, num_classes)

        class_weights = compute_class_weight(class_weight='balanced', classes=np.unique(y_train), y=y_train)
        class_weight_dict = dict(enumerate(class_weights))

        optimizer = Adam(learning_rate=0.001)
        model.compile(optimizer=optimizer,
                      loss='sparse_categorical_crossentropy',
                      metrics=['accuracy'])

        callbacks = [
            EarlyStopping(monitor='val_accuracy', patience=10, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3)
        ]

        model.fit(
            X_train, y_train,
            epochs=40,
            batch_size=32,
            validation_data=(X_test, y_test),
            class_weight=class_weight_dict,
            callbacks=callbacks,
            verbose=0
        )

        y_pred = np.argmax(model.predict(X_test), axis=1)
        acc = np.mean(y_pred == y_test)
        accuracies.append(acc)

    # summarise
    mean_acc = np.mean(accuracies)
    std_acc = np.std(accuracies)
    print(f"{model_name} Accuracy: {mean_acc:.2%} ± {std_acc:.2%}")

    return mean_acc, std_acc

for task_type in tasks:
    for fs in fss:
        for model in models:
            for time in times:
                mean_acc, std_acc = compute_model(fs, time, model)
                results.append([fs, time, model, mean_acc, std_acc])

    results = pd.DataFrame(results, columns=["f_s", "Time", "Model", "Mean Accuracy", "Std Accuracy"])
    results.to_csv(f"{folder}/preproc-fs-{task_type}.csv", index=False)