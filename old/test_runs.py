"""
Quick baseline sanity check (not the full binary search): evaluate the CNN
model once at a fixed, representative fs=128Hz for each new dataset, using
all available subjects, with reduced n_splits for speed. Mirrors the
paper's "preprocessed sampling rate" baseline measurement (Section 3.1),
just to get a general sense of achievable accuracy before committing to
the full multi-day binary-search runs (cho_f_s.py / bids_f_s.py).
"""
import os
import pandas as pd

OUT = "results/test_run_baseline.csv"
os.makedirs("results", exist_ok=True)
if not os.path.exists(OUT):
    pd.DataFrame(columns=['Dataset', 'Task', 'Model', 'fs', 'Mean_Accuracy', 'Std']).to_csv(OUT, index=False)

print("\n=== Cho: MOTOR_IMAGERY (52 subjects), CNN @ 128 Hz ===")
from cho_f_s import evaluate_fs as cho_evaluate_fs
_, _, mean_acc, std_acc = cho_evaluate_fs(target_fs=128.0, model_type='CNN', n_splits=3)
pd.DataFrame([['Cho', 'MOTOR_IMAGERY', 'CNN', 128.0, mean_acc, std_acc]],
             columns=['Dataset', 'Task', 'Model', 'fs', 'Mean_Accuracy', 'Std']) \
    .to_csv(OUT, mode='a', header=False, index=False)

print("\n=== BIDS: eyesopen+eyesclosed (60 subjects), CNN @ 128 Hz ===")
from bids_f_s import evaluate_fs as bids_evaluate_fs
_, _, mean_acc, std_acc = bids_evaluate_fs(target_fs=128.0, model_type='CNN', n_splits=3,
                                            tasks=['eyesopen', 'eyesclosed'])
pd.DataFrame([['BIDS', 'eyesopen+eyesclosed', 'CNN', 128.0, mean_acc, std_acc]],
             columns=['Dataset', 'Task', 'Model', 'fs', 'Mean_Accuracy', 'Std']) \
    .to_csv(OUT, mode='a', header=False, index=False)

print(f"\nDone. Results in {OUT}")
