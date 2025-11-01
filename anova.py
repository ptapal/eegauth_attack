import pandas as pd
import statsmodels.api as sm
from statsmodels.formula.api import ols
import os

output_directory = "results/anova/"
os.makedirs(output_directory, exist_ok=True)

datasets = [
    {"name": "EID-S", "f_s_list": [324, 324, 324], "task": None},
    {"name": "DREAMER", "f_s_list": [324, 775, 775], "task": None},
    {"name": "BED", "f_s_list": [212, 324, 100], "task": "COGNITIVE"},
    {"name": "BED", "f_s_list": [493, 493, 493], "task": "REST"},
    {"name": "BED", "f_s_list": [352, 409, 409], "task": "EYES"},
    {"name": "BED", "f_s_list": [437, 156, 100], "task": "SSVEPC"},
]

models = ["LSTM", "CNN", "CNN-LSTM"]

all_dfs = []

for ds in datasets:
    name = ds["name"]
    task = ds["task"]

    if task is None:
        df = pd.read_csv(f"results/{name}.csv")
    else:
        df = pd.read_csv(f"results/{name}/{task}.csv")
        if "Task" in df.columns:
            df = df.drop("Task", axis=1)

    df["Preprocessing"] = df["Time"].apply(lambda x: "Raw" if "Raw" in x else "Preprocessed")
    df["Time"] = df["Time"].apply(lambda x: "Default" if "df" in x else "198")

    df = df.rename(columns={"f_s": "Optimal_f_s", "Mean Accuracy": "Accuracy"})

    if "Task" not in df.columns:
        df["Task"] = task if task is not None else name

    if len(df) == len(models):
        df["Model"] = models
    else:
        df = df.reset_index(drop=True)
        repeats = len(df) // len(models)
        remainder = len(df) % len(models)
        df["Model"] = models * repeats + models[:remainder]

    all_dfs.append(df)

df_all = pd.concat(all_dfs, ignore_index=True)


anova_model = ols('Accuracy ~ C(Task) * C(Model) * C(Preprocessing)', data=df_all).fit()
anova_table = sm.stats.anova_lm(anova_model, typ=2)

anova_table.to_csv(os.path.join(output_directory, "anova_results.csv"), index=True)
