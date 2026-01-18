# -*- coding: utf-8 -*-

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline


RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)


def autolims(values, pad=0.03):
    vmin = float(min(values))
    vmax = float(max(values))
    if np.isclose(vmin, vmax):
        return max(0.0, vmin - pad), min(1.0, vmax + pad)
    low = max(0.0, vmin - pad)
    high = min(1.0, vmax + pad)
    if high - low < 0.12:
        mid = (high + low) / 2
        low = max(0.0, mid - 0.06)
        high = min(1.0, mid + 0.06)
    return low, high


def add_value_labels(ax, bars, fmt="{:.4f}"):
    for b in bars:
        h = b.get_height()
        ax.text(
            b.get_x() + b.get_width() / 2,
            h,
            fmt.format(h),
            ha="center",
            va="bottom",
            fontsize=9,
            rotation=0,
            clip_on=False,
        )


def save_barplot(labels, values, title, ylabel, filename):
    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.bar(labels, values)

    y0, y1 = autolims(values)
    ax.set_ylim(y0, y1)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=30)

    add_value_labels(ax, bars, fmt="{:.4f}")

    fig.tight_layout()
    out_path = RESULTS_DIR / filename
    fig.savefig(out_path, dpi=200)
    plt.show()
    print("Zapisano wykres:", out_path)


def mean_std_bal_acc(
    X,
    y,
    cv,
    hidden_layer_sizes,
    activation="relu",
    solver="adam",
    max_iter=800,
):
    model = Pipeline(
        steps=[
            ("scaler", MinMaxScaler()),
            (
                "mlp",
                MLPClassifier(
                    hidden_layer_sizes=hidden_layer_sizes,
                    activation=activation,
                    solver=solver,
                    random_state=1410,
                    max_iter=max_iter,
                    early_stopping=(solver in ["adam", "sgd"]),
                    n_iter_no_change=10,
                ),
            ),
        ]
    )

    scores = cross_val_score(model, X, y, cv=cv, scoring="balanced_accuracy")
    return float(scores.mean()), float(scores.std())


# ---- load + prep
df = pd.read_csv("data.csv")

for col in ["id", "Unnamed: 32"]:
    if col in df.columns:
        df = df.drop(columns=[col])

if "diagnosis" not in df.columns:
    raise ValueError("Brak kolumny 'diagnosis' w data.csv")

y = df["diagnosis"].map({"M": 0, "B": 1}).to_numpy()
X = df.drop(columns=["diagnosis"]).to_numpy()

cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=1410)

print("X shape:", X.shape, "| y shape:", y.shape)

# 8a) hidden_layer_sizes
required_hls = [(30,), (30, 30), (60,), (60, 60), (100,)]
candidate_hls = [
    (20,),
    (40,),
    (80,),
    (120,),
    (150,),
    (50, 50),
    (100, 50),
    (100, 100),
]

results_all = {}

print("\n8a) hidden_layer_sizes – balanced_accuracy")
for hls in required_hls + candidate_hls:
    mean, std = mean_std_bal_acc(X, y, cv, hls, activation="relu", solver="adam", max_iter=800)
    results_all[hls] = (mean, std)
    print(f"  {hls}: {mean:.4f} ± {std:.4f}")

best_two_extra = sorted(candidate_hls, key=lambda h: results_all[h][0], reverse=True)[:2]
final_hls_list = required_hls + best_two_extra

print("\nDwa dodatkowe (wybrane na podstawie wyników):", best_two_extra)

labels_a = [str(h) for h in final_hls_list]
means_a = [results_all[h][0] for h in final_hls_list]

save_barplot(
    labels_a,
    means_a,
    "8a) Wpływ hidden_layer_sizes na balanced_accuracy",
    "balanced_accuracy",
    "8a_hidden_layer_sizes.png",
)

best_hls = max(final_hls_list, key=lambda h: results_all[h][0])
print("\nNajlepsze hidden_layer_sizes z 8a:", best_hls, "score:", results_all[best_hls][0])

# 8b) activation (dla best_hls)
activations = ["identity", "logistic", "tanh", "relu"]
results_act = {}

print("\n8b) activation – balanced_accuracy (dla best_hls =", best_hls, ")")
for act in activations:
    mean, std = mean_std_bal_acc(X, y, cv, best_hls, activation=act, solver="adam", max_iter=1200)
    results_act[act] = (mean, std)
    print(f"  {act}: {mean:.4f} ± {std:.4f}")

labels_b = activations
means_b = [results_act[a][0] for a in activations]

save_barplot(
    labels_b,
    means_b,
    f"8b) Wpływ activation (hidden_layer_sizes={best_hls})",
    "balanced_accuracy",
    "8b_activation.png",
)

best_act = max(activations, key=lambda a: results_act[a][0])
print("\nNajlepsza activation z 8b:", best_act, "score:", results_act[best_act][0])

# 8c) solver (dla best_hls + best_act)
solvers = ["lbfgs", "sgd", "adam"]
results_solver = {}

print("\n8c) solver – balanced_accuracy (dla best_hls =", best_hls, ", best_act =", best_act, ")")
for sol in solvers:
    max_iter = 800 if sol == "lbfgs" else 1200
    mean, std = mean_std_bal_acc(X, y, cv, best_hls, activation=best_act, solver=sol, max_iter=max_iter)
    results_solver[sol] = (mean, std)
    print(f"  {sol}: {mean:.4f} ± {std:.4f}")

labels_c = solvers
means_c = [results_solver[s][0] for s in solvers]

save_barplot(
    labels_c,
    means_c,
    f"8c) Wpływ solver (hls={best_hls}, activation={best_act})",
    "balanced_accuracy",
    "8c_solver.png",
)

best_solver = max(solvers, key=lambda s: results_solver[s][0])
print("\nNajlepszy solver z 8c:", best_solver, "score:", results_solver[best_solver][0])
