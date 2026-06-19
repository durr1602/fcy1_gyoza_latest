#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Phenotype prediction
Created on Wed Nov 19 13:39:56 2025

@author: alicia-pageau
"""


import os
import re
import joblib
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from upsetplot import from_indicators, UpSet
from scipy.stats import randint, uniform
import matplotlib.gridspec as gridspec
from matplotlib.patches import Polygon
from scipy.stats import kruskal
import scikit_posthocs as sp

wkdir = "/home/alicia-pageau/Documents/antifungal_project/comparative_dms_fcy1/github/fcy1_gyoza_latest/ML_models/scripts/"
os.chdir(wkdir)

seed = 42

import warnings

warnings.filterwarnings("ignore")
import shap
from sklearn.model_selection import (
    train_test_split,
    RandomizedSearchCV,
    RepeatedStratifiedKFold,
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    balanced_accuracy_score,
    accuracy_score,
    classification_report,
    recall_score,
    precision_score,
    make_scorer,
    matthews_corrcoef,
)
from sklearn.metrics import (
    confusion_matrix,
    PrecisionRecallDisplay,
    precision_recall_curve,
)

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier

from imblearn.ensemble import BalancedRandomForestClassifier
from imblearn.over_sampling import SMOTE, RandomOverSampler, ADASYN
from imblearn.under_sampling import RandomUnderSampler

from tqdm.auto import tqdm

rc = {
    "font.family": "Arial",
    "font.size": 7,
    "legend.title_fontsize": 7,
    "legend.fontsize": 7,
    "axes.labelsize": 7,
    "axes.titlesize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "xtick.major.pad": 2,
    "ytick.major.pad": 2,
    "xtick.bottom": True,
    "ytick.left": True,
    "xtick.major.size": 2,
    "ytick.major.size": 2,
}

sns.set_theme(rc=rc, style="ticks")
mpl.RcParams.update(rc)

# %% Prep data - Classification model (resistant/sensitive)
# Define which species is training and which is orthologue
model_species = "SC"  # can be 'CN' or 'SC'
orthologue_species = {"CN": "SC", "SC": "CN"}[model_species.upper()]

# Load and clean the FCY1 mutation feature dataset
df = pd.read_csv("../features/FCY1_features.csv", index_col=0)
df = df.dropna(subset="label")

# Keep mapping index IDs
id_index = df[
    ["Species", "pos_alignment", "position", "wt_AA", "alt_AA", "mutation", "phenotype"]
].copy()

# Remove columns not intended as model features
data = df.drop(
    columns=[
        "position",
        "wt_AA",
        "alt_AA",
        "chain",
        "shift_CN",
        "phenotype",
        "mutation",
        "ds",
    ]
)
data = data.drop(columns=[col for col in data.columns if col.startswith("alt_")])
data = data.drop(columns=[col for col in data.columns if col.startswith("wt_")])

# Encode the target label
data["label"] = data["label"].map({"resistant": 1, "sensitive": 0})

# Train/test split the data for each species
model_df = data[data["Species"] == model_species].copy()
ortho_df = data[data["Species"] == orthologue_species].copy()

X_model = model_df.drop(columns=["label", "epistasis_label", "Species", "pos_alignment"])
X_ortho = ortho_df.drop(columns=["label", "epistasis_label", "Species", "pos_alignment"])
X_model = pd.get_dummies(X_model)
X_ortho = pd.get_dummies(X_ortho)

y_model = model_df["label"]
y_ortho = ortho_df["label"]

X_model_train, X_model_test, y_model_train, y_model_test = train_test_split(
    X_model, y_model, test_size=0.25, train_size=0.75, random_state=42
)

# %% Classification model selection

# Hyperparameter search space
param_range = [10, 1.0, 0.5, 0.1]
n_estimators = [100, 200, 400, 600]
max_features = ["sqrt", "log2", None]
max_depth = [None, 10, 15, 20, 30]
min_samples_split = [2, 5, 10, 20]
min_samples_leaf = [1, 2, 5, 10, 20]
bootstrap = [True, False]


# Pipeline for each model to test
pipe_lr = Pipeline(
    [
        ("transformation", StandardScaler()),
        ("resampling", "passthrough"),
        ("LR", LogisticRegression(random_state=seed, n_jobs=-1)),
    ]
)

pipe_dt = Pipeline(
    [
        ("transformation", StandardScaler()),
        ("resampling", "passthrough"),
        ("DT", DecisionTreeClassifier(random_state=seed)),
    ]
)

pipe_svm = Pipeline(
    [
        ("transformation", StandardScaler()),
        ("resampling", "passthrough"),
        ("SVM", SVC(random_state=seed)),
    ]
)

pipe_rf = Pipeline(
    [
        ("transformation", StandardScaler()),
        ("resampling", "passthrough"),
        ("RF", RandomForestClassifier(random_state=seed, n_jobs=-1)),
    ]
)

pipe_brf = Pipeline(
    [
        ("transformation", StandardScaler()),
        ("resampling", "passthrough"),
        ("BRF", BalancedRandomForestClassifier(random_state=seed, n_jobs=-1)),
    ]
)

pipe_xgb = Pipeline(
    [
        ("transformation", StandardScaler()),
        ("resampling", "passthrough"),
        ("XGB", XGBClassifier(random_state=seed, eval_metric="logloss", verbosity=0)),
    ]
)

pipe_cb = Pipeline(
    [
        ("transformation", StandardScaler()),
        ("resampling", "passthrough"),
        ("CB", CatBoostClassifier(random_state=seed, verbose=False)),
    ]
)

# Hyperparmeter grids
lr_param_grid = [
    {
        "LR__penalty": ["l2"],  # start simple, L2 is robust
        "LR__C": [0.01, 0.1, 1.0, 3.0],  # smaller C = stronger regularization
        "LR__solver": ["liblinear"],  # or 'saga' if you want elasticnet
        "LR__class_weight": ["balanced", None],
        "resampling": [
            "passthrough",
            SMOTE(random_state=seed, k_neighbors=3),
            RandomUnderSampler(random_state=seed),
        ],
    }
]

dt_param_grid = [
    {
        "DT__criterion": ["gini", "entropy"],
        "DT__splitter": ["best"],  # 'random' often overfits
        "DT__max_depth": [3, 5, 7, 9, 12],
        "DT__min_samples_split": [10, 20, 50],
        "DT__min_samples_leaf": [5, 10, 20, 50],
        "DT__max_features": ["sqrt", "log2"],
        "DT__class_weight": ["balanced", None],
        # Add post-pruning:
        "DT__ccp_alpha": [0.0, 0.001, 0.01, 0.05],
        "resampling": ["passthrough", RandomUnderSampler(random_state=seed)],
    }
]

svm_param_grid = [
    {
        "SVM__kernel": ["rbf", "linear"],
        "SVM__C": [0.01, 0.1, 1, 10],
        "SVM__gamma": ["scale", 0.01, 0.1],  # avoid very large gamma early on
        "SVM__class_weight": ["balanced", None],
        "resampling": [
            "passthrough",
            SMOTE(random_state=seed, k_neighbors=3),
            RandomUnderSampler(random_state=seed),
        ],
    }
]

rf_param_grid = [
    {
        "RF__n_estimators": [300, 600, 1000],
        "RF__max_depth": [None, 10, 15],  # None + min leaf regularizes
        "RF__min_samples_split": [10, 20, 50],
        "RF__min_samples_leaf": [5, 10, 20],
        "RF__max_features": ["sqrt", "log2"],
        "RF__bootstrap": [True],
        "RF__class_weight": ["balanced", None],
        "RF__oob_score": [True],  # good generalization estimate
        "resampling": ["passthrough", RandomUnderSampler(random_state=seed)],
    }
]

brf_param_grid = [
    {
        "BRF__n_estimators": [300, 600, 1000],
        "BRF__max_depth": [None, 10, 15],
        "BRF__min_samples_split": [10, 20, 50],
        "BRF__min_samples_leaf": [5, 10, 20],
        "BRF__max_features": ["sqrt", "log2"],
        "resampling": ["passthrough", RandomUnderSampler(random_state=seed)],
    }
]


xgb_param_grid = [
    {
        "XGB__n_estimators": [200, 500, 1000],
        "XGB__learning_rate": [0.02, 0.05, 0.1],
        "XGB__max_depth": [3, 4, 5, 6],
        "XGB__min_child_weight": [1, 3, 5, 10],
        "XGB__gamma": [0, 0.5, 1.0, 2.0],
        "XGB__subsample": [0.6, 0.8, 1.0],
        "XGB__colsample_bytree": [0.6, 0.8, 1.0],
        "XGB__reg_alpha": [0, 0.1, 1.0],
        "XGB__reg_lambda": [1.0, 5.0, 10.0],
        # Use built-in imbalance handling (preferred over SMOTE for boosting):
        # set XGB__scale_pos_weight ≈ (n_negative / n_positive)
        # If you don't know it ahead of time, try a small grid over plausible ratios:
        # 'XGB__scale_pos_weight': [1.0, 2.0, 5.0, 10.0],
        "resampling": ["passthrough"],
    }
]

cb_param_grid = [
    {
        "CB__depth": [4, 5, 6, 8],
        "CB__learning_rate": [0.02, 0.05, 0.1, 0.2],
        "CB__iterations": [300, 600, 1000],
        "CB__l2_leaf_reg": [3, 5, 10, 20],
        "CB__bagging_temperature": [0.0, 0.3, 0.7, 1.0],
        "CB__random_strength": [1e-9, 0.01, 0.1, 0.5],
        # Prefer built-in class weights over external oversampling for boosting:
        # 'CB__class_weights': [{0:1, 1:w_pos}]  # if you know the ratio
        "resampling": ["passthrough"],
    }
]


# Randomized search parameters
scoring = make_scorer(matthews_corrcoef)
scoring = {
    "MCC": make_scorer(matthews_corrcoef),
    "BalancedAccuracy": make_scorer(balanced_accuracy_score),
    "Precision": make_scorer(precision_score, average="binary", zero_division=0),
    "Recall": make_scorer(recall_score, average="binary", zero_division=0),
}
refit = "MCC"
n_splits = 5
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42)
n_iter = 200

lr_grid_search = RandomizedSearchCV(
    estimator=pipe_lr,
    param_distributions=lr_param_grid,
    refit=refit,
    scoring=scoring,
    cv=cv,
    n_iter=n_iter,
)

dt_grid_search = RandomizedSearchCV(
    estimator=pipe_dt,
    param_distributions=dt_param_grid,
    refit=refit,
    scoring=scoring,
    cv=cv,
    n_iter=n_iter,
    n_jobs=-1,
)

svm_grid_search = RandomizedSearchCV(
    estimator=pipe_svm,
    param_distributions=svm_param_grid,
    refit=refit,
    scoring=scoring,
    cv=cv,
    n_iter=n_iter,
    n_jobs=-1,
)

rf_grid_search = RandomizedSearchCV(
    estimator=pipe_rf,
    param_distributions=rf_param_grid,
    refit=refit,
    scoring=scoring,
    cv=cv,
    n_iter=n_iter,
    n_jobs=-1,
)

brf_grid_search = RandomizedSearchCV(
    estimator=pipe_brf,
    param_distributions=brf_param_grid,
    refit=refit,
    scoring=scoring,
    cv=cv,
    n_iter=n_iter,
    n_jobs=-1,
)

xgb_grid_search = RandomizedSearchCV(
    estimator=pipe_xgb,
    param_distributions=xgb_param_grid,
    scoring=scoring,
    refit=refit,
    cv=cv,
    n_iter=n_iter,
    n_jobs=-1,
)

cb_grid_search = RandomizedSearchCV(
    estimator=pipe_cb,
    param_distributions=cb_param_grid,
    scoring=scoring,
    refit=refit,
    cv=cv,
    n_iter=n_iter,
    n_jobs=-1,
)

# Define model search objects and names
# grids = [brf_grid_search]
# grid_dict = {0: 'Random Forest'}
grids = [
    lr_grid_search,
    dt_grid_search,
    svm_grid_search,
    rf_grid_search,
    brf_grid_search,
    xgb_grid_search,
]  # ,cb_grid_search]
grid_dict = {
    0: "Logistic Regression",
    1: "Decision Tree",
    2: "SVM",
    3: "Random Forest",
    4: "Balanced Random Forest",
    5: "XGBoost",
    # 6: 'CatBoost'
}

# Train all models
for pipe in tqdm(grids, desc="Modèles (grid searches)"):
    pipe.fit(X_model_train, y_model_train)


# Evaluate models
# Training set → to check for overfitting
# Test set → held-out validation to estimate generalization
# Orthologue dataset → tests cross-species generalization
def compute_mcc(model, X, y):
    y_pred = model.predict(X)
    return matthews_corrcoef(y, y_pred)


def compute_balacc(model, X, y):
    y_pred = model.predict(X)
    return balanced_accuracy_score(y, y_pred)


def compute_precision(model, X, y):
    y_pred = model.predict(X)
    return precision_score(y, y_pred)


def compute_recall(model, X, y):
    y_pred = model.predict(X)
    return recall_score(y, y_pred)


results = []

for i, search in enumerate(grids):
    model_name = grid_dict[i]
    best_model = search.best_estimator_

    # Overall metrics (train/test/orthologue)
    overall_metrics = {
        "Model": model_name,
        "Train MCC": compute_mcc(best_model, X_model_train, y_model_train),
        "Test MCC": compute_mcc(best_model, X_model_test, y_model_test),
        "Orthologue MCC": compute_mcc(best_model, X_ortho, y_ortho),
        "Train BalancedAccuracy": compute_balacc(
            best_model, X_model_train, y_model_train
        ),
        "Test BalancedAccuracy": compute_balacc(best_model, X_model_test, y_model_test),
        "Orthologue BalancedAccuracy": compute_balacc(best_model, X_ortho, y_ortho),
        "Train Precision": compute_precision(best_model, X_model_train, y_model_train),
        "Test Precision": compute_precision(best_model, X_model_test, y_model_test),
        "Orthologue Precision": compute_precision(best_model, X_ortho, y_ortho),
        "Train Recall": compute_recall(best_model, X_model_train, y_model_train),
        "Test Recall": compute_recall(best_model, X_model_test, y_model_test),
        "Orthologue Recall": compute_recall(best_model, X_ortho, y_ortho),
        "Best Params": search.best_params_,
    }

    # Per-fold CV metrics for the best parameters
    cv_results = pd.DataFrame(search.cv_results_)
    best_idx = search.best_index_

    fold_metrics = {
        col: cv_results.loc[best_idx, col]
        for col in cv_results.columns
        if col.startswith("split") and ("test" in col)
    }

    # Merge overall metrics and fold metrics
    metrics = {**overall_metrics, **fold_metrics}
    results.append(metrics)

# Convert to DataFrame
results_df = pd.DataFrame(results)

overall = results_df.melt(
    id_vars=["Model"],
    value_vars=[
        c for c in results_df.columns if c.startswith(("Train", "Test", "Orthologue"))
    ],
    var_name="dataset_metric",
    value_name="score",
)
overall[["Dataset", "Metric"]] = overall["dataset_metric"].str.split(
    " ", n=1, expand=True
)
overall = overall.drop(columns="dataset_metric")
overall_pivot = overall.pivot_table(
    index=["Model", "Metric"], columns="Dataset", values="score"
).reset_index()

splits = results_df.melt(
    id_vars=["Model", "Best Params"],
    value_vars=[c for c in results_df.columns if c.startswith("split")],
    var_name="split_metric",
    value_name="Fold Score",
)
splits[["Fold", "Metric"]] = splits["split_metric"].str.extract(r"split(\d+)_test_(.+)")
splits = splits.drop(columns="split_metric")

results_df_long = splits.merge(overall_pivot, on=["Model", "Metric"], how="left")
results_df_long.to_csv(f"../ML_metrics_phenotype_prediction_{model_species}_model.csv")
best_idx = np.argmax([compute_recall(model, X_ortho, y_ortho) for model in grids])
best_model = grids[
    best_idx
].best_estimator_  # already refit on full training set by default
print(f"Selected best model: {grid_dict[best_idx]}")
joblib.dump(best_model, f"best_model_{model_species}.joblib")


# %% Plot metrics
results_df_long = pd.read_csv(f"../ML_metrics_phenotype_prediction_{model_species}_model.csv")

def plot_box_by_metric(df, *, col_wrap=2, height=8, aspect=1.5, savepath=None):
    """
    Boxplots of CV fold scores across models, faceted by metric.

    Expects columns: ['Model', 'Fold Score', 'Fold', 'Metric'].
    """
    required = {"Model", "Fold Score", "Fold", "Metric"}
    if not required.issubset(df.columns):
        raise ValueError(f"df must contain columns: {required}")

    g = sns.catplot(
        data=df,
        x="Model",
        y="Fold Score",
        col="Metric",
        kind="box",
        col_wrap=col_wrap,
        height=height,
        aspect=aspect,
        sharey=False,
    )
    g.set_axis_labels("", "Score (per fold)")
    for ax in g.axes.flatten():
        ax.tick_params(axis="x", rotation=45)
        ax.set_ylim(0.6, 1)
        for label in ax.get_xticklabels():
            label.set_ha("right")
    plt.tight_layout()
    if savepath:
        plt.savefig(savepath, dpi=300, bbox_inches="tight")


def plot_heatmap(df, dataset="Fold Score", savepath=None):
    """
    Heatmap of mean CV fold score per (Metric × Model).

    Expects columns: ['Model', 'Fold Score', 'Metric'].
    """
    required = {"Model", "Fold Score", "Metric"}
    if not required.issubset(df.columns):
        raise ValueError(f"df must contain columns: {required}")

    pivot = df.groupby(["Metric", "Model"], as_index=False)[dataset].mean()
    table = pivot.pivot(index="Metric", columns="Model", values=dataset)

    plt.figure(figsize=(max(16, 1.2 * table.shape[1]), max(12, 0.8 * table.shape[0])))
    ax = sns.heatmap(table, cmap="viridis", annot=True, fmt=".3f", vmax=1, vmin=0)
    ax.set_xlabel("Model")
    ax.set_ylabel("Score")
    plt.tight_layout()
    if savepath:
        plt.savefig(savepath, dpi=300, bbox_inches="tight")


# Boxplot across CV folds
plot_box_by_metric(
    results_df_long,
    savepath=f"../figures/boxplots_metrics_phenotype_prediction_{model_species}.svg",
)

# Heatmap of mean fold scores
plot_heatmap(
    results_df_long,
    savepath=f"../figures/heatmaps_means_metrics_phenotype_prediction_{model_species}.svg",
)

# Heatmap train, test, orthologue
plot_heatmap(
    results_df_long,
    dataset="Train",
    savepath=f"../figures/heatmaps_train_metrics_epistasis_prediction_{model_species}.svg",
)
plot_heatmap(
    results_df_long,
    dataset="Test",
    savepath=f"../figures/heatmaps_test_metrics_epistasis_prediction_{model_species}.svg",
)
plot_heatmap(
    results_df_long,
    dataset="Orthologue",
    savepath=f"../figures/heatmaps_ortho_metrics_epistasis_prediction_{model_species}.svg",
)


# %% Best model performance analysis
best_model = joblib.load(f"../best_model_{model_species}.joblib")

custom_green = LinearSegmentedColormap.from_list("custom_green", ["#F7F7F7", "#1B7837"])
custom_purple = LinearSegmentedColormap.from_list(
    "custom_green", ["#F7F7F7", "#762A83"]
)

if model_species == "SC":
    model_species_color = custom_green
    orthologue_species_color = custom_purple
elif model_species == "CN":
    model_species_color = custom_purple
    orthologue_species_color = custom_green

## Predict phenotype probabilities
# Training set
pred_train = best_model.predict(X_model_train)
proba_train = best_model.predict_proba(X_model_train)

# Test set
pred_test = best_model.predict(X_model_test)
proba_test = best_model.predict_proba(X_model_test)

# Orthologue set
pred_ortho = best_model.predict(X_ortho)
proba_ortho = best_model.predict_proba(X_ortho)

# Print performance metrics
print(
    "Accuracy on train set: %0.2f %%"
    % (100 * accuracy_score(y_model_train, pred_train))
)
print(
    "Accuracy on test set: %0.2f %%" 
    % (100 * accuracy_score(y_model_test, pred_test))
)
print(
    "Accuracy on orthologue set: %0.2f %%" 
    % (100 * accuracy_score(y_ortho, pred_ortho))
)

print(
    "Balanced accuracy on train set: %0.2f %%"
    % (100 * balanced_accuracy_score(y_model_train, pred_train))
)
print(
    "Balanced accuracy on test set: %0.2f %%"
    % (100 * balanced_accuracy_score(y_model_test, pred_test))
)
print(
    "Balanced accuracy on orthologue set: %0.2f %%"
    % (100 * balanced_accuracy_score(y_ortho, pred_ortho))
)

print(
      "Recall on train set: %0.2f %%" 
      % (100 * recall_score(y_model_train, pred_train))
)
print(
      "Recall on test set: %0.2f %%" 
      % (100 * recall_score(y_model_test, pred_test))
)
print(
    "Recall on orthologue set: %0.2f %%"
    % (100 * balanced_accuracy_score(y_ortho, pred_ortho))
)

print(
    "Precision on train set: %0.2f %%"
    % (100 * precision_score(y_model_train, pred_train))
)
print(
    "Precision on test set: %0.2f %%" 
    % (100 * precision_score(y_model_test, pred_test))
)
print(
    "Precision on orthologue set: %0.2f %%"
    % (100 * precision_score(y_ortho, pred_ortho))
)

print(classification_report(y_model_train, pred_train))
print(classification_report(y_model_test, pred_test))
print(classification_report(y_ortho, pred_ortho))

## Compute confusion matrix
# Training set
cm_train = confusion_matrix(y_model_train, pred_train)

categories = ["Sensitive", "Resistant"]
fig, ax = plt.subplots(1, 1, figsize=(3, 3))
sns.heatmap(
    cm_train,
    annot=True,
    cmap=model_species_color,
    fmt="",
    xticklabels=categories,
    yticklabels=categories,
    cbar=False,
    annot_kws={"size": 10},
)
plt.ylabel("DMS label")
plt.xlabel("Predicted label")
plt.savefig(
    f"../figures/confusion_matrix_train_{model_species}.svg", dpi=300, bbox_inches="tight"
)
plt.close(fig)

# Test set
cm_test = confusion_matrix(y_model_test, pred_test)

categories = ["Sensitive", "Resistant"]
fig, ax = plt.subplots(1, 1, figsize=(3, 3))
sns.heatmap(
    cm_test,
    annot=True,
    cmap=model_species_color,
    fmt="",
    xticklabels=categories,
    yticklabels=categories,
    cbar=False,
    annot_kws={"size": 10},
)
plt.ylabel("DMS label")
plt.xlabel("Predicted label")
plt.savefig(
    f"../figures/confusion_matrix_test_{model_species}.svg", dpi=300, bbox_inches="tight"
)
plt.close(fig)

# Orthologue set
cm_ortho = confusion_matrix(y_ortho, pred_ortho)

categories = ["Sensitive", "Resistant"]
fig, ax = plt.subplots(1, 1, figsize=(3, 3))
sns.heatmap(
    cm_ortho,
    annot=True,
    cmap=orthologue_species_color,
    fmt="",
    xticklabels=categories,
    yticklabels=categories,
    cbar=False,
    annot_kws={"size": 10},
)
plt.ylabel("DMS label")
plt.xlabel("Predicted label")
plt.savefig(
    f"../figures/confusion_matrix_pred_{orthologue_species}.svg",
    dpi=300,
    bbox_inches="tight",
)
plt.close(fig)

## Plot precision-recall curve for the testing set
fig, ax = plt.subplots(1, 1, figsize=(3, 3))
precision, recall, _ = precision_recall_curve(y_model_test, proba_test[:, 1])
display = PrecisionRecallDisplay.from_predictions(
    y_model_test,
    proba_test[:, 1],
    name="Balanced Random Forest",
    plot_chance_level=True,
    ax=ax,
)
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.savefig(
    f"../figures/precision_recall_curve_{model_species}_model.svg",
    dpi=300,
    bbox_inches="tight",
)
plt.close(fig)


## Compute Shap values
# Test set
shap.initjs()
X_scaled = pd.DataFrame(
    best_model.named_steps["transformation"].transform(X_model_test),
    columns=X_model_test.columns,
    index=X_model_test.index,
)
X_scaled.rename(
    columns={
        "ddG_stability_HM": "ddG (stability)",
        "esm_score": "ESM score",
        "gemme": "GEMME",
    },
    inplace=True,
)
explainer = shap.Explainer(best_model.named_steps[list(best_model.named_steps)[-1]])
shap_values = explainer(X_scaled)

fig, ax = plt.subplots(1, 1, figsize=(6, 3))
shap.plots.beeswarm(
    shap_values[..., 1],
    max_display=4,
    ax=ax,
    show=False,
    plot_size=None,
    group_remaining_features=False,
)
plt.xlabel("SHAP value")
plt.savefig(
    f"../figures/shap_values_{model_species}_model.svg", dpi=300, bbox_inches="tight"
)
plt.close()

# Orthologue set
shap.initjs()
X_ortho_scaled = pd.DataFrame(
    best_model.named_steps["transformation"].transform(X_ortho),
    columns=X_ortho.columns,
    index=X_ortho.index,
)
explainer = shap.Explainer(best_model.named_steps[list(best_model.named_steps)[-1]])
shap_values_ortho = explainer(X_ortho_scaled)
shap.plots.beeswarm(
    shap_values_ortho[..., 1], max_display=4, group_remaining_features=False
)


# %% Add model results (predictions, probabilities, and confusion flags) to features dataframe
best_model = joblib.load(f"../best_model_{model_species}.joblib")

## Model species dataset
model_df = model_df.copy()
model_df["dataset"] = "train"
model_df.loc[X_model_test.index, "dataset"] = "test"
pred = best_model.predict(X_model)
proba = best_model.predict_proba(X_model)

# Add predicted labels
model_df[f"predicted_label_{model_species}_model"] = pred
model_df[f"predicted_label_{model_species}_model"] = model_df[
    f"predicted_label_{model_species}_model"
].map({1: "resistant", 0: "sensitive"})
model_df["label"] = model_df["label"].map({1: "resistant", 0: "sensitive"})

# Add a column to flag missclassified samples
model_df[f"prediction_{model_species}_model"] = "classified"
missclassified_pos = np.where(pred != y_model.to_numpy().ravel())[0]
missclassified_index = model_df.index[missclassified_pos]
model_df.loc[missclassified_index, f"prediction_{model_species}_model"] = (
    "missclassified"
)

# Add predicted probabilities per class
for class_idx in range(proba.shape[1]):
    model_df[f"prob_class_{class_idx}_{model_species}_model"] = proba[:, class_idx]

# Add confusion matrix flags
conditions = [
    (model_df["label"] == "resistant")
    & (
        model_df[f"predicted_label_{model_species}_model"] == "resistant"
    ),  # True Resistant
    (model_df["label"] == "sensitive")
    & (
        model_df[f"predicted_label_{model_species}_model"] == "sensitive"
    ),  # True Sensitive
    (model_df["label"] == "resistant")
    & (
        model_df[f"predicted_label_{model_species}_model"] == "sensitive"
    ),  # False Sensitive
    (model_df["label"] == "sensitive")
    & (
        model_df[f"predicted_label_{model_species}_model"] == "resistant"
    ),  # False Resistant
]
labels = ["TR", "TS", "FS", "FR"]
model_df[f"confusion_matrix_{model_species}_model"] = np.select(
    conditions, labels, default="unknown"
)


## Orthologue dataset
ortho_df = ortho_df.copy()
pred_ortho = best_model.predict(X_ortho)
proba_ortho = best_model.predict_proba(X_ortho)

# Add predicted labels and probabilities
ortho_df[f"predicted_label_{model_species}_model"] = pred_ortho
ortho_df[f"predicted_label_{model_species}_model"] = ortho_df[
    f"predicted_label_{model_species}_model"
].map({1: "resistant", 0: "sensitive"})
ortho_df["label"] = ortho_df["label"].map({1: "resistant", 0: "sensitive"})

# Add a column to flag missclassified samples
ortho_df[f"prediction_{model_species}_model"] = "classified"
missclassified_pos = np.where(pred_ortho != y_ortho.to_numpy().ravel())[0]
missclassified_index = ortho_df.index[missclassified_pos]
ortho_df.loc[missclassified_index, f"prediction_{model_species}_model"] = (
    "missclassified"
)

# Add predicted probabilities per class
for class_idx in range(proba_ortho.shape[1]):
    ortho_df[f"prob_class_{class_idx}_{model_species}_model"] = proba_ortho[
        :, class_idx
    ]

# Add confusion matrix flags
conditions = [
    (ortho_df["label"] == "resistant")
    & (ortho_df[f"predicted_label_{model_species}_model"] == "resistant"),
    (ortho_df["label"] == "sensitive")
    & (ortho_df[f"predicted_label_{model_species}_model"] == "sensitive"),
    (ortho_df["label"] == "resistant")
    & (ortho_df[f"predicted_label_{model_species}_model"] == "sensitive"),
    (ortho_df["label"] == "sensitive")
    & (ortho_df[f"predicted_label_{model_species}_model"] == "resistant"),
]
ortho_df[f"confusion_matrix_{model_species}_model"] = np.select(
    conditions, labels, default="unknown"
)


## Merge model and ortho back into a single DataFrame
data = pd.concat([model_df, ortho_df], axis=0).reset_index(drop=True)
common_cols = data.columns.intersection(df.columns)
data = (
    pd.merge(data, df.assign(_idx=df.index), on=list(common_cols))
      .set_index("_idx")
      .sort_index()
)
data.to_csv(f"../FCY1_{model_species}_model_results.csv")


# %% Analyse model result vs epistasis
data = pd.read_csv(f"../FCY1_{model_species}_model_results.csv")
data = data[
    (data["Species"] == f"{orthologue_species}")
]

# Perform chi-square test
from scipy.stats import chi2_contingency

contingency_table = pd.crosstab(
    data[f"prediction_{model_species}_model"], data["epistasis_label"]
)
chi2, p, dof, expected = chi2_contingency(contingency_table)
print(contingency_table)
print(f"Chi-square statistic: {chi2}")
print(f"P-value: {p}")

# Normalize the contingency table by rows to get proportions
proportion_table = contingency_table.div(contingency_table.sum(axis=1), axis=0)

# Epistatic variant proportion stacked bar plot
fig, ax = plt.subplots(1, 1, figsize=(3, 3), dpi=300)
proportion_table.plot(kind="bar", stacked=True, color=["#BBBBBB", "#4477AA"], ax=ax)
plt.xticks(rotation=0)
ax.set_xticklabels(["Classified", "Mislassified"])
plt.ylabel("Proportion")
plt.xlabel(None)
plt.legend(title="Epistasis", bbox_to_anchor=(1, 1), frameon=False)
plt.ylim(0, 1)
plt.savefig(
    f"../figures/proportion_{model_species}_model.svg", dpi=300, bbox_inches="tight"
)
plt.savefig(
    f"../figures/proportion_{model_species}_model.png", dpi=300, bbox_inches="tight"
)
plt.close(fig)

# Violin plot selection coeff
# Check stat diff between groups
groups = [
    data.loc[
        data[f"confusion_matrix_{model_species}_model"] == g,
        "phenotype",
    ].dropna()
    for g in ["TS", "FR", "TR", "FS"]
]

H, p = kruskal(*groups)

print(f"Kruskal-Wallis H={H:.2f}, p={p:.2e}")


posthoc = sp.posthoc_dunn(
    data,
    val_col="phenotype",
    group_col=f"confusion_matrix_{model_species}_model",
    p_adjust="holm",
)

print(posthoc)

fig, ax = plt.subplots(1, 1, figsize=(3, 3), dpi=300)

sns.violinplot(
    data=data,
    x=f"confusion_matrix_{model_species}_model",
    y="phenotype",
    palette=["darkgray", "red"],
    alpha=0.7,
    cut=0,
    ax=ax,
    order=["TS", "FR", "TR", "FS"],
)

sns.boxplot(
    data=data,
    x=f"confusion_matrix_{model_species}_model",
    y="phenotype",
    width=0.2,
    showcaps=True,
    boxprops={"facecolor": "white"},
    showfliers=False,
    ax=ax,
    order=["TS", "FR", "TR", "FS"],
)

letters = {
    "TS": "a",
    "FR": "b",
    "TR": "c",
    "FS": "d",
}

for i, group in enumerate(["TS", "FR", "TR", "FS"]):
    ymax = data.loc[
        data[f"confusion_matrix_{model_species}_model"] == group,
        "phenotype",
    ].max()

    ax.text(i, ymax + 0.025, letters[group], ha='center')
    
ax.axhline(y=0.55, linewidth=0.5, linestyle="--", color="black")
ax.set_xticklabels(
    ["True Sensitive", "False Resistant", "True Resistant", "False Sensitive"]
)
plt.xticks(rotation=45, ha="right", rotation_mode="anchor")
plt.xlabel("Prediction outcome")
plt.ylabel("Selection coefficient")
plt.savefig(f"../figures/violin_s_{model_species}_model.svg", dpi=300, bbox_inches="tight")
plt.savefig(f"../figures/violin_s_{model_species}_model.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close(fig)

# Violin plot Shit CN
fig, ax = plt.subplots(1, 1, figsize=(3, 3), dpi=300)
sns.violinplot(
    data=data,
    x=f"confusion_matrix_{model_species}_model",
    y="shift_CN",
    alpha=0.5,
    ax=ax,
    order=["TS", "FR", "TR", "FS"],
)

sns.stripplot(
    data=data,
    x=f"confusion_matrix_{model_species}_model",
    y="shift_CN",
    hue="epistasis_label",
    palette=["#BBBBBB", "#4477AA"],
    alpha=0.7,
    ax=ax,
    edgecolor="gray",
    linewidth=0.5,
    order=["TS", "FR", "TR", "FS"],
)
ax.axhline(y=0.62, linewidth=0.5, linestyle="--", color="black")
ax.axhline(y=-0.62, linewidth=0.5, linestyle="--", color="black")
ax.set_xticklabels(
    ["True Sensitive", "False Resistant", "True Resistant", "False Sensitive"]
)
plt.xticks(rotation=45, ha="right", rotation_mode="anchor")
plt.xlabel("Prediction outcome")
plt.ylabel("Shift CN")
plt.savefig(
    f"../figures/violin_shiftCN_{model_species}_model.svg", dpi=300, bbox_inches="tight"
)
plt.savefig(
    f"../figures/violin_shiftCN_{model_species}_model.png", dpi=300, bbox_inches="tight"
)
plt.show()
plt.close(fig)


# Upset plot
upset_data = data[
    ["epistasis_label", f"prediction_{model_species}_model", "phenotype", "label"]
].copy()
upset_data[f"prediction_{model_species}_model"] = upset_data[
    f"prediction_{model_species}_model"
].map({"classified": True, "missclassified": False})
upset_data["epistasis_label"] = upset_data["epistasis_label"].map(
    {"yes": True, "no": False}
)
upset_data["label"] = upset_data["label"].map({"resistant": True, "sensitive": False})
upset_data = upset_data.rename(
    columns={
        "epistasis_label": "Epistatic",
        f"prediction_{model_species}_model": "Classified",
        "label": "Resistant",
    }
)
upset_data = upset_data.dropna(subset=["Epistatic", "Classified"])

indicators = ["Epistatic", "Classified"]#, "Resistant"]
series = from_indicators(indicators=indicators, data=upset_data)

fig = plt.figure(dpi=300)
up = UpSet(series, show_counts=True)
up.plot(fig=fig)
plt.savefig(
    f"../figures/upset_{model_species}_model.svg", dpi=300, bbox_inches="tight"
)
plt.savefig(
    f"../figures/upset_{model_species}_model.png", dpi=300, bbox_inches="tight"
)
plt.show()
plt.close(fig)

# %% Create extended figure panel ML model
best_model = joblib.load(f"../best_model_{model_species}.joblib")

custom_green = LinearSegmentedColormap.from_list("custom_green", ["#F7F7F7", "#1B7837"])
custom_purple = LinearSegmentedColormap.from_list(
    "custom_green", ["#F7F7F7", "#762A83"]
)
if model_species == "SC":
    model_species_color = custom_green
    orthologue_species_color = custom_purple
elif model_species == "CN":
    model_species_color = custom_purple
    orthologue_species_color = custom_green

## Predict phenotype probabilities
# Test set
pred_test = best_model.predict(X_model_test)
proba_test = best_model.predict_proba(X_model_test)
acc_test = accuracy_score(y_model_test, pred_test)
prec_test = precision_score(y_model_test, pred_test)
rec_test = recall_score(y_model_test, pred_test)
cm_test = confusion_matrix(y_model_test, pred_test)

# Orthologue set
pred_ortho = best_model.predict(X_ortho)
proba_ortho = best_model.predict_proba(X_ortho)
acc_ortho = accuracy_score(y_ortho, pred_ortho)
prec_ortho = precision_score(y_ortho, pred_ortho)
rec_ortho = recall_score(y_ortho, pred_ortho)
cm_ortho = confusion_matrix(y_ortho, pred_ortho)


## Compute shap values
X_scaled = pd.DataFrame(
    best_model.named_steps["transformation"].transform(X_model_test),
    columns=X_model_test.columns,
    index=X_model_test.index,
)
X_scaled.rename(
    columns={"ddG_stability_HM": "ddG", "esm_score": "ESM", "gemme": "GEMME"},
    inplace=True,
)
explainer = shap.Explainer(best_model.named_steps[list(best_model.named_steps)[-1]])
shap_values = explainer(X_scaled)

# ----------------------------
# Create figure panel
# ----------------------------
fig = plt.figure(figsize=(7, 5), dpi=300)

# GridSpec: 2 rows, 3 columns
gs = fig.add_gridspec(2, 3, height_ratios=[1.2, 1], width_ratios=[1, 1, 1])

# ---------- Panel A: Test confusion matrix ----------
axA = fig.add_subplot(gs[0, 0])
sns.heatmap(
    cm_test,
    annot=True,
    cmap=model_species_color,
    fmt="",
    xticklabels=["Sensitive", "Resistant"],
    yticklabels=["Sensitive", "Resistant"],
    cbar=False,
    ax=axA,
)
axA.set_ylabel("DMS label")
axA.set_xlabel("Predicted")
axA.text(-0.25, 1.10, "a", transform=axA.transAxes, weight="bold")
axA.text(
    0.5,
    1.20,
    f"Accuracy = {acc_test:.2f}\nPrecision = {prec_test:.2f}\nRecall = {rec_test:.2f}",
    ha="center",
    va="top",
    transform=axA.transAxes,
)

# ---------- Panel B: Orthologue confusion matrix ----------
axB = fig.add_subplot(gs[0, 1])
sns.heatmap(
    cm_ortho,
    annot=True,
    cmap=orthologue_species_color,
    fmt="",
    xticklabels=["Sensitive", "Resistant"],
    yticklabels=["Sensitive", "Resistant"],
    cbar=False,
    ax=axB,
)
axB.set_ylabel("DMS label")
axB.set_xlabel("Predicted")
axB.text(-0.25, 1.10, "b", transform=axB.transAxes, weight="bold")
axB.text(
    0.5,
    1.20,
    f"Accuracy = {acc_ortho:.2f}\nPrecision = {prec_ortho:.2f}\nRecall = {rec_ortho:.2f}",
    ha="center",
    va="top",
    transform=axB.transAxes,
)

# ---------- Panel C: PrecisionRecall curve ----------
axC = fig.add_subplot(gs[0, 2])
PrecisionRecallDisplay.from_predictions(
    y_model_test, proba_test[:, 1], name="Balanced RF", plot_chance_level=True, ax=axC
)
axC.set_xlabel("Recall")
axC.set_ylabel("Precision")
axC.text(-0.25, 1.10, "c", transform=axC.transAxes, weight="bold")


# ---------- Panel D: SHAP values (full width bottom row) ----------
axD = fig.add_subplot(gs[1, :])
plt.sca(axD)
axD.set_box_aspect(0.375)
shap.plots.beeswarm(
    shap_values[..., 1],
    max_display=4,
    ax=axD,
    show=False,
    plot_size=None,
    group_remaining_features=False,
)
cbar = fig.axes[-1]
cbar.set_ylabel(cbar.get_ylabel(), fontsize=7)
cbar.tick_params(labelsize=7)

axD.tick_params(axis="y", labelsize=7)
axD.tick_params(axis="x", labelsize=7)

axD.set_xlabel("SHAP value", fontsize=7)
axD.text(-0.20, 1.05, "d", transform=axD.transAxes, weight="bold")

plt.tight_layout()
plt.savefig(f"../expended_fig_{model_species}_model.svg", dpi=300, bbox_inches="tight")
plt.savefig(f"../expended_fig_{model_species}_model.png", dpi=300, bbox_inches="tight")
plt.show()


# %% Create the overall supp figure epistasis
fig = plt.figure(figsize=(7, 3), dpi=300)
gs = gridspec.GridSpec(1, 3, width_ratios=[1, 1, 1.5], wspace=0.4)

# ----------------------
# PANEL A  Stacked bar
# ----------------------
axA = fig.add_subplot(gs[0, 0])
proportion_table.plot(kind="bar", stacked=True, color=["#BBBBBB", "#4477AA"], ax=axA)
axA.set_xticks([0, 1])
axA.set_xticklabels(["Classified", "Misclassified"], rotation=0)
axA.set_ylabel("Proportion")
axA.set_xlabel(None)
axA.legend(
    title="Epistasis",
    frameon=False,
    bbox_to_anchor=(0.5, 1.15),
    loc="upper center",
    ncol=2,
)
axA.set_ylim(0, 1)
axA.text(-0.25, 1.05, "a", transform=axA.transAxes, weight="bold")

# ----------------------
# PANEL B  UpSet plot empty space
# ----------------------
sub_gs = gs[0, 1].subgridspec(1, 1)
axB = fig.add_subplot(sub_gs[0])

axB.axis("off")  # hide the blank axis
axB.text(-0.35, 1.05, "b", transform=axB.transAxes, weight="bold", va="bottom")


# ----------------------
# PANEL C  Violin + strip
# ----------------------
axC = fig.add_subplot(gs[0, 2])
sns.violinplot(
    data=data,
    x=f"confusion_matrix_{model_species}_model",
    y="phenotype",
    palette=["darkgray", "red"],
    alpha=0.5,
    linewidth=0.5,
    cut = 0,
    ax=axC,
    order=["TS", "FR", "TR", "FS"],
)
sns.boxplot(
    data=data,
    x=f"confusion_matrix_{model_species}_model",
    y="phenotype",
    width=0.2,
    showcaps=True,
    boxprops={"facecolor": "white"},
    showfliers=False,
    ax=ax,
    order=["TS", "FR", "TR", "FS"],
)

letters = {
    "TS": "a",
    "FR": "b",
    "TR": "c",
    "FS": "d",
}

for i, group in enumerate(["TS", "FR", "TR", "FS"]):
    ymax = data.loc[
        data[f"confusion_matrix_{model_species}_model"] == group,
        "phenotype",
    ].max()

    axC.text(i, ymax + 0.025, letters[group], ha='center')
    
if orthologue_species == "CN":
    axC.axhline(y=0.555, linewidth=0.5, linestyle="--", color="black")
elif orthologue_species == "SC":
    axC.axhline(y=0.724, linewidth=0.5, linestyle="--", color="black")
axC.set_xlabel("Prediction outcome")
axC.set_ylabel("Selection coefficient")
axC.text(-0.25, 1.05, "c", transform=axC.transAxes, weight="bold")

plt.tight_layout()
plt.savefig(
    f"../supp_fig_epistasis_ortho_sp_{model_species}_model.svg",
    dpi=300,
    bbox_inches="tight",
)
plt.savefig(
    f"../supp_fig_epistasis_ortho_sp_{model_species}_model.png",
    dpi=300,
    bbox_inches="tight",
)
plt.show()

# %% SHAP plot selected mutant
best_model = joblib.load(f"../best_model_{model_species}.joblib")
data = pd.read_csv(f"../FCY1_{model_species}_model_results.csv", index_col=0)
ortho_df = data[data['Species']==f"{orthologue_species}"]

def get_selected_mutant_index(id_index, positions, alt_AA, species):
    df = pd.DataFrame({"position": positions, "alt_AA": alt_AA, "Species": species})

    return ( 
        id_index.reset_index()
        .merge(df, on=["position", "alt_AA", "Species"], how="inner")["index"]
        .tolist()
    )

selected_mutant_CN_index = get_selected_mutant_index(
    id_index,
    positions=[17, 42, 43, 82, 95, 152],
    alt_AA=["G", "N", "N", "Y", "D", "P"],
    species="CN",
)

selected_mutant_SC_index = get_selected_mutant_index(
    id_index, 
    positions=[14, 43, 71, 96], 
    alt_AA=["F", "S", "L", "A"], 
    species="SC"
)


def shap_like_waterfall(
    base_value,
    shap_values,
    feature_values,
    feature_names,
    max_display=5,
    title=None,
    ax=None
):
    # Sort features by importance
    idx_sorted = np.argsort(np.abs(shap_values))[::-1]

    # Top features
    top_idx = idx_sorted[:max_display]
    rest_idx = idx_sorted[max_display:]

    top_vals = shap_values[top_idx]
    rest_val = shap_values[rest_idx].sum()

    top_names = feature_names[top_idx]
    top_feat_vals = feature_values.iloc[top_idx]

    labels = [f"{v:.3g} = {n}" for v, n in zip(top_feat_vals, top_names)]

    # Add "other features"
    if len(rest_idx) > 0:
        top_vals = np.append(top_vals, rest_val)
        labels.append(f"{len(rest_idx)} other features")

    # Reverse for SHAP-style vertical order
    top_vals = top_vals[::-1]
    labels = labels[::-1]

    # Colors
    pos_color = "#FF0051"
    neg_color = "#008BFB"

    # Build cumulative from base
    starts = []
    current = base_value
    for val in top_vals:
        starts.append(current)
        current += val

    final_value = current
    
    #### Start plotting ####
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 4))

    # set title
    if title is not None:
        ax.set_title(title, pad = 15)
    
    # ✅ Arrow-like bar and values labels
    bar_height = 0.8
    for i, (val, start) in enumerate(zip(top_vals, starts)):
        color = pos_color if val > 0 else neg_color
    
        y = i
        x0 = start
        x1 = start + val
        width = abs(val)
        
        x_range = ax.get_xlim()[1] - ax.get_xlim()[0]
        threshold = 0.06 * x_range# Threshold: when bar is "too small"
        
        max_head_length = 0.015
        head_length = min(max_head_length, width)

        
        # ✅ Arrow-like bar
        if val > 0:
            # Arrow pointing RIGHT
            verts = [
                (x0, y - bar_height/2),
                (x1 - head_length, y - bar_height/2),
                (x1, y),
                (x1 - head_length, y + bar_height/2),
                (x0, y + bar_height/2)
            ]
        else:
            # Arrow pointing LEFT
            verts = [
                (x0, y - bar_height/2),
                (x1 + head_length, y - bar_height/2),
                (x1, y),
                (x1 + head_length, y + bar_height/2),
                (x0, y + bar_height/2)
            ]
    
        poly = Polygon(verts, closed=True, facecolor=color, edgecolor="none")
        ax.add_patch(poly)
        
        # ✅ Value label
        sign = "+" if val > 0 else "-"
        label = f"{sign} {abs(val):.2f}"

        if width > threshold:
            # ✅ label INSIDE
            ax.text(
                (x0 + x1) / 2,
                y,
                label,
                ha="center",
                va="center",
                color="white",
                #fontsize=10
            )
        else:
            # ✅ label OUTSIDE (same color as bar)
            offset = 0.015 * x_range
    
            if val > 0:
                xpos = x1 + offset
                ha = "left"
            else:
                xpos = x1 - offset
                ha = "right"
    
            ax.text(
                xpos,
                y,
                label,
                ha=ha,
                va="center",
                color=color,
                #fontsize=10
            )
    
    # Horizontal dashed line
    for y in range(len(top_vals)):
        ax.hlines(
            y,
            *ax.get_xlim(),
            colors="gray",
            linestyles=(0, (1, 3)),
            linewidth=0.8,
            alpha=0.4,
            zorder=0
        )
    
    # Final value dotted line
    ax.axvline(final_value, color="gray", linestyle="dashed", linewidth=1)
    ax.text(
        final_value,
        ax.get_ylim()[1] - 0.1,
        r"$f(x)$" + f" = {final_value:.2f}",
        ha="center"#, fontsize=10
    )
    
    # Base value label
    ax.set_xlabel(f"$E[f(X)]$ = {base_value:.1f}")#, fontsize=10)
    
    # Axis formatting
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-0.5, len(top_vals) - 0.5)
    ax.set_xlim(0,1)
    ax.set_xticks(np.arange(0, 1.01, 0.1))
    #ax.tick_params(axis='both', labelsize=10)

    return ax

# SHAP
shap.initjs()
X_ortho_scaled = pd.DataFrame(
    best_model.named_steps["transformation"].transform(X_ortho),
    columns=X_ortho.columns,
    index=X_ortho.index,
)
X_ortho_scaled.rename(
    columns={"ddG_stability_HM": "ddG", "esm_score": "ESM", "gemme": "GEMME"},
    inplace=True,
)
explainer = shap.Explainer(best_model.named_steps[list(best_model.named_steps)[-1]])
shap_values_ortho = explainer(X_ortho_scaled)


if orthologue_species == "CN":
    selected_mutant_index = selected_mutant_CN_index
elif orthologue_species == "SC":
    selected_mutant_index = selected_mutant_SC_index

for idx in selected_mutant_index:
    # Retrieve mutation details
    wt_AA = id_index.loc[idx, "wt_AA"]
    position = id_index.loc[idx, "position"]
    alt_AA = id_index.loc[idx, "alt_AA"]
    label = ortho_df.loc[idx, "label"]
    prediction = ortho_df.loc[idx, f"prediction_{model_species}_model"]

    # Create the title
    mutation_title = (
        f"Mutation: {wt_AA}{position}{alt_AA} | {prediction}\nTrue label : {label}"
    )

    # Generate SHAP waterfall plot
    row_pos = X_ortho_scaled.index.get_loc(idx)

    # shap.waterfall_plot(
    #     shap.Explanation(
    #         values=shap_values_ortho.values[row_pos, :, 1],
    #         base_values=explainer.expected_value[1],
    #         data=X_ortho.iloc[row_pos, :],
    #         feature_names=X_ortho.columns,
    #     ), max_display=5
    # )
    
    shap_like_waterfall(
        base_value=explainer.expected_value[1],
        shap_values=shap_values_ortho.values[row_pos, :, 1],
        feature_values=X_ortho.iloc[row_pos, :],
        feature_names=X_ortho_scaled.columns,
        max_display=4,
        title=mutation_title
    )
    plt.show()

# ---------------------------------------------
# Create supp figure panel shap waterfall plot
# ---------------------------------------------
selected_ids = [selected_mutant_index[2], selected_mutant_index[5]]
fig, axes = plt.subplots(2, 1, figsize=(7, 5), dpi=300)
for ax, idx, panel_label in zip(axes, selected_ids, ["a","b"]):

    wt_AA = id_index.loc[idx, "wt_AA"]
    position = id_index.loc[idx, "position"]
    alt_AA = id_index.loc[idx, "alt_AA"]
    label = ortho_df.loc[idx, "label"]
    prediction = ortho_df.loc[idx, f"prediction_{model_species}_model"]

    mutation_title = (
        f"Mutation: {wt_AA}{position}{alt_AA} | {prediction}\nTrue label: {label}"
    )

    row_pos = X_ortho_scaled.index.get_loc(idx)

    shap_like_waterfall(
        base_value=explainer.expected_value[1],
        shap_values=shap_values_ortho.values[row_pos, :, 1],
        feature_values=X_ortho.iloc[row_pos, :],
        feature_names=X_ortho_scaled.columns,
        max_display=4,
        title=None,
        ax=ax
    )
    ax.text(-0.2, 1, panel_label, transform=ax.transAxes, weight="bold")
    
    ticks = ax.get_xticks()
    labels = []
    for t in ticks:
        if np.isclose(t, 0.0):
            labels.append("Sensitive")
        elif np.isclose(t, 1.0):
            labels.append("Resistant")
        else:
            labels.append(f"{t:.1f}")
    ax.set_xticklabels(labels)
    
axes[0].tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)
axes[0].spines['bottom'].set_visible(False)
axes[0].set_xlabel("")
plt.tight_layout()
plt.savefig(
    "../supp_fig_shap_waterfall.svg",
    dpi=300,
    bbox_inches="tight",
)
plt.savefig(
    "../supp_fig_shap_waterfall.png",
    dpi=300,
    bbox_inches="tight",
)
plt.show()