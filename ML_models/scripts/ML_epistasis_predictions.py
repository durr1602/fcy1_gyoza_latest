#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jan 27 14:48:25 2026

@author: alicia-pageau
"""

import os
import re
import joblib
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import randint, uniform

wkdir = '/home/alicia-pageau/Documents/antifungal_project/comparative_dms_fcy1/github/fcy1_gyoza_latest/ML_models/'
os.chdir(wkdir)

seed = 42

import warnings                                        
warnings.filterwarnings('ignore')
import shap
from sklearn.model_selection import train_test_split, RandomizedSearchCV, RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler
#from sklearn.pipeline import Pipeline
from sklearn.metrics import balanced_accuracy_score, classification_report, recall_score, precision_score, make_scorer, matthews_corrcoef
from sklearn.metrics import confusion_matrix, PrecisionRecallDisplay, precision_recall_curve

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier

from imblearn.pipeline import Pipeline
from imblearn.ensemble import BalancedRandomForestClassifier
from imblearn.over_sampling import SMOTE, RandomOverSampler, ADASYN
from imblearn.under_sampling import RandomUnderSampler

#%% Prep data - Epistasis model

# Load and clean the FCY1 mutation feature dataset
df = pd.read_csv(f"{wkdir}/features/FCY1_features.csv", index_col=0)
df = df.dropna() # important for most ML models

# Focus on diff between species
value_cols = ['esm_score', 'ddG_stability_HM', 'gemme', 'aa_freq',
       'conservation', 'RSA', ' buriedness (angstrom)', 'min_dist_to_ZN']
order = ('CN', 'SC')

wide = df.pivot_table(index=['alt_AA', 'pos_alignment'], columns='Species', values=value_cols, aggfunc='first').dropna()
diffs = wide.xs(order[0], axis=1, level=1).sub(wide.xs(order[1], axis=1, level=1))
diffs.columns = [f"{c}_diff" for c in diffs.columns]
diffs = diffs.reset_index()

wide = df.pivot_table(index=['alt_AA', 'pos_alignment'], columns='Species', values='label', aggfunc='first').dropna()
epistasis = np.where(wide['SC'].eq(wide['CN']),'no', 'yes')
diffs['epistasis'] = epistasis

# data = df[['alt_AA', 'pos_alignment','proportion_contact_conserved', 
#            'site type', 'fdr_epistasis', 'label']]
# data = data.groupby(['alt_AA', 'pos_alignment']).first().reset_index()
# data = pd.merge(data, diffs).drop(columns=['alt_AA']).dropna()

# Remove columns not intended as model features
data = pd.merge(df, diffs, how = 'left').dropna()
data = data.drop(columns=['position', 'wt_AA', 'alt_AA', 'chain', 'shift_CN', 'phenotype', 'mutation'])
data = data.drop(columns=[col for col in data.columns if col.startswith("alt_")])
data = data.drop(columns=[col for col in data.columns if col.startswith("wt_")])
data = data.drop(columns=[col for col in data.columns if col.startswith("delta_")])

# Encode the target label
data['fdr_epistasis'] = data['fdr_epistasis'].map({'yes': 1, 'no': 0})
data['epistasis'] = data['epistasis'].map({'yes': 1, 'no': 0})

# Train/test split the data
X = data.drop(columns=['label','fdr_epistasis','epistasis','pos_alignment'])#'Species'
X = pd.get_dummies(X)
y = data['fdr_epistasis']

X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.25, random_state=42)

## Class imbalance plot
label_map = {1: "Epistatic", 0: "Non-epistatic"}
labels = y_train.map(label_map)

# Compute counts and percentages
counts = labels.value_counts()
perc = (counts / counts.sum() * 100).round(0).astype(int)

df_plot = (
    pd.DataFrame({
        "Class": counts.index,
        "Count": counts.values,
        "Percent": perc.values
    })
)

sns.set(style="whitegrid", context="talk")
plt.figure(figsize=(6, 4), dpi=300)
ax = sns.barplot(
    data=df_plot,
    x="Class",
    y="Count",
)

# Show % class proportion above bars
for i, row in df_plot.iterrows():
    ax.text(
        i,
        row["Count"],
        f"{row['Percent']}%",
        ha="center", va="bottom",
        fontsize=12,
        weight="bold",
        color="black",
        fontstyle="normal"
    )

ax.set_xlabel("")
ax.set_ylabel("Number of variants")
sns.despine()
plt.tight_layout()
plt.show()

#%% Epistasis classification model selection

# Hyperparameter search space
param_range = [10, 1.0, 0.5, 0.1]
n_estimators = [100, 200, 400, 600]
max_features = ['sqrt','log2', None]
max_depth = [None, 10, 15, 20, 30]
min_samples_split = [2, 5, 10, 20]
min_samples_leaf = [1, 2, 5, 10, 20]
bootstrap = [True, False]


# Pipeline for each model to test
pipe_lr = Pipeline([("transformation", StandardScaler()),
                    ('resampling', 'passthrough'),
                      ('LR', LogisticRegression(random_state=seed, n_jobs=-1))])

pipe_dt = Pipeline([("transformation", StandardScaler()),
                    ('resampling', 'passthrough'),
                    ('DT', DecisionTreeClassifier(random_state=seed))])

pipe_svm = Pipeline([("transformation", StandardScaler()),
                     ('resampling', 'passthrough'),
                    ('SVM', SVC(random_state=seed))])

pipe_rf = Pipeline([("transformation", StandardScaler()),
                    ('resampling', 'passthrough'),
                    ('RF', RandomForestClassifier(random_state=seed, n_jobs=-1))])

pipe_brf = Pipeline([("transformation", StandardScaler()),
                    ('resampling', 'passthrough'),
                     ('BRF', BalancedRandomForestClassifier(random_state=seed, n_jobs=-1))])

pipe_xgb = Pipeline([("transformation", StandardScaler()),
                     ('resampling', 'passthrough'),
                     ('XGB', XGBClassifier(random_state=seed, eval_metric='logloss'))])

pipe_cb = Pipeline([("transformation", StandardScaler()),
                     ('resampling', 'passthrough'),
                     ('CB', CatBoostClassifier(random_state=seed))])

# Hyperparmeter grids
lr_param_grid = [{
    'LR__penalty': ['l2'],                        # start simple, L2 is robust
    'LR__C': [0.01, 0.1, 1.0, 3.0],               # smaller C = stronger regularization
    'LR__solver': ['liblinear'],                  # or 'saga' if you want elasticnet
    'LR__class_weight': ['balanced', None],
    'resampling': ['passthrough',
                   SMOTE(random_state=seed, k_neighbors=3),
                   RandomUnderSampler(random_state=seed)]
}]

dt_param_grid = [{
    'DT__criterion': ['gini', 'entropy'],
    'DT__splitter': ['best'],                     # 'random' often overfits
    'DT__max_depth': [3, 5, 7, 9, 12],
    'DT__min_samples_split': [10, 20, 50],
    'DT__min_samples_leaf': [5, 10, 20, 50],
    'DT__max_features': ['sqrt', 'log2'],
    'DT__class_weight': ['balanced', None],
    # Add post-pruning:
    'DT__ccp_alpha': [0.0, 0.001, 0.01, 0.05],
    'resampling': ['passthrough', RandomUnderSampler(random_state=seed)]
}]

svm_param_grid = [{
    'SVM__kernel': ['rbf', 'linear'],
    'SVM__C': [0.01, 0.1, 1, 10],
    'SVM__gamma': ['scale', 0.01, 0.1],           # avoid very large gamma early on
    'SVM__class_weight': ['balanced', None],
    'resampling': ['passthrough',
                   SMOTE(random_state=seed, k_neighbors=3),
                   RandomUnderSampler(random_state=seed)]
}]

rf_param_grid = [{
    'RF__n_estimators': [300, 600, 1000],
    'RF__max_depth': [None, 10, 15],              # None + min leaf regularizes
    'RF__min_samples_split': [10, 20, 50],
    'RF__min_samples_leaf': [5, 10, 20],
    'RF__max_features': ['sqrt', 'log2'],
    'RF__bootstrap': [True],
    'RF__class_weight': ['balanced', None],
    'RF__oob_score': [True],                      # good generalization estimate
    'resampling': ['passthrough', RandomUnderSampler(random_state=seed)]
}]

brf_param_grid = [{
    'BRF__n_estimators': [300, 600, 1000],
    'BRF__max_depth': [None, 10, 15],
    'BRF__min_samples_split': [10, 20, 50],
    'BRF__min_samples_leaf': [5, 10, 20],
    'BRF__max_features': ['sqrt', 'log2'],
    'resampling': ['passthrough', RandomUnderSampler(random_state=seed)]
}]



xgb_param_grid = [{
    'XGB__n_estimators': [200, 500, 1000],
    'XGB__learning_rate': [0.02, 0.05, 0.1],
    'XGB__max_depth': [3, 4, 5, 6],
    'XGB__min_child_weight': [1, 3, 5, 10],
    'XGB__gamma': [0, 0.5, 1.0, 2.0],
    'XGB__subsample': [0.6, 0.8, 1.0],
    'XGB__colsample_bytree': [0.6, 0.8, 1.0],
    'XGB__reg_alpha': [0, 0.1, 1.0],
    'XGB__reg_lambda': [1.0, 5.0, 10.0],
    # Use built-in imbalance handling (preferred over SMOTE for boosting):
    # set XGB__scale_pos_weight ≈ (n_negative / n_positive)
    # If you don't know it ahead of time, try a small grid over plausible ratios:
    # 'XGB__scale_pos_weight': [1.0, 2.0, 5.0, 10.0],
    'resampling': ['passthrough']
}]

cb_param_grid = [{
    'CB__depth': [4, 5, 6, 8],
    'CB__learning_rate': [0.02, 0.05, 0.1, 0.2],
    'CB__iterations': [300, 600, 1000],
    'CB__l2_leaf_reg': [3, 5, 10, 20],
    'CB__bagging_temperature': [0.0, 0.3, 0.7, 1.0],
    'CB__random_strength': [1e-9, 0.01, 0.1, 0.5],
    # Prefer built-in class weights over external oversampling for boosting:
    # 'CB__class_weights': [{0:1, 1:w_pos}]  # if you know the ratio
    'resampling': ['passthrough']
}]


# Randomized search parameters
scoring = make_scorer(matthews_corrcoef)
scoring = {
    'MCC': make_scorer(matthews_corrcoef),
    'BalancedAccuracy': make_scorer(balanced_accuracy_score),
    'Precision': make_scorer(precision_score, average='binary', zero_division=0),
    'Recall': make_scorer(recall_score, average='binary', zero_division=0)
}
refit = 'MCC'
n_splits = 5
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42)
n_iter = 200

lr_grid_search = RandomizedSearchCV(estimator=pipe_lr,
        param_distributions = lr_param_grid, refit=refit,
        scoring=scoring, cv=cv, n_iter = n_iter)

dt_grid_search = RandomizedSearchCV(estimator=pipe_dt,
        param_distributions = dt_param_grid, refit=refit,
        scoring=scoring, cv=cv, n_iter = n_iter, n_jobs=-1)

svm_grid_search = RandomizedSearchCV(estimator=pipe_svm,
        param_distributions =svm_param_grid, refit=refit,
        scoring=scoring, cv=cv, n_iter = n_iter, n_jobs=-1)

rf_grid_search = RandomizedSearchCV(estimator=pipe_rf,
        param_distributions =rf_param_grid, refit=refit,
        scoring=scoring, cv=cv, n_iter = n_iter, n_jobs=-1)

brf_grid_search = RandomizedSearchCV(estimator=pipe_brf,
         param_distributions = brf_param_grid, refit=refit,
         scoring=scoring, cv=cv, n_iter = n_iter, n_jobs=-1)

xgb_grid_search = RandomizedSearchCV(estimator=pipe_xgb,
        param_distributions=xgb_param_grid,
        scoring=scoring, refit=refit,
        cv=cv, n_iter=n_iter, n_jobs=-1)

cb_grid_search = RandomizedSearchCV(estimator=pipe_cb,
        param_distributions = cb_param_grid,
        scoring=scoring, refit=refit,
        cv=cv, n_iter = n_iter, n_jobs=-1)

# Define model search objects and names
# grids = [brf_grid_search]
# grid_dict = {0: 'Random Forest'}
grids = [lr_grid_search, dt_grid_search, svm_grid_search,rf_grid_search,brf_grid_search,xgb_grid_search,cb_grid_search]
grid_dict = {0: 'Logistic Regression', 
               1: 'Decision Tree',
               2: 'SVM',
               3: 'Random Forest',  
               4: 'Balanced Random Forest',
               5: 'XGBoost',
               6: 'CatBoost'}

# Train all models on CN training data
for pipe in grids:
    pipe.fit(X_train, y_train)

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
        'Model': model_name,
        'Train MCC': compute_mcc(best_model, X_train, y_train),
        'Test MCC': compute_mcc(best_model, X_test, y_test),
        'Train BalancedAccuracy': compute_balacc(best_model, X_train, y_train),
        'Test BalancedAccuracy': compute_balacc(best_model, X_test, y_test),
        'Train Precision': compute_precision(best_model, X_train, y_train),
        'Test Precision': compute_precision(best_model, X_test, y_test),
        'Train Recall': compute_recall(best_model, X_train, y_train),
        'Test Recall': compute_recall(best_model, X_test, y_test),
        'Best Params': search.best_params_
    }

    
    # Per-fold CV metrics for the best parameters
    cv_results = pd.DataFrame(search.cv_results_)
    best_idx = search.best_index_
    
    fold_metrics = {
        col: cv_results.loc[best_idx, col]
        for col in cv_results.columns
        if col.startswith('split') and ('test' in col)
    }

    # Merge overall metrics and fold metrics
    metrics = {**overall_metrics, **fold_metrics}
    results.append(metrics)

# Convert to DataFrame
results_df = pd.DataFrame(results)

overall = results_df.melt(
    id_vars=['Model'],
    value_vars=[c for c in results_df.columns if c.startswith(('Train', 'Test', 'Orthologue'))],
    var_name='dataset_metric',
    value_name='score'
)
overall[['Dataset', 'Metric']] = overall['dataset_metric'].str.split(' ', n=1, expand=True)
overall = overall.drop(columns='dataset_metric')
overall_pivot = overall.pivot_table(
    index=['Model', 'Metric'],
    columns='Dataset',
    values='score'
).reset_index()

splits = results_df.melt(
    id_vars=['Model', 'Best Params'],
    value_vars=[c for c in results_df.columns if c.startswith('split')],
    var_name='split_metric',
    value_name='Fold Score'
)
splits[['Fold', 'Metric']] = splits['split_metric'].str.extract(r'split(\d+)_test_(.+)')
splits = splits.drop(columns='split_metric')

results_df_long = splits.merge(overall_pivot, on=['Model', 'Metric'], how='left')
results_df_long.to_csv('ML_metrics_epistasis_prediction_model.csv')
#best_idx = np.argmax([compute_recall(model, X_test, y_test) for model in grids])
#best_idx = np.argmax([compute_mcc(model, X_train, y_train) for model in grids])
best_model = grids[best_idx].best_estimator_ # already refit on full training set by default
print(f"Selected best model: {grid_dict[best_idx]}")
#joblib.dump(best_model, f"best_model_epistasis.joblib")

#%% Plot metrics
def plot_box_by_metric(df, *, col_wrap=2, height=8, aspect=1.5, savepath=None):
    """
    Boxplots of CV fold scores across models, faceted by metric.

    Expects columns: ['Model', 'Fold Score', 'Fold', 'Metric'].
    """
    required = {'Model', 'Fold Score', 'Fold', 'Metric'}
    if not required.issubset(df.columns):
        raise ValueError(f"df must contain columns: {required}")

    g = sns.catplot(
        data=df,
        x='Model', y='Fold Score',
        col='Metric',
        kind='box',
        col_wrap=col_wrap,
        height=height, aspect=aspect,
        sharey=False
    )
    g.set_axis_labels("", "Score (per fold)")
    for ax in g.axes.flatten():
        ax.tick_params(axis='x', rotation=45)
        ax.set_ylim(0,1)
        for label in ax.get_xticklabels():
                label.set_ha('right')
    plt.tight_layout()
    if savepath:
        plt.savefig(savepath, dpi=300, bbox_inches='tight')

def plot_heatmap_means(df, *, fmt='.3f', cmap='viridis', annot=True, savepath=None):
    """
    Heatmap of mean CV fold score per (Metric × Model).

    Expects columns: ['Model', 'Fold Score', 'Metric'].
    """
    required = {'Model', 'Fold Score', 'Metric'}
    if not required.issubset(df.columns):
        raise ValueError(f"df must contain columns: {required}")

    pivot = (df
             .groupby(['Metric', 'Model'], as_index=False)['Fold Score']
             .mean())
    table = pivot.pivot(index='Metric', columns='Model', values='Fold Score')

    plt.figure(figsize=(max(16, 1.2*table.shape[1]), max(12, 0.8*table.shape[0])))
    ax = sns.heatmap(table, cmap=cmap, annot=annot, fmt=fmt, vmax=1, vmin=0)
    ax.set_xlabel("Model")
    ax.set_ylabel("Score")
    plt.tight_layout()
    if savepath:
        plt.savefig(savepath, dpi=300, bbox_inches='tight')
   
def plot_heatmap_train(df, *, fmt='.3f', cmap='viridis', annot=True, savepath=None):
    pivot = (df
             .groupby(['Metric', 'Model'], as_index=False)['Train'].first())
    table = pivot.pivot(index='Metric', columns='Model', values='Train')

    plt.figure(figsize=(max(16, 1.2*table.shape[1]), max(12, 0.8*table.shape[0])))
    ax = sns.heatmap(table, cmap=cmap, annot=annot, fmt=fmt, vmax=1, vmin=0)
    ax.set_xlabel("Model")
    ax.set_ylabel("Score")
    plt.tight_layout()
    if savepath:
        plt.savefig(savepath, dpi=300, bbox_inches='tight')

def plot_heatmap_test(df, *, fmt='.3f', cmap='viridis', annot=True, savepath=None):
    pivot = (df
             .groupby(['Metric', 'Model'], as_index=False)['Test'].first())
    table = pivot.pivot(index='Metric', columns='Model', values='Test')

    plt.figure(figsize=(max(16, 1.2*table.shape[1]), max(12, 0.8*table.shape[0])))
    ax = sns.heatmap(table, cmap=cmap, annot=annot, fmt=fmt, vmax=1, vmin=0)
    ax.set_xlabel("Model")
    ax.set_ylabel("Score")
    plt.tight_layout()
    if savepath:
        plt.savefig(savepath, dpi=300, bbox_inches='tight')
        
# Boxplot across CV folds
plot_box_by_metric(results_df_long, savepath='figures/boxplots_metrics_epistasis_prediction.png')

# Heatmap of mean fold scores
plot_heatmap_means(results_df_long, savepath='figures/heatmaps_means_metrics_epistasis_prediction.png')

# Heatmap of train scores
plot_heatmap_train(results_df_long, savepath='figures/heatmaps_train_metrics_epistasis_prediction.png')

# Heatmap of test scores
plot_heatmap_test(results_df_long, savepath='figures/heatmaps_test_metrics_epistasis_prediction.png')

#%% Best model performance analysis
best_model = joblib.load("epistasis_gridsearch_Balanced_Random_Forest.joblib")

## Predict phenotype probabilities
# Training set
pred_train = best_model.predict(X_train)
proba_train = best_model.predict_proba(X_train)

# Test set
pred_test = best_model.predict(X_test)
proba_test = best_model.predict_proba(X_test)

print("Balanced accuracy on train set: %0.2f %%" % (100 * balanced_accuracy_score(y_train, pred_train)))
print("Balanced accuracy on test set: %0.2f %%" % (100 * balanced_accuracy_score(y_test, pred_test)))

print("Recall on train set: %0.2f %%" % (100 * recall_score(y_train, pred_train)))
print("Recall on test set: %0.2f %%" % (100 * recall_score(y_test, pred_test)))

print("Precision on train set: %0.2f %%" % (100 * precision_score(y_train, pred_train)))
print("Precision on test set: %0.2f %%" % (100 * precision_score(y_test, pred_test)))

print(classification_report(y_train, pred_train))
print(classification_report(y_test, pred_test))

# Compute confusion matrix for the training set
cm_train = confusion_matrix(y_train, pred_train)

categories = ['Sensitive','Resistant']
fig, ax = plt.subplots(figsize=(6,6))
sns.set(font_scale=2)
sns.heatmap(cm_train, annot=True, cmap='Blues', fmt='', 
            xticklabels=categories,yticklabels=categories, 
            cbar=False)
plt.ylabel('True label')
plt.xlabel('Predicted label')
plt.title('Phenotype model\nTrain')
plt.savefig('figures/03_2026_confusion_matrix_train_epistasis.png', dpi=300, bbox_inches='tight')


# Compute confusion matrix for the testing set
cm_test = confusion_matrix(y_test, pred_test)

categories = ['Sensitive','Resistant']
fig, ax = plt.subplots(figsize=(6,6))
sns.set(font_scale=2)
sns.heatmap(cm_test, annot=True, cmap='Blues', fmt='', 
            xticklabels=categories,yticklabels=categories, 
            cbar=False)
plt.ylabel('True label')
plt.xlabel('Predicted label')
plt.title('Phenotype model\nTest')
plt.savefig('figures/03_2026_confusion_matrix_test_epistasis.png', dpi=300, bbox_inches='tight')


# Plot precision-recall curve for the testing set
precision, recall, _ = precision_recall_curve(y_test, proba_test[:, 1])
display = PrecisionRecallDisplay.from_predictions(
    y_test, proba_test[:, 1], name=f'{grid_dict[best_idx]}', plot_chance_level=True
)
plt.xticks(fontsize=10)
plt.yticks(fontsize=10)
plt.legend(fontsize=9)
plt.title("Precision-Recall Curve\nTest", fontsize=12)
plt.xlabel("Recall", fontsize=10)
plt.ylabel("Precision", fontsize=10)
plt.savefig('figures/03_2026_precision_recall_curve_epistasis_model.png', dpi=300, bbox_inches='tight')

# Compute shap values on the testing set
shap.initjs()
X_scaled = pd.DataFrame(
    best_model.named_steps['transformation'].transform(X_test),
    columns=X_test.columns
)
explainer = shap.Explainer(best_model.named_steps[list(best_model.named_steps)[-1]])
shap_values = explainer(X_scaled)
shap.summary_plot(shap_values.values[...,0], X_scaled,feature_names=X_scaled.columns)
shap.summary_plot(shap_values.values[...,0], X_scaled, max_display = 10, show=False)
plt.savefig('figures/03_2026_shap_values_epistasis_model.png', dpi=300, bbox_inches='tight')
