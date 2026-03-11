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
from sklearn.pipeline import Pipeline
from sklearn.metrics import balanced_accuracy_score, accuracy_score, classification_report, recall_score, precision_score, make_scorer, matthews_corrcoef
from sklearn.metrics import confusion_matrix, PrecisionRecallDisplay, precision_recall_curve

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


from matplotlib.colors import LinearSegmentedColormap



#%% Prep data - Classification model (resistant/sensitive)
# Define which species is training and which is orthologue
model_species = 'SC'       # can be 'CN' or 'SC'
orthologue_species = {'CN': 'SC', 'SC': 'CN'}[model_species.upper()]

# Load and clean the FCY1 mutation feature dataset
df = pd.read_csv(f"{wkdir}/features/FCY1_features.csv", index_col=0)
df = df.dropna() # important for most ML models

# Keep mapping index IDs
id_index = df[['Species', 'pos_alignment','position', 'wt_AA', 'alt_AA', 'mutation', 'phenotype']].copy()  # si 'mutation' 

# Remove columns not intended as model features
data = df.drop(columns=['position', 'wt_AA', 'alt_AA', 'chain', 'shift_CN', 'phenotype', 'mutation','ds'])
data = data.drop(columns=[col for col in data.columns if col.startswith("alt_")])
data = data.drop(columns=[col for col in data.columns if col.startswith("wt_")])

# Encode the target label
data['label'] = data['label'].map({'resistant': 1, 'sensitive': 0})

# Train/test split the data for each species
model_df = data[data['Species'] == model_species].copy()#.reset_index(drop=True)
ortho_df = data[data['Species'] == orthologue_species].copy()#.reset_index(drop=True)
SC = data[data['Species'] == 'SC']
CN = data[data['Species'] == 'CN']

X_model = model_df.drop(columns=['label','fdr_epistasis','Species','pos_alignment'])
X_ortho = ortho_df.drop(columns=['label','fdr_epistasis','Species','pos_alignment'])
X_model = pd.get_dummies(X_model)
X_ortho = pd.get_dummies(X_ortho)

y_model = model_df['label']
y_ortho = ortho_df['label']

X_model_train, X_model_test, y_model_train, y_model_test = train_test_split(X_model, y_model, test_size=0.25, train_size=0.75, random_state=42)

## Class imbalance plot
label_map = {1: "Resistant", 0: "Sensitive"}
labels = y_model_train.map(label_map)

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

#%% Classification model selection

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
                     ('XGB', XGBClassifier(random_state=seed, eval_metric='logloss',verbosity=0))])

pipe_cb = Pipeline([("transformation", StandardScaler()),
                     ('resampling', 'passthrough'),
                     ('CB', CatBoostClassifier(random_state=seed, verbose=False))])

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
grids = [lr_grid_search, dt_grid_search, svm_grid_search,rf_grid_search,brf_grid_search,xgb_grid_search]#,cb_grid_search]
grid_dict = {0: 'Logistic Regression', 
               1: 'Decision Tree',
               2: 'SVM',
               3: 'Random Forest',  
               4: 'Balanced Random Forest',
               5: 'XGBoost',
               #6: 'CatBoost'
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
        'Model': model_name,
        'Train MCC': compute_mcc(best_model, X_model_train, y_model_train),
        'Test MCC': compute_mcc(best_model, X_model_test, y_model_test),
        'Orthologue MCC': compute_mcc(best_model, X_ortho, y_ortho),
        'Train BalancedAccuracy': compute_balacc(best_model, X_model_train, y_model_train),
        'Test BalancedAccuracy': compute_balacc(best_model, X_model_test, y_model_test),
        'Orthologue BalancedAccuracy': compute_balacc(best_model, X_ortho, y_ortho),
        'Train Precision': compute_precision(best_model, X_model_train, y_model_train),
        'Test Precision': compute_precision(best_model, X_model_test, y_model_test),
        'Orthologue Precision': compute_precision(best_model, X_ortho, y_ortho),
        'Train Recall': compute_recall(best_model, X_model_train, y_model_train),
        'Test Recall': compute_recall(best_model, X_model_test, y_model_test),
        'Orthologue Recall': compute_recall(best_model, X_ortho, y_ortho),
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
results_df_long.to_csv(f'ML_metrics_phenotype_prediction_{model_species}_model.csv')
best_idx = np.argmax([compute_recall(model, X_ortho, y_ortho) for model in grids])
best_model = grids[best_idx].best_estimator_ # already refit on full training set by default
print(f"Selected best model: {grid_dict[best_idx]}")
joblib.dump(best_model, f"best_model_{model_species}.joblib")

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
        ax.set_ylim(0.6,1)
        for label in ax.get_xticklabels():
                label.set_ha('right')
    plt.tight_layout()
    if savepath:
        plt.savefig(savepath, dpi=300, bbox_inches='tight')

def plot_heatmap(df, dataset='Fold Score', savepath=None):
    """
    Heatmap of mean CV fold score per (Metric × Model).

    Expects columns: ['Model', 'Fold Score', 'Metric'].
    """
    required = {'Model', 'Fold Score', 'Metric'}
    if not required.issubset(df.columns):
        raise ValueError(f"df must contain columns: {required}")

    pivot = (df
             .groupby(['Metric', 'Model'], as_index=False)[dataset]
             .mean())
    table = pivot.pivot(index='Metric', columns='Model', values=dataset)

    plt.figure(figsize=(max(16, 1.2*table.shape[1]), max(12, 0.8*table.shape[0])))
    ax = sns.heatmap(table, cmap='viridis', annot=True, fmt='.3f', vmax=1, vmin=0)
    ax.set_xlabel("Model")
    ax.set_ylabel("Score")
    plt.tight_layout()
    if savepath:
        plt.savefig(savepath, dpi=300, bbox_inches='tight')
        
# Boxplot across CV folds
plot_box_by_metric(results_df_long, savepath=f'figures/boxplots_metrics_phenotype_prediction_{model_species}.png')

# Heatmap of mean fold scores
plot_heatmap(results_df_long, savepath=f'figures/heatmaps_means_metrics_phenotype_prediction_{model_species}.png')

# Heatmap train, test, orthologue
plot_heatmap(results_df_long, dataset='Train', savepath=f'figures/heatmaps_train_metrics_epistasis_prediction_{model_species}.png')
plot_heatmap(results_df_long, dataset='Test', savepath=f'figures/heatmaps_test_metrics_epistasis_prediction_{model_species}.png')
plot_heatmap(results_df_long, dataset='Orthologue', savepath=f'figures/heatmaps_ortho_metrics_epistasis_prediction_{model_species}.png')


#%% Best model performance analysis
best_model = joblib.load(f"best_model_{model_species}.joblib")

custom_green = LinearSegmentedColormap.from_list("custom_green", ["#F7F7F7", "#1B7837"])
custom_purple = LinearSegmentedColormap.from_list("custom_green", ["#F7F7F7", "#762A83"])

if model_species == 'SC' :
    model_species_color = custom_green
    orthologue_species_color = custom_purple
elif model_species == 'CN' :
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

print("Accuracy on train set: %0.2f %%" % (100 * accuracy_score(y_model_train, pred_train)))
print("Accuracy on test set: %0.2f %%" % (100 * accuracy_score(y_model_test, pred_test)))
print("Accuracy on orthologue set: %0.2f %%" % (100 * accuracy_score(y_ortho, pred_ortho)))

print("Balanced accuracy on train set: %0.2f %%" % (100 * balanced_accuracy_score(y_model_train, pred_train)))
print("Balanced accuracy on test set: %0.2f %%" % (100 * balanced_accuracy_score(y_model_test, pred_test)))
print("Balanced accuracy on orthologue set: %0.2f %%" % (100 * balanced_accuracy_score(y_ortho, pred_ortho)))

print("Recall on train set: %0.2f %%" % (100 * recall_score(y_model_train, pred_train)))
print("Recall on test set: %0.2f %%" % (100 * recall_score(y_model_test, pred_test)))
print("Recall on orthologue set: %0.2f %%" % (100 * balanced_accuracy_score(y_ortho, pred_ortho)))

print("Precision on train set: %0.2f %%" % (100 * precision_score(y_model_train, pred_train)))
print("Precision on test set: %0.2f %%" % (100 * precision_score(y_model_test, pred_test)))
print("Precision on orthologue set: %0.2f %%" % (100 * precision_score(y_ortho, pred_ortho)))

print(classification_report(y_model_train, pred_train))
print(classification_report(y_model_test, pred_test))
print(classification_report(y_ortho, pred_ortho))

# Compute confusion matrix for the training set
cm_train = confusion_matrix(y_model_train, pred_train)

categories = ['Sensitive','Resistant']
fig, ax = plt.subplots(figsize=(6,6))
sns.set(font_scale=2)
sns.heatmap(cm_train, annot=True, cmap=model_species_color, fmt='', 
            xticklabels=categories,yticklabels=categories, 
            cbar=False)
plt.ylabel('True label')
plt.xlabel('Predicted label')
plt.title('Phenotype model\nTrain')
plt.savefig(f'figures/confusion_matrix_train_{model_species}.png', dpi=300, bbox_inches='tight')


# Compute confusion matrix for the testing set
cm_test = confusion_matrix(y_model_test, pred_test)

categories = ['Sensitive','Resistant']
fig, ax = plt.subplots(figsize=(6,6))
sns.set(font_scale=2)
sns.heatmap(cm_test, annot=True, cmap=model_species_color, fmt='', 
            xticklabels=categories,yticklabels=categories, 
            cbar=False)
plt.ylabel('True label')
plt.xlabel('Predicted label')
plt.title('Phenotype model\nTest')
plt.savefig(f'figures/confusion_matrix_test_{model_species}.png', dpi=300, bbox_inches='tight')


# Compute confusion matrix for the orthologue set
cm_ortho = confusion_matrix(y_ortho, pred_ortho)

categories = ['Sensitive','Resistant']
fig, ax = plt.subplots(figsize=(6,6))
sns.set(font_scale=2)
sns.heatmap(cm_ortho, annot=True, cmap=orthologue_species_color, fmt='', 
            xticklabels=categories,yticklabels=categories, 
            cbar=False)
plt.ylabel('True label')
plt.xlabel('Predicted label')
plt.title('Phenotype model\nPredict Ortho')
plt.savefig(f'figures/confusion_matrix_pred_{orthologue_species}.png', dpi=300, bbox_inches='tight')

# Plot precision-recall curve for the testing set
precision, recall, _ = precision_recall_curve(y_model_test, proba_test[:, 1])
display = PrecisionRecallDisplay.from_predictions(
    y_model_test, proba_test[:, 1], name="Balanced Random Forest", plot_chance_level=True
)
plt.xticks(fontsize=10)
plt.yticks(fontsize=10)
plt.legend(fontsize=9)
plt.title("Precision-Recall Curve\nTest", fontsize=12)
plt.xlabel("Recall", fontsize=10)
plt.ylabel("Precision", fontsize=10)
plt.savefig(f'figures/precision_recall_curve_{model_species}_model.png', dpi=300, bbox_inches='tight')
plt.show()

# Compute shap values on the testing set
shap.initjs()
X_scaled = pd.DataFrame(
    best_model.named_steps['transformation'].transform(X_model_test),
    columns=X_model_test.columns, index=X_model_test.index
)
explainer = shap.Explainer(best_model.named_steps[list(best_model.named_steps)[-1]])
shap_values = explainer(X_scaled)
shap.summary_plot(shap_values.values[...,1], X_scaled,feature_names=X_scaled.columns)
shap.summary_plot(shap_values.values[...,1], X_scaled, max_display = 5)
plt.savefig(f'figures/shap_values_{model_species}_model.png', dpi=300, bbox_inches='tight')
shap.dependence_plot('gemme', shap_values.values[...,1], X_scaled)
shap.dependence_plot('ddG_stability_HM', shap_values.values[...,1], X_scaled)
shap.dependence_plot('esm_score', shap_values.values[...,1], X_scaled)
shap.dependence_plot('RSA', shap_values.values[...,1], X_scaled)

# Compute shap values on the orthologue set 
shap.initjs()
X_ortho_scaled = pd.DataFrame(
    best_model.named_steps['transformation'].transform(X_ortho),
    columns=X_ortho.columns, index=X_ortho.index
)
explainer = shap.Explainer(best_model.named_steps[list(best_model.named_steps)[-1]])
shap_values_ortho = explainer(X_ortho_scaled)
shap.summary_plot(shap_values_ortho.values[...,1], X_ortho_scaled, max_display = 10)
shap.dependence_plot('ddG_stability_HM', shap_values_ortho.values[...,1], X_ortho_scaled)
shap.dependence_plot('esm_score', shap_values_ortho.values[...,1], X_ortho_scaled)
shap.dependence_plot('RSA', shap_values_ortho.values[...,1], X_ortho_scaled)



#%% Add model results (predictions, probabilities, and confusion flags) to features dataframe 
best_model = joblib.load(f"best_model_{model_species}.joblib")

## Model species dataset
model_df = model_df.copy()
model_df["dataset"] = "train"
model_df.loc[X_model_test.index, "dataset"] = "test"
pred = best_model.predict(X_model)
proba = best_model.predict_proba(X_model)

# Add predicted labels
model_df[f'predicted_label_{model_species}_model'] = pred
model_df[f'predicted_label_{model_species}_model'] = model_df[f'predicted_label_{model_species}_model'].map({1: 'resistant', 0: 'sensitive'})
model_df['label'] = model_df['label'].map({1: 'resistant', 0: 'sensitive'})

# Add a column to flag missclassified samples
model_df[f'prediction_{model_species}_model'] = 'classified'
missclassified_pos = np.where(pred != y_model.to_numpy().ravel())[0]
missclassified_index = model_df.index[missclassified_pos]   
model_df.loc[missclassified_index, f'prediction_{model_species}_model'] = 'missclassified'

# Add predicted probabilities per class
for class_idx in range(proba.shape[1]):
    model_df[f'prob_class_{class_idx}_{model_species}_model'] = proba[:, class_idx]

# Add confusion matrix flags
conditions = [
    (model_df['label'] == 'resistant') & (model_df[f'predicted_label_{model_species}_model'] == 'resistant'),  # True Resistant
    (model_df['label'] == 'sensitive') & (model_df[f'predicted_label_{model_species}_model'] == 'sensitive'),  # True Sensitive
    (model_df['label'] == 'resistant') & (model_df[f'predicted_label_{model_species}_model'] == 'sensitive'),  # False Sensitive
    (model_df['label'] == 'sensitive') & (model_df[f'predicted_label_{model_species}_model'] == 'resistant')   # False Resistant
]
labels = ['TR', 'TS', 'FS', 'FR']
model_df[f'confusion_matrix_{model_species}_model'] = np.select(conditions, labels, default='unknown')



# Shap plot for correctly classify epistaic mutant
model_df_test = model_df.loc[X_model_test.index].copy()
mask = (
    (model_df_test[f'prediction_{model_species}_model'] == 'classified') &
    (model_df_test[f'predicted_label_{model_species}_model'] == 'resistant') &
    (model_df_test['fdr_epistasis'] == 'yes') &
    (model_df_test['dataset'] == 'test') 
)
mask_np = mask.to_numpy()

exp_subset = shap_values[mask_np]
X_subset = X_scaled.loc[mask_np]
title_parts = []

if (model_df_test.loc[mask_np][f'prediction_{model_species}_model'] == 'classified').any():
    title_parts.append("correctly classified")
else:
    title_parts.append("missclassified")

if (model_df_test.loc[mask_np][f'predicted_label_{model_species}_model'] == 'resistant').any():
    title_parts.append("resistant")
else:
    title_parts.append("sensitive")

if (model_df_test.loc[mask_np]['fdr_epistasis'] == 'yes').any():
    title_parts.append("epistatic mutants")

if (model_df_test.loc[mask_np]['dataset'] == 'test').any():
    title_parts.append("(test set)")

plot_title = "SHAP values for " + " ".join(title_parts)
shap.summary_plot(exp_subset.values[...,1], X_subset, max_display=10,feature_names=X_subset.columns, show=False)
plt.title(plot_title, fontsize=14)
plt.show()

# SHAP plot selected mutant
selected_mutant = {
    'pos_alignment': [43, 99, 103, 121, 135, 150, 152],
    'alt_AA': ['D', 'S', 'T', 'E', 'K', 'Y', 'G'],
}
selected_mutant = pd.DataFrame(selected_mutant)
selected_mutant['Species'] = model_species

selected_mutant_index = (
    id_index
    .reset_index()  # met l'index courant dans une colonne "index"
    .merge(selected_mutant, on=['pos_alignment', 'alt_AA','Species'], how='inner')
    ['index']
    .tolist()
)

X_scaled = pd.DataFrame(
    best_model.named_steps['transformation'].transform(X_model),
    columns=X_model.columns, index=X_model.index
)
explainer = shap.Explainer(best_model.named_steps[list(best_model.named_steps)[-1]])
shap_values_all = explainer(X_scaled)

for idx in selected_mutant_index:
    # Retrieve mutation details
    wt_AA = id_index.loc[idx, 'wt_AA']
    position = id_index.loc[idx, 'position']
    alt_AA = id_index.loc[idx, 'alt_AA']
    label = model_df.loc[idx, 'label']
    prediction = model_df.loc[idx, f'prediction_{model_species}_model']

    # Create the title
    mutation_title = f"Mutation: {wt_AA}{position}{alt_AA} | {prediction}\nTrue label : {label}"
    print(mutation_title)
    
    # Generate SHAP waterfall plot
    print(idx)
    plt.title(mutation_title)
    row_pos = X_scaled.index.get_loc(idx)
    
    shap.waterfall_plot(
        shap.Explanation(
            values=shap_values_all.values[row_pos, :, 1], 
            base_values=explainer.expected_value[1], 
            data=X_model.iloc[row_pos, :],
            feature_names=X_scaled.columns
        )
    )

    plt.show()

## Orthologue dataset
ortho_df = ortho_df.copy()#.reset_index(drop=True)

# Add predicted labels and probabilities
ortho_df[f'predicted_label_{model_species}_model'] = pred_ortho
ortho_df[f'predicted_label_{model_species}_model'] = ortho_df[f'predicted_label_{model_species}_model'].map({1: 'resistant', 0: 'sensitive'})
ortho_df['label'] = ortho_df['label'].map({1: 'resistant', 0: 'sensitive'})

# Add a column to flag missclassified samples
ortho_df[f'prediction_{model_species}_model'] = 'classified'
missclassified_pos = np.where(pred_ortho != y_ortho.to_numpy().ravel())[0]
missclassified_index = ortho_df.index[missclassified_pos]   
ortho_df.loc[missclassified_index, f'prediction_{model_species}_model'] = 'missclassified'

# Add predicted probabilities per class
for class_idx in range(proba_ortho.shape[1]):
    ortho_df[f'prob_class_{class_idx}_{model_species}_model'] = proba_ortho[:, class_idx]

# Add confusion matrix flags
conditions = [
    (ortho_df['label'] == 'resistant') & (ortho_df[f'predicted_label_{model_species}_model'] == 'resistant'),
    (ortho_df['label'] == 'sensitive') & (ortho_df[f'predicted_label_{model_species}_model'] == 'sensitive'),
    (ortho_df['label'] == 'resistant') & (ortho_df[f'predicted_label_{model_species}_model'] == 'sensitive'),
    (ortho_df['label'] == 'sensitive') & (ortho_df[f'predicted_label_{model_species}_model'] == 'resistant')
]
ortho_df[f'confusion_matrix_{model_species}_model'] = np.select(conditions, labels, default='unknown')

# Shap plot for correctly classify epistaic mutant
ortho_df_shap = ortho_df.loc[X_ortho.index].copy()
mask = (
    (ortho_df_shap[f'prediction_{model_species}_model'] == 'classified') &
    (ortho_df_shap[f'predicted_label_{model_species}_model'] == 'resistant') &
    (ortho_df_shap['fdr_epistasis'] == 'yes')
)
mask_np = mask.to_numpy()

exp_ortho_subset = shap_values_ortho[mask_np]
X_ortho_subset = X_ortho_scaled.loc[mask_np]
title_parts = []

if (ortho_df_shap.loc[mask_np][f'prediction_{model_species}_model'] == 'classified').any():
    title_parts.append("correctly classified")
else:
    title_parts.append("missclassified")

if (ortho_df_shap.loc[mask_np][f'predicted_label_{model_species}_model'] == 'resistant').any():
    title_parts.append("resistant")
else:
    title_parts.append("sensitive")

if (ortho_df_shap.loc[mask_np]['fdr_epistasis'] == 'yes').any():
    title_parts.append("epistatic mutants")

plot_title = "SHAP values for " + " ".join(title_parts) + " (ortho set)"
shap.summary_plot(exp_ortho_subset.values[...,0], X_ortho_subset, max_display=10,feature_names=X_ortho_subset.columns,show=False)
plt.title(plot_title, fontsize=14)
plt.show()

# SHAP plot selected mutant
selected_mutant = {
    'pos_alignment': [43, 99, 103, 121, 135, 150, 152],
    'alt_AA': ['D', 'S', 'T', 'E', 'K', 'Y', 'G'],
}
selected_mutant = pd.DataFrame(selected_mutant)
selected_mutant['Species'] = orthologue_species

selected_mutant_index = (
    id_index
    .reset_index()  # met l'index courant dans une colonne "index"
    .merge(selected_mutant, on=['pos_alignment', 'alt_AA','Species'], how='inner')
    ['index']
    .tolist()
)

for idx in selected_mutant_index:
    # Retrieve mutation details
    wt_AA = id_index.loc[idx, 'wt_AA']
    position = id_index.loc[idx, 'position']
    alt_AA = id_index.loc[idx, 'alt_AA']
    label = ortho_df.loc[idx, 'label']
    prediction = ortho_df.loc[idx, f'prediction_{model_species}_model']

    # Create the title
    mutation_title = f"Mutation: {wt_AA}{position}{alt_AA} | {prediction}\nTrue label : {label}"
    print(mutation_title)
    
    # Generate SHAP waterfall plot
    print(idx)
    plt.title(mutation_title)
    row_pos = X_ortho_scaled.index.get_loc(idx)
    
    shap.waterfall_plot(
        shap.Explanation(
            values=shap_values_ortho.values[row_pos, :, 1], 
            base_values=explainer.expected_value[1], 
            data=X_ortho.iloc[row_pos, :],
            feature_names=X_ortho_scaled.columns
        )
    )

    plt.show()

## Merge model and ortho back into a single DataFrame
data = pd.concat([model_df, ortho_df], axis=0).reset_index(drop=True)
data.to_csv(f"{wkdir}/FCY1_{model_species}_model_results.csv")

#%% Analyse model result

data = pd.read_csv(f"{wkdir}/FCY1_{model_species}_model_results.csv")
data = data[(data['Species']==f'{model_species}') & (data['dataset'] == 'test')]#& (data['label'] == 'resistant')]

contingency_table = pd.crosstab(data['fdr_epistasis'], data[f'prediction_{model_species}_model'])
print(contingency_table)

# Perform chi-square test
from scipy.stats import chi2_contingency
chi2, p, dof, expected = chi2_contingency(contingency_table)
print(f"Chi-square statistic: {chi2}")
print(f"P-value: {p}")

contingency_table.plot(kind='bar', stacked=True, figsize=(6, 6), color=['skyblue', 'salmon'])
#plt.title('Prediction Outcomes by Epistasis')
plt.ylabel('Count')
plt.xlabel('Epistasis')
plt.legend(title='Prediction', loc='upper right')
plt.tight_layout()
plt.show()

# Normalize the contingency table by rows to get proportions
proportion_table = contingency_table.div(contingency_table.sum(axis=1), axis=0)

proportion_table.plot(kind='bar', stacked=True, figsize=(6, 6), color=['skyblue', 'salmon'])
#plt.title('Proportion of Prediction Outcomes by Epistasis')
plt.ylabel('Proportion')
plt.xlabel('Epistasis')
plt.legend(title='Prediction', bbox_to_anchor=(1, 0.5))
plt.ylim(0, 1)  # Ensure the y-axis is proportion-based
plt.tight_layout()
plt.show()

## Features
features = ["ddG_stability_HM", 'gemme','esm_score', 'RSA', f'prob_class_0_{model_species}_model']
for feature in features:
    fig, ax = plt.subplots(figsize=(10, 5))
    
    # Violin plot with transparency
    sns.violinplot(
        data=data, x=f"confusion_matrix_{model_species}_model", y=feature, hue="fdr_epistasis",
        palette=['darkgray','red'], dodge=True, alpha=0.5, ax=ax
    )
    
    # Strip plot with transparency overlaid
    sns.stripplot(
        data=data, x=f"confusion_matrix_{model_species}_model", y=feature, hue="fdr_epistasis",
        palette=['darkgray','red'], dodge=True, alpha=0.7, ax=ax,
        edgecolor='gray', linewidth=0.5
    )
    
    # Remove double legends
    handles, labels = ax.get_legend_handles_labels()
    unique_labels = list(dict(zip(labels, handles)).values())
    ax.legend(unique_labels, labels[:len(unique_labels)])
    
    # Rotate x-ticks for readability
    plt.xticks(rotation=45, ha='right', rotation_mode='anchor')
    sns.set(font_scale=1)
    plt.show()


#############
test = pd.merge(data, df)

fig, ax = plt.subplots(figsize=(6, 5))
    
# Violin plot with transparency
sns.violinplot(
    data=test, x=f"confusion_matrix_{model_species}_model", y='phenotype', 
    palette=['darkgray','red'], alpha=0.5, ax=ax,
    order=["TS", "FR", "TR", "FS"]
)
    
# Strip plot with transparency overlaid
sns.stripplot(
    data=test, x=f"confusion_matrix_{model_species}_model", y='phenotype', 
    palette=['darkgray','red'], alpha=0.7, ax=ax,
    edgecolor='gray', linewidth=0.5,
    order=["TS", "FR", "TR", "FS"]
)

ax.set_xticklabels(["True Sensitive", "False Resistant", "True Resistant", "False Sensitive"])
    
# Rotate x-ticks for readability
plt.xticks(rotation=45, ha='right', rotation_mode='anchor')
plt.xlabel("Prediction outcome")
plt.ylabel("Selection coefficient")
sns.set(font_scale=1)
plt.show()

# Plot selection coef vs model probability (confidence)

sns.scatterplot(data=test, 
                x=f'prob_class_1_{model_species}_model', 
                y='phenotype', hue = 'fdr_epistasis')
plt.show()

#############
test = pd.merge(data, df)

fig, ax = plt.subplots(figsize=(6, 5))
    
# Violin plot with transparency
sns.violinplot(
    data=test, x=f"confusion_matrix_{model_species}_model", y='phenotype', 
    palette=['darkgray','red'], alpha=0.5, ax=ax,
    order=["TS", "FR", "TR", "FS"]
)
    
# Strip plot with transparency overlaid
sns.stripplot(
    data=test, x=f"confusion_matrix_{model_species}_model", y='phenotype', 
    palette=['darkgray','red'], alpha=0.7, ax=ax,
    edgecolor='gray', linewidth=0.5,
    order=["TS", "FR", "TR", "FS"]
)

ax.set_xticklabels(["True Sensitive", "False Resistant", "True Resistant", "False Sensitive"])
    
# Rotate x-ticks for readability
plt.xticks(rotation=45, ha='right', rotation_mode='anchor')
plt.xlabel("Prediction outcome")
plt.ylabel("Selection coefficient")
sns.set(font_scale=1)
plt.show()

#############
test = pd.merge(data, df)

fig, ax = plt.subplots(figsize=(6, 5))
    
# Violin plot with transparency
sns.violinplot(
    data=test, x=f"confusion_matrix_{model_species}_model", y='shift_CN', hue = 'label', 
    alpha=0.5, ax=ax,
    order=["TS", "FR", "TR", "FS"]
)
    
# Strip plot with transparency overlaid
sns.stripplot(
    data=test, x=f"confusion_matrix_{model_species}_model", y='shift_CN', hue = 'label', 
    alpha=0.7, ax=ax,
    edgecolor='gray', linewidth=0.5,
    order=["TS", "FR", "TR", "FS"]
)

ax.set_xticklabels(["True Sensitive", "False Resistant", "True Resistant", "False Sensitive"])
    
# Rotate x-ticks for readability
plt.xticks(rotation=45, ha='right', rotation_mode='anchor')
plt.xlabel("Prediction outcome")
plt.ylabel("delta Selection coefficient")
sns.set(font_scale=1)
plt.show()

# Plot selection coef vs model probability (confidence)

sns.scatterplot(data=test, 
                x=f'prob_class_1_{model_species}_model', 
                y='phenotype', hue = 'fdr_epistasis')
plt.show()


# Plot selection coef vs esm score
sns.scatterplot(data=test, 
                x='esm_score', 
                y='phenotype', hue = f'prob_class_1_{model_species}_model')
plt.show()
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, brunnermunzel

# --- 1) Extract groups ---
TS = test.loc[test[f"confusion_matrix_{model_species}_model"]=="TS", "phenotype"].dropna().to_numpy()
TR = test.loc[test[f"confusion_matrix_{model_species}_model"]=="TR", "phenotype"].dropna().to_numpy()
FR = test.loc[test[f"confusion_matrix_{model_species}_model"]=="FR", "phenotype"].dropna().to_numpy()
FS = test.loc[test[f"confusion_matrix_{model_species}_model"]=="FS", "phenotype"].dropna().to_numpy()

# --- 2) Directional MannWhitney U tests ---
# Hypotheses (edit if your phenotype direction is opposite):
# H1a: FR > TS  → put smaller/expected-lower first and use alternative='less'
mw_TS_FR = mannwhitneyu(TS, FR, alternative='less')

# H1b: FS < TR  → put smaller/expected-lower first and use alternative='less'
mw_FS_TR = mannwhitneyu(FS, TR, alternative='less')

print("MannWhitney U (TS vs FR, H1: TS < FR):", mw_TS_FR)
print("MannWhitney U (FS vs TR, H1: FS < TR):", mw_FS_TR)

# --- 3) Optional: BrunnerMunzel (robust to unequal variances) ---
bm_TS_FR = brunnermunzel(TS, FR, alternative='less')
bm_FS_TR = brunnermunzel(FS, TR, alternative='less')

print("BrunnerMunzel (TS vs FR, H1: TS < FR):", bm_TS_FR)
print("BrunnerMunzel (FS vs TR, H1: FS < TR):", bm_FS_TR)

# --- 4) Effect size: Cliff's delta (non-parametric) ---
def cliffs_delta(x, y):
    x = np.asarray(x); y = np.asarray(y)
    diffs = x[:, None] - y[None, :]
    n = x.size * y.size
    delta = (np.sum(diffs > 0) - np.sum(diffs < 0)) / n
    return delta  # in [-1, 1]; sign>0 means x>y, <0 means x<y

cd_TS_FR = cliffs_delta(TS, FR)  # expect negative if TS < FR
cd_FS_TR = cliffs_delta(FS, TR)  # expect negative if FS < TR

print(f"Cliff's δ (TS vs FR): {cd_TS_FR:.3f}")
print(f"Cliff's δ (FS vs TR): {cd_FS_TR:.3f}")

# Rule of thumb for |δ|: 0.147 small, 0.33 medium, 0.474 large
# (useful to report alongside p-values)

# --- 5) Multiple-testing correction (BenjaminiHochberg FDR) ---
def fdr_bh(pvals):
    p = np.asarray(pvals, dtype=float)
    m = p.size
    order = np.argsort(p)
    ranked = p[order]
    adj_ranked = np.minimum.accumulate((m / np.arange(m, 0, -1)) * ranked[::-1])[::-1]
    adj = np.empty_like(adj_ranked)
    adj[order] = np.clip(adj_ranked, 0, 1)
    return adj

raw_p = [mw_TS_FR.pvalue, mw_FS_TR.pvalue]
adj_p = fdr_bh(raw_p)
print(f"Raw p-values: {raw_p}")
print(f"FDR-adjusted p-values (BH): {adj_p.tolist()}")

## Check if misclassified are at specific position
data = pd.read_csv(f"{wkdir}/FCY1_{model_species}_model_results.csv")
data = data[(data['Species']==f'{orthologue_species}')]

out = (
    data
    .assign(is_miss=lambda d: d[f'prediction_{model_species}_model'].eq('missclassified').astype(int),
            is_epi=lambda d: d['fdr_epistasis'].eq('yes').astype(int))
    .groupby('pos_alignment', dropna=False)
    .agg(
        n=('pos_alignment', 'size'),
        pct_miss=('is_miss', lambda s: s.mean() * 100),
        pct_epi=('is_epi', lambda s: s.mean() * 100)
    )
    .reset_index()
)



