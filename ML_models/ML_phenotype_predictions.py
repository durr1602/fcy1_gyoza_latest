#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Phenotype prediction
Created on Wed Nov 19 13:39:56 2025

@author: alicia-pageau
"""


import os
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import randint, uniform

wkdir = '/home/alicia-pageau/Documents/antifungal_project/comparative_dms_fcy1/github/'
os.chdir(wkdir)

seed = 42

import warnings                                        
warnings.filterwarnings('ignore')
import shap
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import balanced_accuracy_score, classification_report, recall_score, precision_score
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

#%% Prep data - Classification model (resistant/sensitive)
# Define which species is training and which is orthologue
model_species = 'SC'       # can be 'CN' or 'SC'
orthologue_species = 'CN'  # reciprocal of model_species

# Load and clean the FCY1 mutation feature dataset
df = pd.read_csv(f"{wkdir}/features/FCY1_features.csv", index_col=0)
df = df.dropna() # important for most ML models

# Remove columns not intended as model features
data = df.drop(columns=['position', 'wt_AA', 'alt_AA', 'chain', 'shift_CN', 'phenotype', 'mutation'])
data = data.drop(columns=[col for col in data.columns if col.startswith("alt_")])
data = data.drop(columns=[col for col in data.columns if col.startswith("wt_")])

# Encode the target label
data['label'] = data['label'].map({'resistant': 1, 'sensitive': 0})

# Train/test split the data for each species
model_df = data[data['Species'] == model_species].copy().reset_index(drop=True)
ortho_df = data[data['Species'] == orthologue_species].copy().reset_index(drop=True)
SC = data[data['Species'] == 'SC']
CN = data[data['Species'] == 'CN']

X_model = model_df.drop(columns=['label','fdr_epistasis','Species','pos_alignment'])
X_ortho = ortho_df.drop(columns=['label','fdr_epistasis','Species','pos_alignment'])
X_model = pd.get_dummies(X_model)
X_ortho = pd.get_dummies(X_ortho)

y_model = model_df['label']
y_ortho = ortho_df['label']

X_model_train, X_model_test, y_model_train, y_model_test = train_test_split(X_model, y_model, test_size=0.25, random_state=42)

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
                     ('XGB', XGBClassifier(random_state=seed, eval_metric='logloss'))])

pipe_cb = Pipeline([("transformation", StandardScaler()),
                     ('resampling', 'passthrough'),
                     ('CB', CatBoostClassifier(random_state=seed))])

# Hyperparmeter grids
lr_param_grid = [{'LR__penalty': ['l1', 'l2'],
                    'LR__C': param_range,
                    'LR__solver': ['liblinear'],
                    'LR__class_weight': ['balanced', None],
                    "resampling": ['passthrough',
                                   SMOTE(random_state=seed),
                                   RandomUnderSampler(random_state=seed),
                                   RandomOverSampler(random_state=seed),
                                   ADASYN(random_state=seed)]
                    }]

dt_param_grid = [{'DT__criterion': ['gini', 'entropy'],
                  'DT__splitter': ['best', 'random'],
                  'DT__min_samples_split': min_samples_split,
                  'DT__min_samples_leaf': min_samples_leaf,
                  'DT__max_depth': max_depth,
                  'DT__max_features': max_features,
                  'DT__class_weight': ['balanced', None],
                  "resampling": ['passthrough',
                                 SMOTE(random_state=seed),
                                 RandomUnderSampler(random_state=seed),
                                 RandomOverSampler(random_state=seed),
                                 ADASYN(random_state=seed)]
                  }]

svm_param_grid = [{'SVM__C': param_range,
                   'SVM__kernel': ['linear', 'rbf'],
                   'SVM__gamma': ['scale', 'auto', 0.1, 1],
                   'SVM__class_weight': ['balanced', None],
                   "resampling": ['passthrough',
                                  SMOTE(random_state=seed),
                                  RandomUnderSampler(random_state=seed),
                                  RandomOverSampler(random_state=seed),
                                  ADASYN(random_state=seed)]
                   }]

rf_param_grid = [{'RF__min_samples_leaf': min_samples_leaf,
                  'RF__n_estimators': n_estimators,
                    'RF__max_depth': max_depth,
                    'RF__min_samples_split': min_samples_split,
                    'RF__max_features': max_features,
                    'RF__bootstrap': bootstrap,
                    'RF__class_weight': ['balanced', None],
                    "resampling": ['passthrough',
                                   SMOTE(random_state=seed),
                                   RandomUnderSampler(random_state=seed),
                                   RandomOverSampler(random_state=seed),
                                   ADASYN(random_state=seed)]
                    }]

brf_param_grid = [{'BRF__min_samples_leaf': min_samples_leaf,
                    'BRF__n_estimators': n_estimators,
                   'BRF__max_depth': max_depth,
                   'BRF__min_samples_split': min_samples_split,
                   'BRF__max_features': max_features,
                   "resampling": ['passthrough',
                                  SMOTE(random_state=seed),
                                  RandomUnderSampler(random_state=seed),
                                  RandomOverSampler(random_state=seed),
                                  ADASYN(random_state=seed)]
                   }]

xgb_param_grid = [{'XGB__n_estimators': n_estimators,
                   'XGB__max_depth': max_depth,
                   'XGB__learning_rate': [0.01, 0.1, 0.2],
                   'XGB__subsample': [0.4, 0.6, 0.8, 1.0],
                   'XGB__colsample_bytree': [0.4, 0.6, 0.8, 1.0],
                   "resampling": ['passthrough',
                                  SMOTE(random_state=seed),
                                  RandomUnderSampler(random_state=seed),
                                  RandomOverSampler(random_state=seed),
                                  ADASYN(random_state=seed)]
                   }]

cb_param_grid = [{'CB__depth': randint(4, 10),
                  'CB__learning_rate': uniform(0.01, 0.3),
                  'CB__iterations': randint(10, 1000),
                  'CB__l2_leaf_reg': randint(1, 10),
                  'CB__border_count': randint(1, 255),
                  'CB__bagging_temperature': uniform(0.0, 1.0),
                  'CB__random_strength': uniform(0.0, 1.0),
                  "resampling": ['passthrough',
                                 SMOTE(random_state=seed),
                                 RandomUnderSampler(random_state=seed),
                                 RandomOverSampler(random_state=seed),
                                 ADASYN(random_state=seed)]
                  }]

# Randomized search parameters
scoring = 'balanced_accuracy'
n_splits = 5
n_iter = 200

lr_grid_search = RandomizedSearchCV(estimator=pipe_lr,
        param_distributions = lr_param_grid,
        scoring=scoring, cv=n_splits, n_iter = n_iter)

dt_grid_search = RandomizedSearchCV(estimator=pipe_dt,
        param_distributions = dt_param_grid,
        scoring=scoring, cv=n_splits, n_iter = n_iter, n_jobs=-1)

svm_grid_search = RandomizedSearchCV(estimator=pipe_svm,
        param_distributions =svm_param_grid,
        scoring=scoring, cv=n_splits, n_iter = n_iter, n_jobs=-1)

rf_grid_search = RandomizedSearchCV(estimator=pipe_rf,
        param_distributions =rf_param_grid,
        scoring=scoring, cv=n_splits, n_iter = n_iter, n_jobs=-1)

brf_grid_search = RandomizedSearchCV(estimator=pipe_brf,
         param_distributions = brf_param_grid,
         scoring=scoring, cv=n_splits, n_iter = n_iter, n_jobs=-1)

xgb_grid_search = RandomizedSearchCV(estimator=pipe_xgb,
        param_distributions=xgb_param_grid,
        scoring='balanced_accuracy',
        cv=n_splits, n_iter=n_iter, n_jobs=-1)

cb_grid_search = RandomizedSearchCV(estimator=pipe_cb,
        param_distributions = cb_param_grid,
        scoring='balanced_accuracy',
        cv=n_splits, n_iter = n_iter, n_jobs=-1)

# Define model search objects and names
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
    pipe.fit(X_model_train, y_model_train)

# Evaluate models
# Training set → to check for overfitting
# Test set → held-out validation to estimate generalization
# Orthologue dataset → tests cross-species generalization
results = []

for i, search in enumerate(grids):
    model_name = grid_dict[i]
    best_model = search.best_estimator_
    
    # Overall metrics (train/test/orthologue)
    overall_metrics = {
        'Model': model_name,
        'Train Balanced Accuracy': best_model.score(X_model_train, y_model_train),
        'Test Balanced Accuracy': best_model.score(X_model_test, y_model_test),
        'Orthologue Balanced Accuracy': best_model.score(X_ortho, y_ortho),
        'Best Params': search.best_params_
    }
    
    # Per-fold CV metrics for the best parameters
    cv_results = pd.DataFrame(search.cv_results_)
    best_idx = search.best_index_
    
    fold_metrics = {col: cv_results.loc[best_idx, col] 
                    for col in cv_results.columns if 'test_score' in col}
    
    # Merge overall metrics and fold metrics
    metrics = {**overall_metrics, **fold_metrics}
    results.append(metrics)

# Convert to DataFrame
results_df = pd.DataFrame(results)
results_df = results_df.sort_values(by='Test Balanced Accuracy', ascending=False).reset_index(drop=True)

best_idx = np.argmax([model.score(X_model_test, y_model_test) for model in grids])
best_model = grids[best_idx].best_estimator_ # already refit on full training set by default
print(f"Selected best model: {grid_dict[best_idx]}")

#%% Best model performance analysis

## Predict phenotype probabilities
# Training set
pred_train = best_model.predict(X_model_train)
proba_train = best_model.predict_proba(X_model_train)

# Test set
pred_test = best_model.predict(X_model_test)
proba_test = best_model.predict_proba(X_model_test)

# Orthologue set (SC)
pred_ortho = best_model.predict(X_ortho)
proba_ortho = best_model.predict_proba(X_ortho)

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
sns.heatmap(cm_train, annot=True, cmap='Blues', fmt='', 
            xticklabels=categories,yticklabels=categories, 
            cbar=False)
plt.ylabel('True label')
plt.xlabel('Predicted label')
plt.title('Phenotype model\nTrain')
plt.gcf().set_dpi(300)
plt.show()

# Compute confusion matrix for the testing set
cm_test = confusion_matrix(y_model_test, pred_test)

categories = ['Sensitive','Resistant']
fig, ax = plt.subplots(figsize=(6,6))
sns.set(font_scale=2)
sns.heatmap(cm_test, annot=True, cmap='Blues', fmt='', 
            xticklabels=categories,yticklabels=categories, 
            cbar=False)
plt.ylabel('True label')
plt.xlabel('Predicted label')
plt.title('Phenotype model\nTest')
plt.gcf().set_dpi(300)
plt.show()

# Compute confusion matrix for the orthologue set
cm_ortho = confusion_matrix(y_ortho, pred_ortho)

categories = ['Sensitive','Resistant']
fig, ax = plt.subplots(figsize=(6,6))
sns.set(font_scale=2)
sns.heatmap(cm_ortho, annot=True, cmap='Blues', fmt='', 
            xticklabels=categories,yticklabels=categories, 
            cbar=False)
plt.ylabel('True label')
plt.xlabel('Predicted label')
plt.title('Phenotype model\nPredict Ortho')
plt.gcf().set_dpi(300)
plt.show()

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
plt.show()

# Compute shap values on the testing set
shap.initjs()
X_scaled = pd.DataFrame(
    best_model.named_steps['transformation'].transform(X_model_test),
    columns=X_model_test.columns
)
explainer = shap.Explainer(best_model.named_steps[list(best_model.named_steps)[-1]])
shap_values = explainer(X_scaled)
shap.summary_plot(shap_values.values, X_scaled)
shap.summary_plot(shap_values.values, X_scaled, max_display = 5)


#%% Add model results (predictions, probabilities, and confusion flags) to features dataframe 
## Model species dataset
model_df = model_df.copy().reset_index(drop=True)
pred = best_model.predict(X_model)
proba = best_model.predict_proba(X_model)

# Add predicted labels
model_df[f'predicted_label_{model_species}_model'] = pred
model_df[f'predicted_label_{model_species}_model'] = model_df[f'predicted_label_{model_species}_model'].map({1: 'resistant', 0: 'sensitive'})
model_df['label'] = model_df['label'].map({1: 'resistant', 0: 'sensitive'})

# Add a column to flag missclassified samples
model_df[f'prediction_{model_species}_model'] = 'classified'
missclassified_index = np.where(pred != y_model.values.ravel())[0]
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


## Orthologue dataset
ortho_df = ortho_df.copy().reset_index(drop=True)

# Add predicted labels and probabilities
ortho_df[f'predicted_label_{model_species}_model'] = pred_ortho
ortho_df[f'predicted_label_{model_species}_model'] = ortho_df[f'predicted_label_{model_species}_model'].map({1: 'resistant', 0: 'sensitive'})
ortho_df['label'] = ortho_df['label'].map({1: 'resistant', 0: 'sensitive'})

# Add a column to flag missclassified samples
ortho_df[f'prediction_{model_species}_model'] = 'classified'
missclassified_index = np.where(pred_ortho != y_ortho.values.ravel())[0]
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

## Merge model and ortho back into a single DataFrame
data = pd.concat([model_df, ortho_df], axis=0).reset_index(drop=True)
data.to_csv(f"{wkdir}/FCY1_{model_species}_model_results.csv")
