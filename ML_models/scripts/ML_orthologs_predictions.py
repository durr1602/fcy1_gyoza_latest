#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Apr  9 13:19:55 2026

@author: alicia-pageau
"""

import os
import joblib
import pandas as pd
import numpy as np

wkdir = "/home/alicia-pageau/Documents/antifungal_project/comparative_dms_fcy1/github/fcy1_gyoza_latest/ML_models/scripts/"
os.chdir(wkdir)
# %% Prep data to predict on orthologs
# Load and clean the FCY1 mutation orthologue feature dataset
df = pd.read_csv("../features/ortho/FCY1_features_ortho.csv", index_col=0)
df = df[df["chain"] != "B"]

# Keep mapping index IDs (for final nice output)
id_index = df[
    ["Species", "pos_alignment", "position", "wt_AA", "alt_AA", "mutation"]
].copy()

# Remove columns not intended as model features
data = df.drop(columns=["position", "wt_AA", "alt_AA", "chain", "mutation"])
data = data.drop(columns=[col for col in data.columns if col.startswith("alt_")])
data = data.drop(columns=[col for col in data.columns if col.startswith("wt_")])

# List of orthologue species
species_list = [
    "Aspergillus niger",
    "Candida albicans",
    "Nakaseomyces glabratus",
    "Candida auris",
    "Candida dubliniensis",
    "Candida lusitaniae",
    "Cryptococcus gattii",
]

# Columns that may contain NaNs
cols_to_impute = [
    "min_dist_to_ZN",
    "proportion_contact_conserved",
]

# Storage for species-specific X matrices
X_ortho_list = []
id_list = []
species_labels = []

# Loop through each orthologous species
for sp in species_list:
    df_sp = data[data["Species"] == sp].copy()
    id_sp = id_index[id_index["Species"] == sp].copy()

    # Drop non-feature columns but keep pos_alignment for merging
    df_sp = df_sp.drop(columns=["Species", "pos_alignment"])

    # Impute NaNs with per-column means
    df_sp[cols_to_impute] = df_sp[cols_to_impute].fillna(df_sp[cols_to_impute].mean())

    # Save features and species identity
    X_ortho_list.append(df_sp)
    id_list.append(id_sp)
    species_labels.extend([sp] * len(df_sp))

# Concatenate feature matrices into final X_ortho in the same order
X_ortho = pd.concat(X_ortho_list, axis=0).reset_index(drop=True)
id_index_sorted = pd.concat(id_list, axis=0).reset_index(drop=True)

# Separate X_ortho into two groups
mask_Cgattii = pd.Series(species_labels) == "Cryptococcus gattii"

X_ortho_CG = X_ortho[mask_Cgattii].reset_index(drop=True)
X_ortho_other = X_ortho[~mask_Cgattii].reset_index(drop=True)

species_CG = np.array(species_labels)[mask_Cgattii]
species_other = np.array(species_labels)[~mask_Cgattii]

id_CG = id_index_sorted[mask_Cgattii].reset_index(drop=True)
id_other = id_index_sorted[~mask_Cgattii].reset_index(drop=True)

# Load trained model
SC_model = joblib.load("../best_model_SC.joblib")
CN_model = joblib.load("../best_model_CN.joblib")

# Predictions
pred_other = SC_model.predict(X_ortho_other)
proba_other = SC_model.predict_proba(X_ortho_other)[:, 1]

pred_CG = CN_model.predict(X_ortho_CG)
proba_CG = CN_model.predict_proba(X_ortho_CG)[:, 1]

df_other = pd.DataFrame(
    {
        "Species": species_other,
        "pos_alignment": id_other["pos_alignment"],
        "position": id_other["position"],
        "wt_AA": id_other["wt_AA"],
        "alt_AA": id_other["alt_AA"],
        "mutation": id_other["mutation"],
        "Prediction": pred_other,
        "Probability of resistance": proba_other,
    }
)

df_CG = pd.DataFrame(
    {
        "Species": species_CG,
        "pos_alignment": id_CG["pos_alignment"],
        "position": id_CG["position"],
        "wt_AA": id_CG["wt_AA"],
        "alt_AA": id_CG["alt_AA"],
        "mutation": id_CG["mutation"],
        "Prediction": pred_CG,
        "Probability of resistance": proba_CG,
    }
)

pred_df = pd.concat([df_other, df_CG], axis=0).reset_index(drop=True)
pred_df["Prediction"] = pred_df["Prediction"].map({1: "resistant", 0: "sensitive"})
pred_df.to_csv("../Table_X_Orthologs_predictions.csv")

# %% Compare result with fungAMR
fungAMR = pd.read_csv("../FungAMR_070425.csv", index_col=0)
fungAMR = fungAMR[
    [
        "species",
        "gene or protein name",
        "drug",
        "mutation",
        "confidence score",
        "ortho_homolog",
        "Strongest resistance evidence reported",
        "Strongest sensitivity evidence reported",
        "ref_seq_uniprot_accession",
    ]
]
fungAMR.rename(columns={"species": "Species"}, inplace=True)
fungAMR_FCY1 = fungAMR[fungAMR["ortho_homolog"] == "Fcy1"]
fungAMR_FCY1.loc[fungAMR_FCY1["Species"] == "Clavispora lusitaniae", "Species"] = (
    "Candida lusitaniae"
)

pred_x_fungAMR = pd.merge(pred_df, fungAMR_FCY1)
