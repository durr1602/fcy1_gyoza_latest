#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jun  1 14:28:46 2026

@author: alicia-pageau
"""
import os
import glob
import pandas as pd
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform


wkdir = "/home/alicia-pageau/Documents/antifungal_project/comparative_dms_fcy1/github/fcy1_gyoza_latest/ML_models/scripts"
os.chdir(wkdir)


# Interface
interface = pd.read_csv("../features/S_table_6.csv", index_col=0)[['wt','codon','interface']]
interface.rename(columns={'wt':'SC__wtaa', 'codon':'SC__pos'},inplace=True)
interface['Species']='SC'

# Epistasis label
epistasis_labels = pd.read_csv(
    "../../non-gyoza_results/df/epistasis_labels.csv"
)  # Classification computed with an epistatic model


fcy1_dms = pd.merge(epistasis_labels, interface, on=['SC__wtaa','SC__pos'], how='left').drop_duplicates()



# Analysis
data = fcy1_dms.copy()
data["interface"] = data["interface"].map({1: 'yes', 0.75:'yes', 0: 'no'})

data_pos = data[['Species','SC__wtaa','alt_aa','SC__pos','interface', 'epistasis_label']]
data_pos['epistasis_label_pos'] = (
    data_pos.groupby('SC__pos')['epistasis_label']
      .transform(lambda x: 'yes' if (x == 'yes').any() else 'no')
)
data_pos = data_pos[['Species','SC__wtaa','SC__pos','interface', 'epistasis_label_pos']].drop_duplicates()


# Perform chi-square test
from scipy.stats import chi2_contingency

contingency_table = pd.crosstab(
    data["interface"], data["epistasis_label"], dropna=False
)
chi2, p, dof, expected = chi2_contingency(contingency_table)
print('Chi-square test per mutation')
print(f"Chi-square statistic: {chi2}")
print(f"P-value: {p}")

contingency_table_pos = pd.crosstab(
    data_pos["interface"], data_pos["epistasis_label_pos"], dropna=False
)
chi2, p, dof, expected = chi2_contingency(contingency_table_pos)
print('Chi-square test per position with at least 1 epistatic mutation')
print(f"Chi-square statistic: {chi2}")
print(f"P-value: {p}")
