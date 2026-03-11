#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Format data features
Created on Wed Nov 19 11:06:15 2025

@author: alicia-pageau
"""

import os
import pandas as pd
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, ttest_ind, chi2_contingency
from statsmodels.stats.multitest import multipletests
from sklearn.preprocessing import StandardScaler



wkdir = '/home/alicia-pageau/Documents/antifungal_project/comparative_dms_fcy1/github/fcy1_gyoza_latest/ML_models/'
os.chdir(wkdir)

amino_acid_mapping = {
    'ALA': 'A', 'CYS': 'C', 'ASP': 'D', 'GLU': 'E', 'PHE': 'F',
    'GLY': 'G', 'HIS': 'H', 'ILE': 'I', 'LYS': 'K', 'LEU': 'L',
    'MET': 'M', 'ASN': 'N', 'PRO': 'P', 'GLN': 'Q', 'ARG': 'R',
    'SER': 'S', 'THR': 'T', 'VAL': 'V', 'TRP': 'W', 'TYR': 'Y'}

# Alignment
alignment = pd.read_csv(f'{wkdir}/features/alignment.csv',index_col=0).rename(columns = {'wt_aa':'wt_AA', 'aa_pos':'position'}).drop(columns=['conservation'])

#%% Functions
def mutatex_format(file,var):
    df = pd.read_csv(file)#.drop(columns=['chain ID'])
    df = pd.melt(df, id_vars=['Residue #','WT residue type','chain ID'], var_name="aa", value_name=var)
    df.rename(columns = {'Residue #':'position', 'WT residue type':'wt_AA', 
                         'aa':'alt_AA', 'chain ID':'chain'}, inplace=True)
    df = df.astype({'position': 'str'})
    df['position'] = df['position'].str.replace(r'^[0-9]+_.B', '', regex=True)
    df = df.astype({'position': 'int32'})
    return df

def parse_freesasa_rsa(rsa_file: str, chain: str = "A", scale01: bool = False) -> pd.DataFrame:
    """
    Parse FreeSASA .rsa file and return a simplified DataFrame.

    Parameters
    ----------
    rsa_file : str
        Path to .rsa file
    chain : str, optional
        Chain identifier to filter (default "A")
    scale01 : bool, optional
        If True, return RSA values on 0-1 scale instead of percentage

    Returns
    -------
    pd.DataFrame with columns: wt_AA, position, RSA
    """
    data = []
    with open(rsa_file) as f:
        for line in f:
            if line.startswith("RES"):
                parts = line.split()
                data.append(parts)

    df = pd.DataFrame(data, columns=[
        "RES", "AA", "Chain", "ResNum",
        "AllAtoms_ABS", "AllAtoms_REL",
        "TotalSide_ABS", "TotalSide_REL",
        "MainChain_ABS", "MainChain_REL",
        "NonPolar_ABS", "NonPolar_REL",
        "AllPolar_ABS", "AllPolar_REL"
    ])

    # Convert numeric
    df["ResNum"] = pd.to_numeric(df["ResNum"], errors="coerce", downcast="integer")
    df["AllAtoms_REL"] = pd.to_numeric(df["AllAtoms_REL"], errors="coerce")

    # Keep only requested chain and valid residues
    df = df[(df["Chain"] == chain) & (df["ResNum"] > 0)]

    # Rename columns
    df = df.rename(columns={
        "AA": "wt_AA",
        "ResNum": "position",
        "AllAtoms_REL": "RSA"
    })[["wt_AA", "position", "RSA"]]

    # Scale to [0,1] if requested
    if scale01:
        df["RSA"] = df["RSA"] / 100.0

    return df

def parse_buriedness_csv(csv_file: str, chain: str = "A") -> pd.DataFrame:
    """
    Parse a buriedness CSV file and extract chain, residue, and position.

    Parameters
    ----------
    csv_file : str
        Path to the buriedness CSV file.
    chain : str, optional
        Chain to keep (default "A").

    Returns
    -------
    pd.DataFrame
        Cleaned DataFrame with columns: chain, wt_AA, position, plus other features.
    """
    df = pd.read_csv(csv_file)

    # Extract chain, residue, and position from string
    df[["chain", "wt_AA", "position"]] = df["Residue (chain+name+position)"].str.extract(
        r"([A-Z])([A-Z]{3})(\d+)"
    )
    df = df.dropna(subset='position')
    df["position"] = df["position"].astype(int)
    
    # Keep only requested chain and valid residues
    df = df[(df["chain"] == chain) & (df["position"] > 0)]

    # Drop original residue column and chain
    df = df.drop(columns=["Residue (chain+name+position)",'chain'])

    return df

#%% DMS data
label = pd.read_csv(f'{wkdir}/../non-gyoza_results/df/resistance_labels.csv')
label = label[['pos_alignment', 'CN__pos', 'SC__pos', 'CN__wtaa', 'SC__wtaa',
       'conservation', 'alt_aa','CN__label', 'SC__label', 'CN__s', 'SC__s','ds']]
fcy1_dms = pd.read_csv(f'{wkdir}/../non-gyoza_results/df/epistasis_labels.csv') # new classification computed by Soham with an epistatic model
fcy1_dms = pd.merge(label,fcy1_dms)
fcy1_dms.rename(columns = {'position_aln':'pos_alignment','alt_aa':'alt_AA'}, inplace=True)

fcy1_dms_long = pd.melt(fcy1_dms, id_vars=['pos_alignment', 'alt_AA','shift_CN','fdr_epistasis','ds'], var_name="Species", value_name='phenotype',value_vars=['SC__s','CN__s'])#['beta_SC','beta_CN']
fcy1_dms_long['Species'] = fcy1_dms_long['Species'].str.replace('__s', '')
label = fcy1_dms.melt(id_vars=['pos_alignment','alt_AA'],value_vars=['SC__label', 'CN__label'],var_name='Species', value_name='label')
label['Species'] = label['Species'].str.replace('__label', '')
fcy1_dms_long = pd.merge(fcy1_dms_long, label, on = ['Species','pos_alignment','alt_AA'])
fcy1_dms_long = pd.merge(fcy1_dms_long, alignment, how = 'outer')

#%% ESM scores
esm = pd.read_csv(f'{wkdir}features/FCY1_ortho_esm_missense_effect_scores.csv')
esm[['wt_AA', 'position', 'alt_AA']] = esm['mut_name'].str.extract(r'([A-Z])(\d+)([A-Z])')
esm['position'] = esm['position'].astype(int)
esm = esm.rename(columns={'mut_name':'mutation'})
esm['Species'] = esm['seq_id'].str.split('_').str[0].str.upper()
esm.drop(columns = 'seq_id', inplace=True)

#%% mutateX 
Cn_ddg = mutatex_format(f'{wkdir}features/FCY1Cn_homodimer_formated_mutations_ddgs.csv',"ddG_stability_HM")
Cn_ddg['Species'] = 'CN'
Sc_ddg = mutatex_format(f'{wkdir}features/FCY1Sc_closed_homodimer_mutations_ddgs.csv',"ddG_stability_HM")
Sc_ddg['Species'] = 'SC'

ddg = pd.concat([Cn_ddg,Sc_ddg]).drop(columns='chain')

#%% GEMME
gemme = pd.read_csv(f'{wkdir}features/gemme_scores_fcy1_ortho.csv', index_col=0)
gemme.rename(columns={'species':'Species'}, inplace=True)

#%% Conservation + aa_freq
Cn_cons = pd.read_table(f'{wkdir}features/Cn_jet.res', sep=r"\s+")
Cn_cons['Species'] = 'CN'
Sc_cons = pd.read_table(f'{wkdir}features/Sc_jet.res', sep=r"\s+")
Sc_cons['Species'] = 'SC'

cons = pd.concat([Cn_cons,Sc_cons])
cons = cons.rename(columns={'AA':'wt_AA','pos':'position',
                            'freq':'aa_freq','trace':'conservation'}).drop(columns=['chain', 'pc', 'tr'])
cons['wt_AA'] = cons['wt_AA'].map(amino_acid_mapping)

#%% RSA
Cn_rsa = parse_freesasa_rsa(f"{wkdir}features/FCY1Cn_v2_rsa.txt")
Cn_rsa['Species'] = 'CN'
Sc_rsa = parse_freesasa_rsa(f"{wkdir}features/FCY1Sc_rsa.txt")
Sc_rsa['Species'] = 'SC'

rsa = pd.concat([Cn_rsa,Sc_rsa])
rsa['wt_AA'] = rsa['wt_AA'].map(amino_acid_mapping)

#%% Buriedness
Cn_buriedness = parse_buriedness_csv(f"{wkdir}/features/buriedness_FCY1Cn_325204.csv")
Cn_buriedness['Species'] = 'CN'
Sc_buriedness = parse_buriedness_csv(f"{wkdir}/features/buriedness_FCY1Sc_closed.csv")
Sc_buriedness['Species'] = 'SC'

buriedness = pd.concat([Cn_buriedness,Sc_buriedness])
buriedness['wt_AA'] = buriedness['wt_AA'].map(amino_acid_mapping)

#%% Zinc distance
zinc = pd.read_csv(f'{wkdir}features/zinc_dist.csv', index_col=0)
zinc = zinc[zinc['chain']=='A']

#%% Contact conservation
contact = pd.read_csv(f'{wkdir}features/conserved_contact.csv', index_col=0)
contact = contact[contact['chain']=='A'].drop(columns=['chain','Species'])
contact = pd.merge(contact,alignment)

#%% Evolutionary couplings data
evo = pd.read_excel('/home/alicia-pageau/Downloads/coupled_sites_environment_0.99.xlsx')
evo = evo[['pos_alignment','alt_aa','site type']].rename(columns={'alt_aa':'alt_AA'}).fillna('not coupled') # set same coupling env for both species at aligned pos


#%% AA properties
aa = pd.read_table(f'{wkdir}features/aminoAcidProperties.txt')
id_col = 'Aminoacid.1.letter'
numeric_aa = aa.select_dtypes(include=[np.number])
corr_matrix = numeric_aa.corr().abs()

# Feature clustering to reduce redundancy
distance_matrix = 1 - corr_matrix # 1. Convert correlation to distance
linkage_matrix = linkage(squareform(distance_matrix), method='average') # 2. Hierarchical clustering
clusters = fcluster(linkage_matrix, t=0.3, criterion='distance') # 3. Form clusters of highly correlated features (threshold = 0.15 → corr > 0.85)
cluster_map = pd.Series(clusters, index=corr_matrix.columns) # 4. Build cluster groups
selected_features = []

# Loop through each cluster and pick one representative feature
for cluster_id in np.unique(clusters):
    cluster_features = cluster_map[cluster_map == cluster_id].index.tolist()
    if len(cluster_features) == 1:
        selected_features.append(cluster_features[0])
    else:
        # Compute median correlation to all other features in the group
        median_corrs = corr_matrix.loc[cluster_features, cluster_features].median()
        best_feature = median_corrs.idxmax()  # feature with highest median correlation in the cluster
        selected_features.append(best_feature)

aa_reduced = aa[[id_col] + selected_features] # 5. Subset the original DataFrame

# Create alt-AA and ref-AA property tables
alt_props = aa_reduced.add_prefix('alt_')
alt_props = alt_props.rename(columns={'alt_Aminoacid.1.letter': 'alt_AA'})

ref_props = aa_reduced.add_prefix('wt_')
ref_props = ref_props.rename(columns={'wt_Aminoacid.1.letter': 'wt_AA'})

#%% Others features
fcy1_features = pd.read_csv(f'{wkdir}features/S_table_6.csv', index_col=0)
fcy1_features = fcy1_features[['codon', 'wt', 'measured', 'interface', 'r4s_score', 'temp', 'dist_act_site']]
fcy1_features.rename(columns = {'codon':'position','wt':'wt_AA','measured':'alt_AA'}, inplace=True)
fcy1_features['Species'] = 'SC'
fcy1_features = pd.merge(fcy1_features, alignment).drop(columns=['Species','wt_AA','position'])


#%% Merge all features
features = pd.merge(esm, ddg)
features = pd.merge(features, gemme)
features = pd.merge(features, cons)
features = pd.merge(features, rsa)
features = pd.merge(features, buriedness)
features = pd.merge(features, zinc)
features = pd.merge(features, contact)
features = pd.merge(features, evo, how = 'left')
features = pd.merge(features, alt_props, on='alt_AA')
features = pd.merge(features, ref_props, on='wt_AA')
features['site type'].fillna('not coupled', inplace=True)
#features = pd.merge(features, fcy1_features)

numeric_features = features.select_dtypes(include=[np.number])
corr_matrix = numeric_features.corr().abs()

# Compute features difference (alt - ref)
prop_cols = [col for col in alt_props.columns if col != 'alt_AA']
delta_df = features[[f'alt_{col[4:]}' for col in prop_cols]].values - \
           features[[f'wt_{col[4:]}' for col in prop_cols]].values
delta_df = pd.DataFrame(delta_df, columns=[f'delta_{col[4:]}' for col in prop_cols], index=features.index)
features = pd.concat([features, delta_df], axis=1)
features = features.drop_duplicates()

# Compute features difference (ref CN - ref SC)
wt_cols = [col for col in ref_props.columns if col != 'wt_AA']
wide = features.pivot_table(index='pos_alignment', columns='Species', values=wt_cols, aggfunc='first')
cn = wide.xs('CN', level='Species', axis=1)
sc = wide.xs('SC', level='Species', axis=1)
cn, sc = cn.align(sc, join='inner', axis=1)
delta_df = (cn - sc).rename(columns=lambda c: f'delta_wt_{c[3:]}')
delta_df = delta_df.reset_index().fillna(0)
features = pd.merge(features, delta_df, on='pos_alignment')
features = features.drop_duplicates()

# Final ML features dataframe
data_long = pd.merge(features, fcy1_dms_long, how='left')
data_long.to_csv(f"{wkdir}features/FCY1_features.csv")


#%% Features relation with epistasis

# Check link between evo coupling data and epistasis
table = pd.crosstab(data_long['fdr_epistasis'], data_long['site type'])  # both categorical
chi2, p, dof, expected = chi2_contingency(table)

print(table)
print("chi2 =", chi2, "p =", p)

# Split numeric features into two groups based on epistasis ---
df_num = (data_long.select_dtypes(include=['number'])
          .drop(columns=['pos_alignment', 'shift_CN', 'position', 'phenotype'], errors='ignore'))
df_num = df_num.loc[:, ~df_num.columns.str.startswith(('alt_', 'wt_'))]

group1 = df_num[data_long['fdr_epistasis'] == "yes"]   # epistatic mutations
group2 = df_num[data_long['fdr_epistasis'] == "no"]    # non-epistatic mutations

# Run independent t-tests per feature
results = {}
p_values = []

for column in df_num.columns:
    # Welch's t-test is the default (better for unequal variances)
    stat, p_value = ttest_ind(group1[column], group2[column], nan_policy='omit')
    
    results[column] = {
        't-stat': stat,
        'p-value': p_value
    }
    p_values.append(p_value)

# Multiple testing correction (FDR Benjamini-Hochberg)
reject, pvals_corrected, _, _ = multipletests(
    p_values,
    alpha=0.05,
    method='fdr_bh'
)

for col, padj, rej in zip(df_num.columns, pvals_corrected, reject):
    results[col]['p-adj'] = padj
    results[col]['reject_null'] = rej

# Convert to DataFrame
t_test_results = pd.DataFrame(results).T


# Identify features significantly different between groups
significative_features = (
    t_test_results
    .query("reject_null == True")
    .sort_values('p-adj')
    .index
)


# Violin plot
sns.set_theme(style="whitegrid")   # global nice theme

for feature in significative_features:

    fig, ax = plt.subplots(figsize=(10, 8))
    palette = ["#7EC8E3", "#C5C5C5"]  # light blue + soft gray

    sns.violinplot(
        data=data_long,
        x="fdr_epistasis",
        y=feature,
        hue="Species",
        palette=palette,
        linewidth=1,
        inner="quartile",
        cut=0,
        ax=ax
    )

    ax.set_xlabel("Epistasic variant", fontsize=14, labelpad=10)
    ax.set_ylabel(feature.replace("_", " "), fontsize=14, labelpad=10)
    ax.tick_params(axis="both", labelsize=12)

    ax.legend(title="Species", bbox_to_anchor=(1.05, 1), loc="upper left") 
    ax.grid(axis='y', color="0.9", linestyle="--", linewidth=0.7)

    sns.despine(left=True, bottom=True)

    plt.tight_layout()
    plt.show()
