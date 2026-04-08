#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Format data features
Created on Wed Nov 19 11:06:15 2025

@author: alicia-pageau
"""

import os
import glob
import pandas as pd
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

wkdir = '/home/alicia-pageau/Documents/antifungal_project/comparative_dms_fcy1/github/fcy1_gyoza_latest/ML_models/'
os.chdir(wkdir)

amino_acid_mapping = {
    'ALA': 'A', 'CYS': 'C', 'ASP': 'D', 'GLU': 'E', 'PHE': 'F',
    'GLY': 'G', 'HIS': 'H', 'ILE': 'I', 'LYS': 'K', 'LEU': 'L',
    'MET': 'M', 'ASN': 'N', 'PRO': 'P', 'GLN': 'Q', 'ARG': 'R',
    'SER': 'S', 'THR': 'T', 'VAL': 'V', 'TRP': 'W', 'TYR': 'Y'}

# Alignment
alignment = pd.read_csv(f'{wkdir}/features/alignment.csv',index_col=0).rename(columns = {'wt_aa':'wt_AA', 'aa_pos':'position'}).drop(columns=['conservation'])
alignment_ortho = pd.read_csv(f'{wkdir}../../../alignment_FCY1_ortho.csv',index_col=0).rename(columns = {'wt_aa':'wt_AA', 'aa_pos':'position'})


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

def format_gemme_score(file_path):
    gemme = pd.read_table(file_path, sep=" ", quoting=2)
    gemme.index.name = 'alt_AA'
    gemme.reset_index(inplace=True)

    # Melt the DataFrame to long format
    gemme_long = pd.melt(gemme, id_vars=['alt_AA'], var_name="Residue #", value_name="gemme")
    gemme_long['Residue #'] = gemme_long['Residue #'].str.replace('V', '', regex=True)

    gemme_long = gemme_long.astype({'Residue #': 'int32'})
    gemme_long['alt_AA'] = gemme_long['alt_AA'].str.upper()
    gemme_long.rename(columns={'Residue #': 'position'},inplace=True)
    gemme_long.dropna(inplace=True)
    
    return gemme_long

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
resistance_labels = pd.read_csv(f'{wkdir}/../non-gyoza_results/df/resistance_labels.csv')
resistance_labels = resistance_labels[['pos_alignment', 'CN__pos', 'SC__pos', 'CN__wtaa', 'SC__wtaa',
       'conservation', 'alt_aa','CN__label', 'SC__label', 'CN__s', 'SC__s','ds']]
epistasis_labels = pd.read_csv(f'{wkdir}/../non-gyoza_results/df/epistasis_labels.csv') # new classification computed by Soham with an epistatic model
fcy1_dms = pd.merge(resistance_labels,epistasis_labels)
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
Cn_rsa = parse_freesasa_rsa(f"{wkdir}features/CnCD_ref892_rsa.txt")
Cn_rsa['Species'] = 'CN'
Sc_rsa = parse_freesasa_rsa(f"{wkdir}features/ScCD_8VLK_rsa.txt")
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
features = pd.merge(features, alt_props, on='alt_AA')
features = pd.merge(features, ref_props, on='wt_AA')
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


#%% Orthologues ESM scores
esm = pd.read_csv(f'{wkdir}../../../features/FCY1_ortho_esm_scores_03_2026.csv')
esm[['wt_AA', 'position', 'alt_AA']] = esm['mut_name'].str.extract(r'([A-Z])(\d+)([A-Z])')
esm['position'] = esm['position'].astype(int)
esm = esm.rename(columns={'mut_name':'mutation'})
esm['Species'] = esm['seq_id'].str.split('|').str[0].str.replace('_',' ')
esm.drop(columns = 'seq_id', inplace=True)

#%% Orthologues mutateX
foldx = pd.read_csv('/home/alicia-pageau/Documents/antifungal_project/mardy2.0/clean_code/update_jan_2025/github/FungAMR/Figure 2/mutatex_results.csv.gz', index_col=0)
foldx = foldx[foldx['ortho_homolog']=='Fcy1']
#foldx = foldx[~foldx['species'].isin(['Saccharomyces cerevisiae','Cryptococcus neoformans'])]
foldx = foldx[['position', 'wt_AA', 'alt_AA', 'ddG', 'species']]
foldx.rename(columns={'species':'Species'}, inplace = True)

An_ddg = mutatex_format(f'{wkdir}../../../mutatex/results/FCY1An_homodimer_mutations_ddgs.csv',"ddG")
An_ddg['Species'] = 'Aspergillus niger'
Ca_ddg = mutatex_format(f'{wkdir}../../../mutatex/results/FCY1Ca_homodimer_mutations_ddgs.csv',"ddG")
Ca_ddg['Species'] = 'Candida albicans'
# Ng_ddg = mutatex_format(f'{wkdir}../../../mutatex/results/FCY1Cg_monomer_mutations_ddgs.csv',"ddG")
# Ng_ddg['Species'] = 'Nakaseomyces glabratus'

ddg = pd.concat([An_ddg,Ca_ddg]).drop(columns='chain')
ddg = pd.concat([foldx,ddg])

#%% Orthologues GEMME
alignment_dir = f"{wkdir}../../../features/gemme/gemme_msa_03_2026/*/"
gemme_df = {}

for directory in glob.glob(alignment_dir):
    protein_id = os.path.basename(os.path.normpath(directory))
    
    for filename in os.listdir(directory):
        # Check if the file is a regular file (not a directory)
        if filename.endswith("normPred_evolCombi.txt"):
            file_path = os.path.join(directory, filename)
            df = format_gemme_score(file_path)
            
            # Store the DataFrame in the dictionary using the filename as the key
            gemme_df[protein_id] = df

for key, df in gemme_df.items():
    # Add a column named 'uniprot' filled with the key name
    df['uniprot'] = key

# Concatenate all DataFrames in the dictionary values
gemme = pd.concat(gemme_df.values(), ignore_index=True)
gemme.rename(columns={'uniprot':'Species'}, inplace=True)
species_dict = {
    "FCY1Ca": "Candida albicans",
    "FCY1Sc": "Saccharomyces cerevisiae",
    "FCY1Cauris": "Candida auris",
    "FCY1An": "Aspergillus niger",
    "FCY1Cgatti_v2": "Cryptococcus gattii",
    "FCY1Cdubliniensis": "Candida dubliniensis",
    "FCY1Cn": "Cryptococcus neoformans",
    "FCY1Cg": "Nakaseomyces glabratus",
    "FCY1Clusitaniae": "Candida lusitaniae"
}
gemme['Species'] = gemme['Species'].map(species_dict)

#%% Orthologues conservation + aa freq
pattern = f"{wkdir}../../../features/gemme/gemme_msa_03_2026/*/*_jet.res"
files = glob.glob(pattern)
cons = pd.concat(
    (
        pd.read_table(f, sep=r"\s+").assign(Species=os.path.basename(os.path.dirname(f)))
        for f in files
    ),
    ignore_index=True
)
cons['Species'] = cons['Species'].map(species_dict)
cons = cons.rename(columns={'AA':'wt_AA','pos':'position',
                            'freq':'aa_freq','trace':'conservation'}).drop(columns=['chain', 'pc', 'tr'])
cons['wt_AA'] = cons['wt_AA'].map(amino_acid_mapping)

#%% Orthologues RSA

Aniger_rsa = parse_freesasa_rsa(f"{wkdir}../../../features/RSA_update_03_2026/FCY1_Aspergillus_niger_rsa.txt")
Aniger_rsa['Species'] = 'Aspergillus niger'
Calbicans_rsa = parse_freesasa_rsa(f"{wkdir}../../../features/RSA_update_03_2026/FCY1_Candida_albicans_rsa.txt")
Calbicans_rsa['Species'] = 'Candida albicans'
Nglabratus_rsa = parse_freesasa_rsa(f"{wkdir}../../../features/RSA_update_03_2026/FCY1_Nakaseomyces_glabratus_rsa.txt")
Nglabratus_rsa['Species'] = 'Nakaseomyces glabratus'
Cauris_rsa = parse_freesasa_rsa(f"{wkdir}../../../features/RSA_update_03_2026/FCY1_Candida_auris_AFdb_rsa.txt")
Cauris_rsa['Species'] = 'Candida auris'
Cdubliniensis_rsa = parse_freesasa_rsa(f"{wkdir}../../../features/RSA_update_03_2026/FCY1_Candida_dubliniensis_AFdb_rsa.txt")
Cdubliniensis_rsa['Species'] = 'Candida dubliniensis'
Clusitaniae_rsa = parse_freesasa_rsa(f"{wkdir}../../../features/RSA_update_03_2026/FCY1_Candida_lusitaniae_AFdb_rsa.txt")
Clusitaniae_rsa['Species'] = 'Candida lusitaniae'
Cgattii_rsa = parse_freesasa_rsa(f"{wkdir}../../../features/RSA_update_03_2026/FCY1_Cryptococcus_gattii_AFdb_rsa.txt")
Cgattii_rsa['Species'] = 'Cryptococcus gattii'

rsa = pd.concat([Aniger_rsa,Calbicans_rsa,Nglabratus_rsa,Cauris_rsa,Cdubliniensis_rsa,Clusitaniae_rsa,Cgattii_rsa])
rsa['wt_AA'].replace(amino_acid_mapping, inplace=True)

#%% Orthologues Buriedness
Aniger_buriedness = parse_buriedness_csv(f"{wkdir}../../../features/buriedness/FCY1_Aspergillus_niger_buriedness.csv")
Aniger_buriedness['Species'] = 'Aspergillus niger'
Calbicans_buriedness = parse_buriedness_csv(f"{wkdir}../../../features/buriedness/FCY1_Candida_albicans_buriedness.csv")
Calbicans_buriedness['Species'] = 'Candida albicans'
Nglabratus_buriedness = parse_buriedness_csv(f"{wkdir}../../../features/buriedness/FCY1_Nakaseomyces_glabratus_buriedness.csv")
Nglabratus_buriedness['Species'] = 'Nakaseomyces glabratus'
Cauris_buriedness = parse_buriedness_csv(f"{wkdir}../../../features/buriedness/FCY1_Candida_auris_AFdb_buriedness.csv")
Cauris_buriedness['Species'] = 'Candida auris'
Cdubliniensis_buriedness = parse_buriedness_csv(f"{wkdir}../../../features/buriedness/FCY1_Candida_dubliniensis_AFdb_buriedness.csv")
Cdubliniensis_buriedness['Species'] = 'Candida dubliniensis'
Clusitaniae_buriedness = parse_buriedness_csv(f"{wkdir}../../../features/buriedness/FCY1_Candida_lusitaniae_AFdb_buriedness.csv")
Clusitaniae_buriedness['Species'] = 'Candida lusitaniae'
Cgattii_buriedness = parse_buriedness_csv(f"{wkdir}../../../features/buriedness/FCY1_Cryptococcus_gattii_AFdb_buriedness.csv")
Cgattii_buriedness['Species'] = 'Cryptococcus gattii'

buriedness = pd.concat([Aniger_buriedness,Calbicans_buriedness,Nglabratus_buriedness,Cauris_buriedness,Cdubliniensis_buriedness,Clusitaniae_buriedness,Cgattii_buriedness])
buriedness['wt_AA'].replace(amino_acid_mapping, inplace=True)



#%% Orthologues Zinc distance
# Alphafold structures don't have zinc so I can't compute.
# This feature isn't used by the model anyway.
# I'll put SC value for the AlphaFold orthologues
zinc = pd.read_csv(f'{wkdir}../../../features/zinc_dist.csv', index_col=0)
zinc = zinc[zinc['chain']=='A']
species_dict = {
    "CA": "Candida albicans",
    "SC": "Saccharomyces cerevisiae",
    "AN": "Aspergillus niger",
    "CN": "Cryptococcus neoformans",
    "CG": "Nakaseomyces glabratus"
}
zinc['Species'] = zinc['Species'].map(species_dict)

alignment_sc = alignment_ortho[alignment_ortho['Species'] == 'Saccharomyces cerevisiae']
alignment_AF = alignment_ortho[alignment_ortho['Species'].isin(['Candida auris','Candida dubliniensis','Candida lusitaniae','Cryptococcus gattii'])]

alignment_sc = alignment_sc.merge(zinc, on=['Species', 'position'], how='left')[['pos_alignment', 'min_dist_to_ZN']]
zinc_AF = alignment_AF.merge(alignment_sc, on='pos_alignment', how='left').drop(columns='pos_alignment')

zinc = pd.merge(zinc,zinc_AF, how='outer')

#%% Orthologues Contact conservation
contact = pd.read_csv(f'{wkdir}../../../features/conserved_contact_ortho.csv', index_col=0)
contact = contact[contact['chain']=='A'].drop(columns='chain')
contact = pd.merge(contact,alignment_ortho, how='left')
contact = contact.dropna(subset='position')

#%% Orthologues Others features
fcy1_features = pd.read_csv(f'{wkdir}features/S_table_6.csv', index_col=0)
fcy1_features = fcy1_features[['codon', 'wt', 'measured', 'interface', 'r4s_score', 'temp', 'dist_act_site']]
fcy1_features.rename(columns = {'codon':'position','wt':'wt_AA','measured':'alt_AA'}, inplace=True)
fcy1_features['Species'] = 'Saccharomyces cerevisiae'
fcy1_features = pd.merge(fcy1_features, alignment_ortho).drop(columns=['Species','wt_AA','position'])


#%% Merge all orthologues features
features_ortho = pd.merge(esm, ddg)
features_ortho = pd.merge(features_ortho, alignment_ortho)
features_ortho = pd.merge(features_ortho, gemme)
features_ortho = pd.merge(features_ortho, cons)
features_ortho = pd.merge(features_ortho, rsa, how='left')
features_ortho = pd.merge(features_ortho, buriedness, how='left')
features_ortho = pd.merge(features_ortho, zinc, how='left')
features_ortho = pd.merge(features_ortho, contact, how='left')
features_ortho = pd.merge(features_ortho, alt_props, on='alt_AA')
features_ortho = pd.merge(features_ortho, ref_props, on='wt_AA')

numeric_features = features_ortho.select_dtypes(include=[np.number])
corr_matrix = numeric_features.corr().abs()

# Compute features difference (alt - ref)
prop_cols = [col for col in alt_props.columns if col != 'alt_AA']
delta_df = features_ortho[[f'alt_{col[4:]}' for col in prop_cols]].values - \
           features_ortho[[f'wt_{col[4:]}' for col in prop_cols]].values
delta_df = pd.DataFrame(delta_df, columns=[f'delta_{col[4:]}' for col in prop_cols], index=features_ortho.index)
features_ortho = pd.concat([features_ortho, delta_df], axis=1)
features_ortho = features_ortho.drop_duplicates()

def compute_feature_differences(features_ortho, ref_species):

    # 1. Identify numeric feature columns only
    wt_cols = [col for col in ref_props.columns if col != 'wt_AA']

    # 2. Pivot wide
    wide = features_ortho.pivot_table(
        index='pos_alignment',
        columns='Species',
        values=wt_cols,
        aggfunc='first'
    )

    # 3. Reference matrix
    ref = wide.xs(ref_species, level='Species', axis=1)

    # 4. Compute deltas
    delta_frames = []
    for species in wide.columns.get_level_values('Species').unique():
        if species == ref_species:
            continue
        
        sp = wide.xs(species, level='Species', axis=1)

        # align
        sp, ref_aligned = sp.align(ref, join='inner', axis=1)

        # subtraction now ALWAYS numeric
        delta = ref_aligned - sp

        # rename
        delta = delta.rename(columns=lambda c: f'delta_wt_{c[3:]}')
        delta = delta.reset_index()
        delta['Species'] = species
        delta_frames.append(delta)

    delta_all = pd.concat(delta_frames, ignore_index=True)

    # merge back
    merged = features_ortho.merge(
        delta_all,
        on=['pos_alignment', 'Species'],
        how='left'
    )
    return merged.drop_duplicates()

ascomyces = compute_feature_differences(
    features_ortho.loc[~features_ortho['Species'].isin(['Cryptococcus neoformans','Cryptococcus gattii'])],
    ref_species='Saccharomyces cerevisiae'
)

crypto = compute_feature_differences(
    features_ortho.loc[features_ortho['Species'].isin(['Cryptococcus neoformans','Cryptococcus gattii'])],
    ref_species='Cryptococcus neoformans'
)

# Final ML features dataframe
features_ortho_long = pd.concat([ascomyces,crypto])
features_ortho_long.rename(columns={'ddG':'ddG_stability_HM'},inplace = True)
features_ortho_long.to_csv(f"{wkdir}features/FCY1_features_ortho.csv")






















