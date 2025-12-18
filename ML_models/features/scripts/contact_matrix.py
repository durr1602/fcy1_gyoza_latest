#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon May 19 16:14:16 2025

@author: alicia
"""
from Bio.PDB import PDBParser
import numpy as np
import pandas as pd
import os

wkdir = '/home/alicia-pageau/Documents/antifungal_project/comparative_dms_fcy1/'
os.chdir(wkdir)

alignment = pd.read_csv(f'{wkdir}alignment_FCY1_ortho.csv',index_col=0).rename(columns = {'wt_aa':'wt_AA', 'aa_pos':'position'})

alignment_position_dict = {
    (row['Species'], row['position']): row['pos_alignment']
    for _, row in alignment.iterrows()
}

def get_ca_atoms(structure, species):
    ca_atoms = []
    labels = []
    for model in structure:
        for chain in model:
            for residue in chain:
                if 'CA' in residue:
                    chain_id = chain.id
                    res_id = residue.id[1]
                    aln_pos = alignment_position_dict[(species, res_id)] # position in matrix are already alignment position
                    labels.append(f"{chain_id}{aln_pos}")
                    ca_atoms.append(residue['CA'].coord)
    return labels, ca_atoms

def compute_contact_matrix_dist(labels, coords, cutoff=8.0):
    n = len(coords)
    matrix = np.zeros((n, n), dtype=int)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            dist = np.linalg.norm(coords[i] - coords[j])
            matrix[i, j] = dist
    df = pd.DataFrame(matrix, index=labels, columns=labels)
    return df

def compute_contact_matrix_threshold(labels, coords, cutoff=8.0):
    n = len(coords)
    matrix = np.zeros((n, n), dtype=int)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            dist = np.linalg.norm(coords[i] - coords[j])
            if dist < cutoff:
                matrix[i, j] = 1
    df = pd.DataFrame(matrix, index=labels, columns=labels)
    return df

# CN
parser = PDBParser(QUIET=True)
structure = parser.get_structure("protein", f"{wkdir}mutatex/pdb/FCY1Cn_homodimer_formated_v2.pdb")
labels, coords = get_ca_atoms(structure, "CN")
CN_contact_dist = compute_contact_matrix_dist(labels, coords)
CN_contact = compute_contact_matrix_threshold(labels, coords)

# SC
parser = PDBParser(QUIET=True)
structure = parser.get_structure("protein", f"{wkdir}mutatex/pdb/FCY1Sc_closed_dimer_format.pdb")
labels, coords = get_ca_atoms(structure, "SC")
SC_contact_dist = compute_contact_matrix_dist(labels, coords)
SC_contact = compute_contact_matrix_threshold(labels, coords)

# Aspergillus niger
parser = PDBParser(QUIET=True)
structure = parser.get_structure("protein", f"{wkdir}mutatex/pdb/FCY1An_homodimer_formated.pdb")
labels, coords = get_ca_atoms(structure, "AN")
AN_contact_dist = compute_contact_matrix_dist(labels, coords)
AN_contact = compute_contact_matrix_threshold(labels, coords)

# Candida albicans
parser = PDBParser(QUIET=True)
structure = parser.get_structure("protein", f"{wkdir}mutatex/pdb/FCY1Ca_homodimer_formated.pdb")
labels, coords = get_ca_atoms(structure, "CA")
CA_contact_dist = compute_contact_matrix_dist(labels, coords)
CA_contact = compute_contact_matrix_threshold(labels, coords)

# Candida glabrata
parser = PDBParser(QUIET=True)
structure = parser.get_structure("protein", f"{wkdir}mutatex/pdb/FCY1Cg_monomer_formated.pdb")
labels, coords = get_ca_atoms(structure, "CG")
CG_contact_dist = compute_contact_matrix_dist(labels, coords)
CG_contact = compute_contact_matrix_threshold(labels, coords)


# Diff contact matrix
contact_diff = CN_contact_dist - SC_contact_dist
contact_diff = (contact_diff > 5).astype(int) | (contact_diff < -5).astype(int)

# Compute conserved contact proportion per residue - SC vs CN
common_index = CN_contact.index.intersection(SC_contact.index)
CN_contact = CN_contact.loc[common_index,common_index]
SC_contact = SC_contact.loc[common_index,common_index]
assert CN_contact.index.equals(SC_contact.index)

conserved_per_residue = {}
for res in CN_contact.index:
    CN_contacts_set = set(CN_contact.columns[CN_contact.loc[res] == 1])
    SC_contacts_set = set(SC_contact.columns[SC_contact.loc[res] == 1])
    union = CN_contacts_set | SC_contacts_set
    intersection = CN_contacts_set & SC_contacts_set
    if union:
        conserved_per_residue[res] = len(intersection) / len(union)
    else:
        conserved_per_residue[res] = None

conserved_contact_CN = pd.DataFrame.from_dict(conserved_per_residue, orient='index', columns=['proportion_contact_conserved']).reset_index()
conserved_contact_CN[['chain', 'pos_alignment']] = conserved_contact_CN['index'].str.extract(r'^([A-Z])(.+)$')
conserved_contact_CN.drop(columns='index',inplace=True)
conserved_contact_CN['Species'] = 'CN'

#conserved_contact_CN.to_csv(f"{wkdir}features/conserved_contact.csv")

# Compute conserved contact proportion per residue - SC vs AN
common_index = AN_contact.index.intersection(SC_contact.index)
AN_contact = AN_contact.loc[common_index,common_index]
SC_contact = SC_contact.loc[common_index,common_index]
assert AN_contact.index.equals(SC_contact.index)

conserved_per_residue = {}
for res in AN_contact.index:
    AN_contacts_set = set(AN_contact.columns[AN_contact.loc[res] == 1])
    SC_contacts_set = set(SC_contact.columns[SC_contact.loc[res] == 1])
    union = AN_contacts_set | SC_contacts_set
    intersection = AN_contacts_set & SC_contacts_set
    if union:
        conserved_per_residue[res] = len(intersection) / len(union)
    else:
        conserved_per_residue[res] = None

conserved_contact_AN = pd.DataFrame.from_dict(conserved_per_residue, orient='index', columns=['proportion_contact_conserved']).reset_index()
conserved_contact_AN[['chain', 'pos_alignment']] = conserved_contact_AN['index'].str.extract(r'^([A-Z])(.+)$')
conserved_contact_AN.drop(columns='index',inplace=True)
conserved_contact_AN['Species'] = 'AN'

# Compute conserved contact proportion per residue - SC vs CA
common_index = CA_contact.index.intersection(SC_contact.index)
CA_contact = CA_contact.loc[common_index,common_index]
SC_contact = SC_contact.loc[common_index,common_index]
assert CA_contact.index.equals(SC_contact.index)

conserved_per_residue = {}
for res in CA_contact.index:
    CA_contacts_set = set(CA_contact.columns[CA_contact.loc[res] == 1])
    SC_contacts_set = set(SC_contact.columns[SC_contact.loc[res] == 1])
    union = CA_contacts_set | SC_contacts_set
    intersection = CA_contacts_set & SC_contacts_set
    if union:
        conserved_per_residue[res] = len(intersection) / len(union)
    else:
        conserved_per_residue[res] = None

conserved_contact_CA = pd.DataFrame.from_dict(conserved_per_residue, orient='index', columns=['proportion_contact_conserved']).reset_index()
conserved_contact_CA[['chain', 'pos_alignment']] = conserved_contact_CA['index'].str.extract(r'^([A-Z])(.+)$')
conserved_contact_CA.drop(columns='index',inplace=True)
conserved_contact_CA['Species'] = 'CA'

# Compute conserved contact proportion per residue - SC vs CG
common_index = CG_contact.index.intersection(SC_contact.index)
CG_contact = CG_contact.loc[common_index,common_index]
SC_contact = SC_contact.loc[common_index,common_index]
assert CG_contact.index.equals(SC_contact.index)

conserved_per_residue = {}
for res in CG_contact.index:
    CG_contacts_set = set(CG_contact.columns[CG_contact.loc[res] == 1])
    SC_contacts_set = set(SC_contact.columns[SC_contact.loc[res] == 1])
    union = CG_contacts_set | SC_contacts_set
    intersection = CG_contacts_set & SC_contacts_set
    if union:
        conserved_per_residue[res] = len(intersection) / len(union)
    else:
        conserved_per_residue[res] = None

conserved_contact_CG = pd.DataFrame.from_dict(conserved_per_residue, orient='index', columns=['proportion_contact_conserved']).reset_index()
conserved_contact_CG[['chain', 'pos_alignment']] = conserved_contact_CG['index'].str.extract(r'^([A-Z])(.+)$')
conserved_contact_CG.drop(columns='index',inplace=True)
conserved_contact_CG['Species'] = 'CG'

# Merging
conserved_contact = pd.concat([conserved_contact_CN,conserved_contact_AN,
                               conserved_contact_CA,conserved_contact_CG])
conserved_contact['pos_alignment'] = conserved_contact['pos_alignment'].astype(int)
#conserved_contact.to_csv(f"{wkdir}features/conserved_contact_ortho.csv")


## Old version
# CN_contact = pd.read_table(f'{wkdir}/features/FCY1Cn_contacts.txt',skiprows=8,header=None,delim_whitespace=True).drop(columns=[3,7,8])
# CN_contact[0] = CN_contact[0].str.lstrip("/")
# CN_contact[4] = CN_contact[4].str.lstrip("/")
# CN_contact = CN_contact[CN_contact[4]!='Z']
# CN_contact.columns = ['chain1','wt_AA1','position1','chain2','wt_AA2','position2','distance']
# CN_contact = CN_contact.loc[(CN_contact['chain1']=='A')&(CN_contact['chain2']=='A')] # only monomer contact
# CN_contact = CN_contact[['position1','position2', 'distance']]
# CN_contact['Species'] = 'CN'
# CN_contact = pd.merge(CN_contact, alignment[['position','pos_alignment','Species']].rename(columns={'position': 'position1', 'pos_alignment': 'pos_alignment1'}), on=['position1','Species'])
# CN_contact = pd.merge(CN_contact, alignment[['position','pos_alignment','Species']].rename(columns={'position': 'position2', 'pos_alignment': 'pos_alignment2'}), on=['position2','Species'])
# CN_contact_matrix = CN_contact.pivot(columns = 'pos_alignment2', index= 'pos_alignment1', values = 'distance')

# SC_contact = pd.read_table(f'{wkdir}/features/FCY1Sc_contacts.txt',skiprows=8,header=None,delim_whitespace=True).drop(columns=[3,7,8])
# SC_contact[0] = SC_contact[0].str.lstrip("/")
# SC_contact[4] = SC_contact[4].str.lstrip("/")
# SC_contact = SC_contact[SC_contact[4]!='Z']
# SC_contact.columns = ['chain1','wt_AA1','position1','chain2','wt_AA2','position2','distance']
# SC_contact = SC_contact.loc[(SC_contact['chain1']=='A')&(SC_contact['chain2']=='A')]
# SC_contact = SC_contact[['position1','position2','distance']]
# SC_contact['Species'] = 'SC'
# SC_contact = pd.merge(SC_contact, alignment[['position','pos_alignment','Species']].rename(columns={'position': 'position1', 'pos_alignment': 'pos_alignment1'}), on=['position1','Species'])
# SC_contact = pd.merge(SC_contact, alignment[['position','pos_alignment','Species']].rename(columns={'position': 'position2', 'pos_alignment': 'pos_alignment2'}), on=['position2','Species'])

# contact = pd.merge(CN_contact[['pos_alignment1', 'pos_alignment2','Species','distance']], SC_contact[['pos_alignment1', 'pos_alignment2','Species','distance']], on=['pos_alignment1', 'pos_alignment2'], how = 'outer').drop_duplicates()
# contact_diff = contact.loc[~((contact['Species_x']=='CN')&(contact['Species_y']=='SC'))]





