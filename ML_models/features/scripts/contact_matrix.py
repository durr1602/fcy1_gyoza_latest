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

wkdir = "/home/alicia-pageau/Documents/antifungal_project/comparative_dms_fcy1/"
os.chdir(wkdir)

alignment = pd.read_csv(f"{wkdir}alignment_FCY1_ortho.csv", index_col=0).rename(
    columns={"wt_aa": "wt_AA", "aa_pos": "position"}
)

alignment_position_dict = {
    (row["Species"], row["position"]): row["pos_alignment"]
    for _, row in alignment.iterrows()
}


def get_ca_atoms(structure, species):
    ca_atoms = []
    labels = []
    for model in structure:
        for chain in model:
            for residue in chain:
                if "CA" in residue:
                    chain_id = chain.id
                    res_id = residue.id[1]
                    aln_pos = alignment_position_dict[
                        (species, res_id)
                    ]  # position in matrix are already alignment position
                    labels.append(f"{chain_id}{aln_pos}")
                    ca_atoms.append(residue["CA"].coord)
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


def compute_conserved_contacts(query_contact, ref_contact, species_code):
    """
    Compute per-residue conserved contact proportions between a query species
    and a reference species (e.g., SC).

    Parameters
    ----------
    query_contact : pd.DataFrame
        Binary contact matrix (residues x residues) for the query species.
    ref_contact : pd.DataFrame
        Binary contact matrix for the reference species.
    species_code : str
        Identifier for the query species (e.g., 'AN', 'CA').

    Returns
    -------
    pd.DataFrame
        Columns: chain, pos_alignment, proportion_contact_conserved, Species
    """

    # --- 1. ensure matching residues ---
    common_index = query_contact.index.intersection(ref_contact.index)
    query_contact = query_contact.loc[common_index, common_index]
    ref_contact = ref_contact.loc[common_index, common_index]
    assert query_contact.index.equals(ref_contact.index)

    # --- 2. compute conserved contact proportion per residue ---
    conserved = {}
    for res in query_contact.index:
        q_set = set(query_contact.columns[query_contact.loc[res] == 1])
        r_set = set(ref_contact.columns[ref_contact.loc[res] == 1])

        union = q_set | r_set
        intersection = q_set & r_set

        conserved[res] = len(intersection) / len(union) if union else None

    # --- 3. format output ---
    df = pd.DataFrame.from_dict(
        conserved, orient="index", columns=["proportion_contact_conserved"]
    ).reset_index()

    df[["chain", "pos_alignment"]] = df["index"].str.extract(r"^([A-Z])(.+)$")
    df.drop(columns="index", inplace=True)
    df["Species"] = species_code

    return df


## Compute contact matrix
# CN
parser = PDBParser(QUIET=True)
structure = parser.get_structure(
    "protein", f"{wkdir}mutatex/pdb/FCY1Cn_homodimer_formated_v2.pdb"
)
labels, coords = get_ca_atoms(structure, "Cryptococcus neoformans")
CN_contact_dist = compute_contact_matrix_dist(labels, coords)
CN_contact = compute_contact_matrix_threshold(labels, coords)

# SC
parser = PDBParser(QUIET=True)
structure = parser.get_structure(
    "protein", f"{wkdir}mutatex/pdb/FCY1Sc_closed_dimer_format.pdb"
)
labels, coords = get_ca_atoms(structure, "Saccharomyces cerevisiae")
SC_contact_dist = compute_contact_matrix_dist(labels, coords)
SC_contact = compute_contact_matrix_threshold(labels, coords)

# Aspergillus niger
parser = PDBParser(QUIET=True)
structure = parser.get_structure(
    "protein", f"{wkdir}mutatex/pdb/FCY1An_homodimer_formated.pdb"
)
labels, coords = get_ca_atoms(structure, "Aspergillus niger")
Aniger_contact_dist = compute_contact_matrix_dist(labels, coords)
Aniger_contact = compute_contact_matrix_threshold(labels, coords)

# Candida albicans
parser = PDBParser(QUIET=True)
structure = parser.get_structure(
    "protein", f"{wkdir}mutatex/pdb/FCY1Ca_homodimer_formated.pdb"
)
labels, coords = get_ca_atoms(structure, "Candida albicans")
Calbicans_contact_dist = compute_contact_matrix_dist(labels, coords)
Calbicans_contact = compute_contact_matrix_threshold(labels, coords)

# Candida glabrata
parser = PDBParser(QUIET=True)
structure = parser.get_structure(
    "protein", f"{wkdir}mutatex/pdb/FCY1Cg_monomer_formated.pdb"
)
labels, coords = get_ca_atoms(structure, "Nakaseomyces glabratus")
Cglabrata_contact_dist = compute_contact_matrix_dist(labels, coords)
Cglabrata_contact = compute_contact_matrix_threshold(labels, coords)

# Candida auris
parser = PDBParser(QUIET=True)
structure = parser.get_structure("protein", f"{wkdir}pdb/FCY1_Candida_auris_AFdb.pdb")
labels, coords = get_ca_atoms(structure, "Candida auris")
Cauris_contact_dist = compute_contact_matrix_dist(labels, coords)
Cauris_contact = compute_contact_matrix_threshold(labels, coords)

# Candida dubliniensis
parser = PDBParser(QUIET=True)
structure = parser.get_structure("protein", f"{wkdir}pdb/FCY1_Candida_auris_AFdb.pdb")
labels, coords = get_ca_atoms(structure, "Candida dubliniensis")
Cdubliniensis_contact_dist = compute_contact_matrix_dist(labels, coords)
Cdubliniensis_contact = compute_contact_matrix_threshold(labels, coords)

# Candida lusitaniae
parser = PDBParser(QUIET=True)
structure = parser.get_structure("protein", f"{wkdir}pdb/FCY1_Candida_auris_AFdb.pdb")
labels, coords = get_ca_atoms(structure, "Candida lusitaniae")
Clusitaniae_contact_dist = compute_contact_matrix_dist(labels, coords)
Clusitaniae_contact = compute_contact_matrix_threshold(labels, coords)

# Cryptococcus gattii
parser = PDBParser(QUIET=True)
structure = parser.get_structure("protein", f"{wkdir}pdb/FCY1_Candida_auris_AFdb.pdb")
labels, coords = get_ca_atoms(structure, "Cryptococcus gattii")
Cgattii_contact_dist = compute_contact_matrix_dist(labels, coords)
Cgattii_contact = compute_contact_matrix_threshold(labels, coords)


# Diff contact matrix
contact_diff = CN_contact_dist - SC_contact_dist
contact_diff = (contact_diff > 5).astype(int) | (contact_diff < -5).astype(int)

## Compute conserved contact proportion per residue - SC vs Ortho
conserved_contact_CN = compute_conserved_contacts(CN_contact, SC_contact, "CN")
# conserved_contact_CN.to_csv(f"{wkdir}features/conserved_contact.csv")

conserved_contact_Aniger = compute_conserved_contacts(
    Aniger_contact, SC_contact, "Aspergillus niger"
)
conserved_contact_Calbicans = compute_conserved_contacts(
    Calbicans_contact, SC_contact, "Candida albicans"
)
conserved_contact_Cglabrata = compute_conserved_contacts(
    Cglabrata_contact, SC_contact, "Nakaseomyces glabratus"
)
conserved_contact_Cauris = compute_conserved_contacts(
    Cauris_contact, SC_contact, "Candida auris"
)
conserved_contact_Cdubliniensis = compute_conserved_contacts(
    Cdubliniensis_contact, SC_contact, "Candida dubliniensis"
)
conserved_contact_Clusitaniae = compute_conserved_contacts(
    Clusitaniae_contact, SC_contact, "Candida lusitaniae"
)
conserved_contact_Cgattii = compute_conserved_contacts(
    Cgattii_contact, SC_contact, "Cryptococcus gattii"
)


# Merging
conserved_contact = pd.concat(
    [
        conserved_contact_Aniger,
        conserved_contact_Calbicans,
        conserved_contact_Cglabrata,
        conserved_contact_Cauris,
        conserved_contact_Cdubliniensis,
        conserved_contact_Clusitaniae,
        conserved_contact_Cgattii,
    ]
)
conserved_contact["pos_alignment"] = conserved_contact["pos_alignment"].astype(int)
# conserved_contact.to_csv(f"{wkdir}features/conserved_contact_ortho.csv")
