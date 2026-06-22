#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon May 19 11:07:41 2025

@author: alicia
"""

from Bio import PDB
import pandas as pd
import numpy as np
import os

wkdir = "/home/alicia-pageau/Documents/antifungal_project/comparative_dms_fcy1/"
os.chdir(wkdir)

amino_acid_mapping = {
    "ALA": "A",
    "CYS": "C",
    "ASP": "D",
    "GLU": "E",
    "PHE": "F",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LYS": "K",
    "LEU": "L",
    "MET": "M",
    "ASN": "N",
    "PRO": "P",
    "GLN": "Q",
    "ARG": "R",
    "SER": "S",
    "THR": "T",
    "VAL": "V",
    "TRP": "W",
    "TYR": "Y",
}


def compute_min_distances_to_zn(pdb_file, chain_id):
    parser = PDB.PDBParser(QUIET=True)
    structure = parser.get_structure("protein", pdb_file)

    model = structure[0]  # use the first model
    chain = model[chain_id]

    # Get coordinates of ZN atom(s) in the chain
    zn_atoms = [atom for residue in chain for atom in residue if atom.element == "ZN"]

    if not zn_atoms:
        print(f"No ZN atom found in chain {chain_id}")
        return pd.DataFrame()

    # For now, assume one ZN atom
    zn_coord = zn_atoms[0].coord

    results = []

    for residue in chain:
        res_id = residue.get_id()
        if res_id[0] != " ":  # skip hetero/water
            continue
        resi = res_id[1]
        resn = residue.get_resname()

        # Calculate min distance from any atom in residue to ZN
        min_dist = float("inf")
        for atom in residue:
            dist = np.linalg.norm(atom.coord - zn_coord)
            if dist < min_dist:
                min_dist = dist

        results.append(
            {
                "position": resi,
                "wt_AA": resn,
                "chain": chain_id,
                "min_dist_to_ZN": min_dist,
            }
        )

    return pd.DataFrame(results)


SC_A_zinc = compute_min_distances_to_zn(
    f"{wkdir}features/FCY1Sc_closed_distance_zn.pdb", "A"
)
SC_B_zinc = compute_min_distances_to_zn(
    f"{wkdir}features/FCY1Sc_closed_distance_zn.pdb", "B"
)
SC_zinc = pd.concat([SC_A_zinc, SC_B_zinc])
SC_zinc["Species"] = "SC"
SC_zinc["wt_AA"].replace(amino_acid_mapping, inplace=True)

CN_A_zinc = compute_min_distances_to_zn(
    f"{wkdir}features/FCY1Cn_homodimer_v2_distance_zn.pdb", "A"
)
CN_B_zinc = compute_min_distances_to_zn(
    f"{wkdir}features/FCY1Cn_homodimer_v2_distance_zn.pdb", "B"
)
CN_zinc = pd.concat([CN_A_zinc, CN_B_zinc])
CN_zinc["Species"] = "CN"
CN_zinc["wt_AA"].replace(amino_acid_mapping, inplace=True)

AN_A_zinc = compute_min_distances_to_zn(
    f"{wkdir}mutatex/pdb/FCY1An_homodimer_formated.pdb", "A"
)
AN_B_zinc = compute_min_distances_to_zn(
    f"{wkdir}mutatex/pdb/FCY1An_homodimer_formated.pdb", "B"
)
AN_zinc = pd.concat([AN_A_zinc, AN_B_zinc])
AN_zinc["Species"] = "AN"
AN_zinc["wt_AA"].replace(amino_acid_mapping, inplace=True)

CA_A_zinc = compute_min_distances_to_zn(
    f"{wkdir}mutatex/pdb/FCY1Ca_homodimer_formated.pdb", "A"
)
CA_B_zinc = compute_min_distances_to_zn(
    f"{wkdir}mutatex/pdb/FCY1Ca_homodimer_formated.pdb", "B"
)
CA_zinc = pd.concat([CA_A_zinc, CA_B_zinc])
CA_zinc["Species"] = "CA"
CA_zinc["wt_AA"].replace(amino_acid_mapping, inplace=True)


CG_zinc = compute_min_distances_to_zn(
    f"{wkdir}mutatex/pdb/FCY1Cg_monomer_formated.pdb", "A"
)
CG_zinc["Species"] = "CG"
CG_zinc["wt_AA"].replace(amino_acid_mapping, inplace=True)

zinc_dist = pd.concat([SC_zinc, CN_zinc, AN_zinc, CA_zinc, CG_zinc])
zinc_dist.to_csv(f"{wkdir}/features/zinc_dist.csv")
