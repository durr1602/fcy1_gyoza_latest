#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon May 19 13:41:21 2025

@author: alicia
"""

import numpy as np
import pandas as pd
from Bio.PDB import PDBParser
import os

wkdir = "/home/alicia/Documents/antifungal_project/comparative_dms_fcy1/"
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


def compute_residue_flexibility_from_chains(chain1, chain2):
    # Map residues by (resid, resname) for safe access
    res1_dict = {
        (res.id[1], res.resname): res
        for res in chain1
        if res.id[0] == " " and "CA" in res
    }
    res2_dict = {
        (res.id[1], res.resname): res
        for res in chain2
        if res.id[0] == " " and "CA" in res
    }

    common_keys = set(res1_dict.keys()) & set(res2_dict.keys())
    results = []

    for key in sorted(common_keys):  # sorted by residue number
        ca1 = res1_dict[key]["CA"]
        ca2 = res2_dict[key]["CA"]
        dist = np.linalg.norm(ca1.coord - ca2.coord)
        results.append({"position": key[0], "wt_AA": key[1], "ca_rmsd": dist})

    return pd.DataFrame(results)


# CN
parser = PDBParser(QUIET=True)
open_structure = parser.get_structure(
    "open",
    "/home/alicia/Documents/antifungal_project/comparative_dms_fcy1/features/flexibility/FCY1Cn_open_monomer_superimposed.pdb",
)
closed_structure = parser.get_structure(
    "closed",
    "/home/alicia/Documents/antifungal_project/comparative_dms_fcy1/features/flexibility/FCY1Cn_closed_monomer.pdb",
)

chain_open = open_structure[0]["B"]
chain_closed = closed_structure[0]["A"]

flex_CN = compute_residue_flexibility_from_chains(chain_open, chain_closed)
flex_CN["Species"] = "CN"
flex_CN["wt_AA"].replace(amino_acid_mapping, inplace=True)


# SC
parser = PDBParser(QUIET=True)
open_structure = parser.get_structure(
    "open",
    "/home/alicia/Documents/antifungal_project/comparative_dms_fcy1/features/flexibility/FCY1Sc_open_monomer.pdb",
)
close_structure = parser.get_structure(
    "closed",
    "/home/alicia/Documents/antifungal_project/comparative_dms_fcy1/features/flexibility/FCY1Sc_closed_monomer_superimposed.pdb",
)

chain_open = open_structure[0]["B"]
chain_closed = close_structure[0]["A"]

flex_SC = compute_residue_flexibility_from_chains(chain_open, chain_closed)
flex_SC["Species"] = "SC"
flex_SC["wt_AA"].replace(amino_acid_mapping, inplace=True)

flexibility = pd.concat([flex_CN, flex_SC])
flexibility.to_csv(f"{wkdir}features/flexibility.csv")
