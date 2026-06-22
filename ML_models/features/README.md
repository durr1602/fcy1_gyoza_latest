# Feature Generation

This directory contains the feature files used for FCY1/CD variant effect prediction and the scripts used to generate them.

## Feature Provenance

| Feature | Files | Source |
|----------|---------|---------|
| Solvent accessibility (RSA) | `*_rsa.txt` | FreeSASA (`scripts/freesasa.sh`) |
| Buriedness | `buriedness*.csv`, `*_buriedness.csv` | Buriedness (https://github.com/rodogi/buriedness) |
| Contact matrices and conserved contacts | `conserved_contact.csv`, `conserved_contact_ortho.csv` | Custom script `scripts/contact_matrix.py` |
| Distance to catalytic zinc | `zinc_dist.csv` | Custom script `scripts/distance_zinc.py` |
| Flexibility | Included in final feature tables | Custom script `scripts/flexibility.py` |
| Stability (ΔΔG) | `*_mutations_ddgs.csv`, `FCY1_mutatex_fungAMR_results.csv` | FoldX through MutateX (`scripts/mutatex_20082025.sh`) |
| Conservation scores | `Cn_jet.res`, `Sc_jet.res`, `jet_conservation_scores_fcy1_ortho.csv` | JET2 |
| Evolutionary constraint scores | `gemme_scores_fcy1_ortho.csv` | GEMME |
| Protein language model scores | `FCY1_ortho_esm_missense_effect_scores.csv`, `FCY1_ortho_esm_scores_03_2026.csv` | ESM1b |
| Amino acid physicochemical properties | `aminoAcidProperties.txt` | ProtScale (ExPASy) |

## Scripts

- `buriedness.py` – parsing and processing buriedness outputs
- `contact_matrix.py` – contact matrix and conserved-contact feature generation
- `distance_zinc.py` – distance-to-zinc calculations
- `flexibility.py` – flexibility feature calculation
- `freesasa.sh` – solvent accessibility calculations with FreeSASA
- `repairPDB_20082025.sh` – FoldX structure preparation
- `mutatex_20082025.sh` – MutateX/FoldX mutational scanning workflow

## Final Datasets

- `FCY1_features.csv` – complete feature matrix for reference proteins
- `ortho/FCY1_features_ortho.csv` – complete feature matrix for FCY1 orthologs
