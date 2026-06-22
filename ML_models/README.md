## Machine learning contents

### Directories

- `features/` – Raw feature files used for model training and prediction.
- `figures/` – Scripts-generated figures used during the analysis.
- `scripts/` – Machine learning, analysis and figure-generation scripts.

### Data and model outputs

- `FungAMR_070425.csv` – FungAMR database (see provenance note below).
- `FCY1_CN_model_results.csv` – Prediction results for the *Candida neoformans* trained model.
- `FCY1_SC_model_results.csv` – Prediction results for the *Saccharomyces cerevisiae* trained model.
- `Table_X_Orthologs_predictions.csv` – Ortholog-based resistance predictions.

### Machine learning models

- `best_model_CN.joblib` – Trained best model for *C. neoformans*.
- `best_model_SC.joblib` – Trained best model for *S. cerevisiae*.
- `ML_metrics_phenotype_prediction_CN_model.csv` – Performance metrics for the *C. neoformans* models tested.
- `ML_metrics_phenotype_prediction_SC_model.csv` – Performance metrics for the *S. cerevisiae* models tested.

### Figures

- `expended_fig_CN_model.*` – Supplementary figure for the *C. neoformans* model.
- `expended_fig_SC_model.*` – Extended figure for the *S. cerevisiae* model.
- `Supp_Fig_Epistasis.*` – Final supplementary figure illustrating epistatic interactions.
- `supp_fig_epistasis_ortho_sp_CN_model.*` – Panel for Supplementary Figure Epistasis showing results for the *C. neoformans* model.
- `supp_fig_epistasis_ortho_sp_SC_model.*` – Panel for Supplementary Figure Epistasis showing results for the *S. cerevisiae* model.
- `supp_fig_shap_waterfall.*` – SHAP waterfall plots illustrating example predictions.

### Provenance

`FungAMR_070425.csv` was copied without modification from the FungAMR repository associated with:

> Bédard et al. (2025). *FungAMR: a comprehensive database for investigating fungal mutations associated with antimicrobial resistance*. Nature Microbiology.

Repository: https://github.com/Landrylab/FungAMR
