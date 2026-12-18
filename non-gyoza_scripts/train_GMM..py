"""
Script to train GMM to set classification threshold.

3 classes to start -. let`s see what the ML says, we can regroup 'intermediate' with either WT-like or LOF
"""

### Libraries
import json
import pandas as pd
from sklearn.mixture import GaussianMixture
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

plt.rcParams["svg.fonttype"] = "none"

### Output
thresh_json_outpath = "../non-gyoza_results/classification_thresholds.json"
gmm_outpath = "../non-gyoza_results/graphs/gmm.png"

### Input
delta_s_path = "../non-gyoza_results/df/delta_s.csv"
df = pd.read_csv(delta_s_path, index_col=0)

### Params
min_s = -0.6
max_s = 1.2

### GMM
seed = 42
proba_list = []
mode_stats_list = []

for species in ["SC", "CN"]:
    GMMdf = df[(df.alt_aa != "*") & (df.alt_aa != df[f"{species}__wtaa"])].dropna(
        subset=f"{species}__s"
    )
    X = GMMdf[[f"{species}__s"]].values.reshape(-1, 1)
    model = GaussianMixture(n_components=3, random_state=seed, n_init=10).fit(X, y=None)

    # Label based on mean of predicted mode
    order = np.argsort(model.means_.ravel())
    rank = np.argsort(order)
    GMMdf["label"] = rank[model.predict(X)]

    # Save mean/sd
    stats = (
        GMMdf.groupby("label")[[f"{species}__s"]]
        .agg(mean=(f"{species}__s", "mean"), sd=(f"{species}__s", "std"))
        .reset_index(names="label")
    )
    stats["species"] = species
    mode_stats_list.append(stats)

    x = np.linspace(min_s, max_s, len(GMMdf))
    logprob = model.score_samples(x.reshape(-1, 1))
    responsibilities = model.predict_proba(x.reshape(-1, 1))[:, order]
    pdf = np.exp(logprob)
    pdf_individual = responsibilities * pdf[:, np.newaxis]

    # Convert to dataframe
    indiv_df = pd.DataFrame(pdf_individual).rename(columns=str)
    indiv_df["total"] = pdf
    indiv_df["Resistance score"] = x
    indiv_df = indiv_df.melt(
        id_vars="Resistance score", var_name="label", value_name="Probability"
    )
    indiv_df["Species"] = species
    proba_list.append(indiv_df)

proba_df = pd.concat(proba_list, ignore_index=True)
mode_stats = pd.concat(mode_stats_list, ignore_index=True)

# Rename predicted labels based on biological interpretation
proba_df["label"] = proba_df["label"].replace(
    {"0": "WT-like", "1": "intermediate", "2": "LOF-like"}
)
mode_stats["label"] = mode_stats["label"].replace(
    {0: "WT-like", 1: "intermediate", 2: "LOF-like"}
)

# Z-score based thresholds
mode_stats["plus_z2"] = mode_stats["mean"] + 2 * mode_stats["sd"]
mode_stats["minus_z2"] = mode_stats["mean"] - 2 * mode_stats["sd"]

thresh_dict = {}
for sp in ["CN", "SC"]:
    thresh_dict[sp] = {
        "WT": mode_stats.loc[
            (mode_stats.label == "WT-like") & (mode_stats.species == sp), "plus_z2"
        ].item(),
        "LOF": mode_stats.loc[
            (mode_stats.label == "LOF-like") & (mode_stats.species == sp), "minus_z2"
        ].item(),
    }
with open(thresh_json_outpath, "w") as f:
    json.dump(thresh_dict, f)

# Purge graph space
sns.set_theme(
    rc={
        "font.family": "Arial",
        "font.size": 8,
        "legend.title_fontsize": 8,
        "legend.fontsize": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "xtick.major.pad": 2,
        "ytick.major.pad": 2,
        "xtick.bottom": True,
        "ytick.left": True,
        "xtick.major.size": 2,
        "ytick.major.size": 2,
    },
    style="ticks",
)

label_cmap = {"WT-like": "black", "intermediate": "#E4C1D9", "LOF-like": "#C75DAB"}

fig = sns.relplot(
    proba_df[proba_df.label != "total"],
    col="Species",
    x="Resistance score",
    y="Probability",
    hue="label",
    palette=label_cmap,
    kind="line",
    height=2,
    legend=False,
    facet_kws={"sharey": False, "despine": False},
)

fig.set_titles(row_template="{row_name}", col_template="{col_name}")

for i, species in enumerate(["SC", "CN"]):
    fig.axes[0][i].hist(
        df[(df.alt_aa != df[f"{species}__wtaa"]) & (df.alt_aa != "*")][f"{species}__s"],
        bins=np.arange(min_s, max_s, 0.05),
        density=True,
        histtype="stepfilled",
        color=".8",
    )
    for m in ["WT", "LOF"]:
        fig.axes[0][i].axvline(
            x=thresh_dict[species][m], color=label_cmap[f"{m}-like"], ls="--"
        )

fig.savefig(gmm_outpath, dpi=300)
