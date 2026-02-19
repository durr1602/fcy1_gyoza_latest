"""
Script to classify resistant/sensitive variants.
"""

### Libraries
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from upsetplot import from_indicators
from upsetplot import UpSet

plt.rcParams["svg.fonttype"] = "none"

### Output
df_outpath = "../non-gyoza_results/df/resistance_labels.csv"
missense_outpath = "../non-gyoza_results/df/missense.csv"
thresh_outpath = "../non-gyoza_results/graphs/res_thresh.svg"
upset_outpath = "../non-gyoza_results/graphs/upsetplot.svg"

### Input
delta_s_path = "../non-gyoza_results/df/delta_s.csv"
df = pd.read_csv(delta_s_path, index_col=0)

### Get sequence type (nonsense or other)
df["seq_type"] = df.apply(
    lambda row: "nonsense" if row.alt_aa == "*" else "other", axis=1
)

### Get mean/sd for nonsense mutants
nonsense_params = df[df.alt_aa == "*"][["CN__s", "SC__s"]].agg(["mean", "std"]).T
nonsense_params["z2"] = nonsense_params["mean"] - 2 * nonsense_params["std"]

### Plot thresholds
fig, (ax1, ax2) = plt.subplots(nrows=1, ncols=2, figsize=(10, 4))

sns.histplot(df, x="SC__s", hue="seq_type", common_norm=False, element="step", ax=ax1)
ax1.axvline(x=nonsense_params.at["SC__s", "z2"].item(), color=".8", ls="--")
ax1.set_xlabel("Resistance score")
ax1.set_title("ScCD")

sns.histplot(df, x="CN__s", hue="seq_type", common_norm=False, element="step", ax=ax2)
ax2.axvline(x=nonsense_params.at["CN__s", "z2"].item(), color=".8", ls="--")
ax2.set_xlabel("Resistance score")
ax2.set_title("CnCD")
plt.savefig(thresh_outpath, format="svg", dpi=300)


### Classification
def get_label(v, df, thresh_tuple):
    if np.isnan(v):
        return np.nan
    elif v > df.at[thresh_tuple].item():
        return "resistant"
    else:
        return "sensitive"


df["CN__label"] = df.CN__s.apply(
    lambda x: get_label(x, nonsense_params, ("CN__s", "z2"))
)
df["SC__label"] = df.SC__s.apply(
    lambda x: get_label(x, nonsense_params, ("SC__s", "z2"))
)
df.to_csv(df_outpath, index=False)

## UpsetPlot
parse_dict = {"resistant": True, "sensitive": False}
ScnoWT = df[(df.alt_aa != df.SC__wtaa)]
missense = df[
    (df.alt_aa != df.CN__wtaa) & (df.alt_aa != df.SC__wtaa) & (df.alt_aa != "*")
]
noNA = missense.dropna(subset=["CN__label", "SC__label"])

# Export
noNA.to_csv(missense_outpath, index=False)

bincat = (
    noNA[["CN__label", "SC__label"]]
    .replace(parse_dict)
    .rename(columns={"CN__label": "CnCD", "SC__label": "ScCD"})
)

# For this plot, all sizes are doubled and the graph is ultimately reduced by 50% for the final panel

rc_dict = {
    "font.family": "Arial",
    "font.size": 10,
    "axes.linewidth": 2,
    "grid.linewidth": 2,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "xtick.major.pad": 2,
    "ytick.major.pad": 2,
    "xtick.major.size": 4,
    "ytick.major.size": 4,
}

upset_obj = UpSet(
    from_indicators(["ScCD", "CnCD"], data=bincat),
    orientation="horizontal",
    facecolor="#cd9abe",
    other_dots_color="#F1F1F1",
    show_percentages=True,
    show_counts=True,
    sort_by="cardinality",
    element_size=None,
    intersection_plot_elements=3,  # height/width of intersection barplot in matrix elements
    totals_plot_elements=1,  # width/height of totals barplot in matrix elements
)

fig = plt.figure(figsize=(4, 3.8))

with plt.rc_context(rc_dict):
    d = upset_obj.plot(
        fig=fig
    )  # Assigns all plots to a dictionary containing axes subplots - same keys as gridspec returned by upset_obj.make_grid()

axt = d["totals"]
axm = d["matrix"]
ax0 = d[
    "intersections"
]  # Key corresponding to stacked barplot ('intersections' = intersection barplot)

ax0.set_ylabel("# Mutants")  # (unique aminoacid sequences)

for i in [0, 1]:
    axt.get_children()[i].set_color("#cd9abe")
    axt.get_children()[i].set_edgecolor("#ba6aa5")
    axt.get_children()[i].set_linewidth(2)

axm.get_children()[0].set_edgecolor("#ba6aa5")
axm.get_children()[0].set_linewidth(2)

for i in [0, 1, 2, 3]:
    ax0.get_children()[i].set_linewidth(2)
    if i > 1:
        ax0.get_children()[i].set_color("grey")
        ax0.get_children()[i].set_edgecolor("k")
    elif i == 0:
        ax0.get_children()[i].set_color("#F1F1F1")
        ax0.get_children()[i].set_edgecolor("#b0b0b0")
    else:
        ax0.get_children()[i].set_edgecolor("#ba6aa5")

plt.savefig(upset_outpath, format="svg", dpi=300)
