"""Plot correlation between replicates.

This script is adapted from gyoza v1.2.0 scripts.plot_scores.py
"""

import os
import pandas as pd
from scipy import stats
import seaborn as sns
import matplotlib.pyplot as plt

plt.rcParams["svg.fonttype"] = "none"


def concatenate_df(df_files):
    r"""Opens and concatenates multiple dataframes.

    Parameters
    ----------
    df_files : list of str
        List of paths to CSV-formatted dataframes.

    Returns
    -------
    pandas.DataFrame
        Single concatenated dataframe.
    """
    list_df = []
    for f in df_files:
        list_df.append(pd.read_csv(f))
    df = pd.concat(list_df, ignore_index=True)
    return df


def plot_replicate_scatter(df, spearman_df, outpath):
    r"""Plot correlation between first two replicates, for each sample group.

    Parameters
    ----------
    df : pandas.DataFrame
        Dataframe of functional impact scores. Should contain columns:

        * ``Sample attributes`` (**str**, sample group identifier)
        * ``Compared timepoints`` (**str**)
        * ``r1`` (**str**, first replicate)
        * ``r2`` (**str**, second replicate)

    spearman_df : pandas.DataFrame
        Dataframe of Spearman correlation coeffs and p-values, with:

        * ``Sample attributes`` (**str**, sample group identifier)
        * ``Compared timepoints`` (**str**)
        * ``rho`` (**float**)
        * ``pval`` (**float**)

    outpath : str
        Path to save scatter plot as SVG (should end with ``.svg``).
    """
    sns.set_theme(
        rc={
            "font.family": "Arial",
            "font.size": 7,
            "legend.title_fontsize": 7,
            "legend.fontsize": 7,
            "axes.labelsize": 7,
            "axes.titlesize": 7,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "xtick.major.pad": 2,
            "ytick.major.pad": 2,
            "xtick.bottom": True,
            "ytick.left": True,
            "xtick.major.size": 2,
            "ytick.major.size": 2,
        },
        style="ticks",
    )

    g = sns.lmplot(
        df,
        x="r1",
        y="r2",
        col="Sample attributes",
        col_wrap=3,
        hue="Compared timepoints",
        palette="mako",
        height=1.5,
        legend=False,
        scatter_kws={"s": 8, "alpha": 0.2},
    )

    color_map = dict(zip(["T1", "T2", "T3"], sns.color_palette("mako", 3)))

    for ax, attr in zip(g.axes.flat, g.col_names):
        sub = spearman_df[spearman_df["Sample attributes"] == attr]

        for j, (_, row) in enumerate(sub.iterrows()):
            ax.text(
                0.05,
                0.90 - 0.1 * j,  # vertical offset
                f"{row['Compared timepoints']}: ρ={row['rho']:.2f}",
                color=color_map[row["Compared timepoints"]],
                transform=ax.transAxes,
                ha="left",
            )

    g.set_titles(col_template="{col_name}")
    g.set_axis_labels("Selection coefficient (r1)", "Selection coefficient (r2)")
    plt.savefig(outpath, format="svg", dpi=300)
    plt.savefig(f"{outpath.split('.svg')[0]}.png", format="png", dpi=300)
    return


def main(df_files, outpath):
    r"""Aggregate data and plot correlation between replicates.

    Parameters
    ----------
    df_files : list of str
        List of paths to CSV-formatted dataframes.
    outpath : str
        Path to save scatter plots as SVG (should end with ``.svg``).
    """
    df = concatenate_df(df_files)
    df["Replicate"] = df["Replicate"].astype(str)

    # Reshape dataframe
    repwide = df.pivot(
        index=["Sample attributes", "Nham_aa", "aa_seq", "Compared timepoints"],
        columns="Replicate",
        values="s",
    ).reset_index()

    # Rename sample attributes <> titles
    label_map = {
        "CN__a__F1": "CnCD $\it{MATa}$ F1",
        "CN__a__F2": "CnCD $\it{MATa}$ F2",
        "CN__a__F3": "CnCD $\it{MATa}$ F3",
        "CN__alp__F1": "CnCD $\it{MATα}$ F1",
        "CN__alp__F2": "CnCD $\it{MATα}$ F2",
        "CN__alp__F3": "CnCD $\it{MATα}$ F3",
        "SC__a__F1": "ScCD $\it{MATa}$ F1",
        "SC__a__F2": "ScCD $\it{MATa}$ F2",
        "SC__a__F3": "ScCD $\it{MATa}$ F3",
        "SC__alp__F1": "ScCD $\it{MATα}$ F1",
        "SC__alp__F2": "ScCD $\it{MATα}$ F2",
        "SC__alp__F3": "ScCD $\it{MATα}$ F3",
    }
    repwide["Sample attributes"] = repwide["Sample attributes"].map(label_map)

    # Spearman correlation
    stats_df = (
        repwide.dropna(subset=["r1", "r2"], how="any")
        .groupby(["Sample attributes", "Compared timepoints"])[["r1", "r2"]]
        .apply(lambda x: stats.spearmanr(x["r1"], x["r2"]))
        .apply(pd.Series)
        .rename(columns={0: "rho", 1: "pval"})
        .reset_index()
    )

    plot_replicate_scatter(repwide, stats_df, outpath)

    return


if __name__ == "__main__":
    import os

    filedir = "../results/df/agg_aa/"
    main(
        [os.path.join(filedir, f) for f in os.listdir(filedir)],
        "../non-gyoza_results/graphs/replicates.svg",
    )
