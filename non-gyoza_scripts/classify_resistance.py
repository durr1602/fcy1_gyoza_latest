"""
Script to classify resistant/sensitive variants.
"""

### Libraries
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
%matplotlib inline
plt.rcParams['svg.fonttype'] = 'none'

### Output
df_outpath = "../non-gyoza_results/df/resistance_labels.csv"
plot_outpath = "../non-gyoza_results/graphs/res_thresh.svg"

### Input
delta_s_path = '../non-gyoza_results/df/delta_s.csv'
df = pd.read_csv(delta_s_path, index_col=0)

### Get sequence type (nonsense or other)
df["seq_type"] = df.apply(lambda row: "nonsense" if row.alt_aa == "*" else "other", axis=1)

### Get mean/sd for nonsense mutants
nonsense_params = df[df.alt_aa == "*"][["CN__s","SC__s"]].agg(['mean','std']).T
nonsense_params['z2'] = nonsense_params['mean'] - 2*nonsense_params['std']

### Plot thresholds
fig, (ax1, ax2) = plt.subplots(nrows=1, ncols=2, figsize=(10, 4))

sns.histplot(df, x='SC__s',
             hue='seq_type', common_norm=False,
             element='step', ax=ax1
            )
ax1.axvline(x=nonsense_params.at['SC__s','z2'].item(), color='.8', ls='--')
ax1.set_xlabel('Resistance score')
ax1.set_title('S. cerevisiae')

sns.histplot(df, x='CN__s',
             hue='seq_type', common_norm=False,
             element='step', ax=ax2
            )
ax2.axvline(x=nonsense_params.at['CN__s','z2'].item(), color='.8', ls='--')
ax2.set_xlabel('Resistance score')
ax2.set_title('C. neoformans')
plt.savefig(plot_outpath, format='svg', dpi=300)

### Classification
def get_label(v, df, thresh_tuple):
    if np.isnan(v):
        return np.nan
    elif v > df.at[thresh_tuple].item():
        return 'resistant'
    else:
        return 'sensitive'


df['CN__label'] = df.CN__s.apply(lambda x: get_label(x, nonsense_params, ('CN__s', 'z2')))
df['SC__label'] = df.SC__s.apply(lambda x: get_label(x, nonsense_params, ('SC__s', 'z2')))
df.to_csv(df_outpath, index=False)