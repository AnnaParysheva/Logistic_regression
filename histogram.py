import pandas as pd
import matplotlib.pyplot as plt
import math
df = pd.read_csv('dataset_train.csv', sep=',')
skip = ('Index', 'Hogwarts House')
features = [
    c for c in df.columns
    if c not in skip and pd.api.types.is_numeric_dtype(df[c])
]

houses = df['Hogwarts House'].dropna().unique()

n = len(features)
cols = 4
rows = math.ceil(n / cols)

fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows), constrained_layout=True)
axes = axes.flatten()

for ax, col in zip(axes, features):
    for house in houses:
        vals = df.loc[df['Hogwarts House'] == house, col].dropna()
        ax.hist(vals, bins=20, alpha=0.5, label=house)
    ax.set_title(col, fontsize=10)
    ax.legend(fontsize=6)
for ax in axes[n:]:
    ax.axis('off')

plt.show()