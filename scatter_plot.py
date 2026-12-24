import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
df = pd.read_csv('dataset_train.csv', sep=',')
numeric_df = df.select_dtypes(include='number').drop(columns=['Index'], errors='ignore')
numeric_df = numeric_df.dropna()
df_corr = np.corrcoef(numeric_df.values.T)
df_corr = pd.DataFrame(df_corr, columns=numeric_df.columns, index=numeric_df.columns)
print(df_corr.to_string())
f, ax = plt.subplots(figsize=(15, 10))
sns.heatmap(df_corr, mask=np.zeros_like(df_corr, dtype=np.bool), cmap = "BrBG", ax=ax)
plt.tight_layout()
plt.show()

feature1 = 'Astronomy'
feature2 = 'Defense Against the Dark Arts'
plt.figure(figsize=(10, 6))
for house in df['Hogwarts House'].dropna().unique():
    subset = df[df['Hogwarts House'] == house]
    plt.scatter(subset[feature1], subset[feature2], label=house, alpha=0.5, s=15)

plt.title(f'Диаграмма рассеяния: {feature1} и {feature2}')
plt.xlabel(feature1)
plt.ylabel(feature2)
plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()