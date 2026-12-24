import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv('dataset_train.csv')
features = [c for c in df.select_dtypes('number').columns if c != 'Index']
df_plot = df[features + ['Hogwarts House']].dropna()
sns.pairplot(df_plot, hue='Hogwarts House')
plt.show()