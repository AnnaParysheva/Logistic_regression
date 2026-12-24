import pandas as pd
import numpy as np
weights_df = pd.read_csv('weights.csv', index_col=0)
params_df = pd.read_csv('params.csv', index_col=0)

classes = weights_df.index.tolist()
features = weights_df.columns.tolist()
means = params_df['mean'].values
stds = params_df['std'].values
thetas = weights_df.values

df_test = pd.read_csv('dataset_test.csv')
for col in features:
    test_mean = df_test[col].mean()
    df_test[col] = df_test[col].fillna(test_mean)
X_raw = df_test[features].values
X_norm = (X_raw - means) / stds
scores = X_norm @ thetas.T
pred_idx = np.argmax(scores, axis=1)
predictions = [classes[i] for i in pred_idx]
result = pd.DataFrame({'Index':df_test['Index'].values, 'Hogwarts House': predictions})
result.to_csv('houses.csv', index=False)
