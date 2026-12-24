import pandas as pd
import numpy as np
import torch
import random
def sigmoid(z):
    return 1/(1+np.exp(-z))
df = pd.read_csv('dataset_train.csv', sep=',')
features = ['Astronomy', 'Herbology', 'Divination', 'Muggle Studies',
        'Ancient Runes', 'History of Magic', 'Transfiguration',
        'Potions', 'Charms', 'Flying']
means_by_house = {}
for house in df['Hogwarts House'].dropna().unique():
    means_by_house[house] = {}
    house_data = df[df['Hogwarts House'] == house]
    for col in features:
        means_by_house[house][col] = house_data[col].mean()
for i in df.index:
    house = df.loc[i, 'Hogwarts House']
    if pd.isna(house):
        continue
    for col in features:
        if pd.isna(df.loc[i, col]):
            df.loc[i, col] = means_by_house[house][col]
df=df.drop(columns=['Arithmancy','Defense Against the Dark Arts','Care of Magical Creatures'])

random.seed(0)
np.random.seed(0)
torch.manual_seed(0)
torch.cuda.manual_seed(0)
torch.backends.cudnn.deterministic = True
indices = np.random.permutation(len(df))

train_idx = indices[:int(0.7 * len(df))]
val_idx = indices[int(0.7 * len(df)):int(0.85 * len(df))]
test_idx = indices[int(0.85 * len(df)):]
X_raw = df[features].values
y_all = df['Hogwarts House'].values

means = X_raw[train_idx].mean(axis=0)
stds = X_raw[train_idx].std(axis=0)
X = (X_raw - means) / stds
X_train, y_train = X[train_idx], y_all[train_idx]
X_val, y_val = X[val_idx], y_all[val_idx]
X_test, y_test = X[test_idx], y_all[test_idx]
def train_one_vs_all(X, y, lr, epochs):
    m, n = X.shape
    theta = np.zeros(n)
    for epoch in range(epochs):
        h = sigmoid(X @ theta)
        loss = - (1.0 / m) * np.sum(
            y * np.log(h + 1e-9) + (1 - y) * np.log(1 - h + 1e-9)
        )
        gradient = (1.0 / m) * X.T @ (h - y)
        theta -= lr * gradient
        print(f"   Epoch {epoch}, Loss: {loss:.4f}")
    return theta
classes = sorted(np.unique(y_all))
thetas = []

for cls in classes:
    y_binary = np.where(y_train == cls, 1.0, 0.0)
    theta = train_one_vs_all(X_train, y_binary, lr=0.1, epochs=1500)
    thetas.append(theta)
thetas = np.array(thetas)


for name, X_set, y_set in [("Train", X_train, y_train), ("Val", X_val, y_val), ("Test", X_test, y_test)]:
    scores = X_set @ thetas.T
    pred_idx = np.argmax(scores, axis=1)
    predictions = np.array(classes)[pred_idx]
    accuracy = np.mean(predictions == y_set)
    print(f"Точность на {name}: {accuracy * 100:.2f}%")

thetas = np.array(thetas)
weights_df = pd.DataFrame(thetas, index=classes, columns=features)
weights_df.to_csv('weights.csv')

params_df = pd.DataFrame({'mean': means, 'std': stds}, index=features)
params_df.to_csv('params.csv')


def train_sgd(X, y, lr, epochs):
    m, n = X.shape
    theta = np.zeros(n)
    for epoch in range(epochs):
        loss = 0
        indices = np.random.permutation(m)
        for i in indices:
            xi = X[i:i + 1]
            yi = y[i:i + 1]
            h = sigmoid(xi @ theta)
            gradient = xi.T @ (h - yi)
            theta -= lr * gradient
            loss += - (1.0 / m)* (yi * np.log(h + 1e-9) + (1 - yi) * np.log(1 - h + 1e-9))[0]
        print(f"   Epoch {epoch}, Loss: {loss:.4f}")
    return theta


def train_mini_batch_sgd(X, y, lr, epochs, batch_size):
    m, n = X.shape
    theta = np.zeros(n)
    for epoch in range(epochs):
        loss = 0
        indices = np.random.permutation(m)
        for start in range(0, m, batch_size):
            batch_idx = indices[start:start + batch_size]
            X_batch = X[batch_idx]
            y_batch = y[batch_idx]
            h = sigmoid(X_batch @ theta)
            gradient = (1.0 / len(X_batch)) * X_batch.T @ (h - y_batch)
            theta -= lr * gradient
            loss += - (1.0 / len(X_batch)) * np.sum(
                y_batch * np.log(h + 1e-9) + (1 - y_batch) * np.log(1 - h + 1e-9)
            )

        loss = loss / (m / batch_size)
        print(f"   Epoch {epoch}, Loss: {loss:.4f}")
    return theta

theta_sgd = train_sgd(X_train, y_binary, lr=0.1, epochs=100)
theta_mini = train_mini_batch_sgd(X_train, y_binary, lr=0.1, epochs=100, batch_size=100)