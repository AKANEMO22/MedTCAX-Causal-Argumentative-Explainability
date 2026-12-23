import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from ucimlrepo import fetch_ucirepo

print('Loading dataset...')
dataset = fetch_ucirepo(id=17)
X = dataset.data.features
y = dataset.data.targets

# Create dataframe
df = pd.concat([X, y], axis=1)
df['Diagnosis'] = (df['Diagnosis'] == 'M').astype(int)

# 1. Correlation Analysis
corr_matrix = X.corr().abs()
upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
high_corr = [column for column in upper.columns if any(upper[column] > 0.9)]
print(f'\nHighly correlated features (> 0.9): {len(high_corr)}')
for col in upper.columns:
    for row in upper.index:
        if upper.loc[row, col] > 0.9:
            print(f' - {row} & {col}: {upper.loc[row, col]:.4f}')

# 2. Random Forest Importance
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X.fillna(X.mean()), df['Diagnosis'])

importances = pd.DataFrame({'Feature': X.columns, 'Importance': rf.feature_importances_}).sort_values('Importance', ascending=False)
print('\nTop 15 Feature Importances:')
print(importances.head(15))

# Check the specific 9 features used in notebook
notebook_feats = ['concave_points3', 'concave_points1', 'perimeter3', 'area3', 'radius3', 'perimeter1', 'concavity1', 'area1', 'radius1']
print('\nCorrelations among notebook features:')
nb_corr = X[notebook_feats].corr()
for i in range(len(notebook_feats)):
    for j in range(i+1, len(notebook_feats)):
        if abs(nb_corr.iloc[i, j]) > 0.8:
            print(f' - {notebook_feats[i]} & {notebook_feats[j]}: {nb_corr.iloc[i, j]:.4f}')
