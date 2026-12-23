import pandas as pd
import numpy as np
from ucimlrepo import fetch_ucirepo
from sklearn.ensemble import RandomForestClassifier

dataset = fetch_ucirepo(id=17)
X = dataset.data.features
y = dataset.data.targets
y = (y['Diagnosis'] == 'M').astype(int)

rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X, y)
imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)

corr = X.corr(method='spearman')

selected_features = []
for feat in imp.index:
    if len(selected_features) == 10:
        break
    is_correlated = False
    for sel in selected_features:
        if abs(corr.loc[feat, sel]) > 0.75:
            is_correlated = True
            break
    if not is_correlated:
        selected_features.append(feat)

print('Selected 10 Independent Features:')
for i, f in enumerate(selected_features):
    print(f'{i+1}. {f} (Importance: {imp[f]:.4f})')

