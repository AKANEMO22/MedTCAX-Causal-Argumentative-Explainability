import nbformat

path = 'causal_argumentation-main/causal_arg_with_tier.ipynb'
with open(path, 'r', encoding='utf-8') as f:
    nb = nbformat.read(f, as_version=4)

# Breast Cancer
for cell in nb.cells:
    if cell.cell_type == 'code' and 'fetch_ucirepo(id=17)' in cell.source:
        new_source = '''import pandas as pd
import numpy as np
import scipy.stats as stats
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt
from ucimlrepo import fetch_ucirepo

dataset = fetch_ucirepo(id=17)
X = dataset.data.features
y = dataset.data.targets

df = pd.concat([X, y], axis=1)
df['Diagnosis'] = (df['Diagnosis'] == 'M').astype(int)

features = ['concave_points3', 'concave_points1', 'perimeter3', 'area3', 'radius3', 'perimeter1', 'concavity1', 'area1', 'radius1']
# Drop missing values only for the selected features + target
df = df[features + ['Diagnosis']].dropna().reset_index(drop=True)

X_clean = df[features].copy()
y_clean = df['Diagnosis']

# Ensure numeric if needed
cat_cols = X_clean.select_dtypes(exclude=[np.number]).columns.tolist()
if cat_cols:
    from sklearn.preprocessing import OrdinalEncoder
    enc = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
    X_clean[cat_cols] = enc.fit_transform(X_clean[cat_cols].astype(str))

# 1. P-value
print("Evaluate Features using P-value:")
p_values = {}
for col in X_clean.columns:
    try:
        group0 = X_clean[y_clean == 0][col]
        group1 = X_clean[y_clean == 1][col]
        if len(group0) > 0 and len(group1) > 0:
            t_stat, p = stats.ttest_ind(group0, group1)
            p_values[col] = p
    except:
        pass

p_df = pd.DataFrame(list(p_values.items()), columns=['Feature', 'P-Value']).sort_values('P-Value')
print(p_df)

# 2. Random Forest Feature Importances
print("\\nEvaluate Features using Random Forest:")
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_clean, y_clean)

importances = pd.DataFrame({
    'Feature': X_clean.columns,
    'Importance': rf.feature_importances_
}).sort_values('Importance', ascending=False)
print(importances)'''
        cell.source = new_source

# MHR
for cell in nb.cells:
    if cell.cell_type == 'code' and 'fetch_ucirepo(id=863)' in cell.source:
        new_source = '''import pandas as pd
import numpy as np
import scipy.stats as stats
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt
from ucimlrepo import fetch_ucirepo

dataset = fetch_ucirepo(id=863)
X = dataset.data.features
y = dataset.data.targets

df = pd.concat([X, y], axis=1)
df['RiskLevel'] = df['RiskLevel'].apply(lambda x: 1 if str(x).lower().strip() == 'high risk' else 0)

features = ['Age', 'SystolicBP', 'DiastolicBP', 'BS', 'BodyTemp', 'HeartRate']
# Drop missing values only for the selected features + target
df = df[features + ['RiskLevel']].dropna().reset_index(drop=True)

X_clean = df[features].copy()
y_clean = df['RiskLevel']

# Ensure numeric if needed
cat_cols = X_clean.select_dtypes(exclude=[np.number]).columns.tolist()
if cat_cols:
    from sklearn.preprocessing import OrdinalEncoder
    enc = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
    X_clean[cat_cols] = enc.fit_transform(X_clean[cat_cols].astype(str))

# 1. P-value
print("Evaluate Features using P-value:")
p_values = {}
for col in X_clean.columns:
    try:
        group0 = X_clean[y_clean == 0][col]
        group1 = X_clean[y_clean == 1][col]
        if len(group0) > 0 and len(group1) > 0:
            t_stat, p = stats.ttest_ind(group0, group1)
            p_values[col] = p
    except:
        pass

p_df = pd.DataFrame(list(p_values.items()), columns=['Feature', 'P-Value']).sort_values('P-Value')
print(p_df)

# 2. Random Forest Feature Importances
print("\\nEvaluate Features using Random Forest:")
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_clean, y_clean)

importances = pd.DataFrame({
    'Feature': X_clean.columns,
    'Importance': rf.feature_importances_
}).sort_values('Importance', ascending=False)
print(importances)'''
        cell.source = new_source

with open(path, 'w', encoding='utf-8') as f:
    nbformat.write(nb, f)
print("Fixed BC and MHR cells.")
