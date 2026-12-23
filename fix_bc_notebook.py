import nbformat

path = 'causal_argumentation-main/causal_arg_with_tier.ipynb'
with open(path, 'r', encoding='utf-8') as f:
    nb = nbformat.read(f, as_version=4)

for cell in nb.cells:
    if cell.cell_type == 'code':
        if 'fetch_ucirepo(id=17)' in cell.source:
            # Rename df to df_bc in data preparation cell
            cell.source = cell.source.replace('df = pd.concat', 'df_bc = pd.concat')
            cell.source = cell.source.replace('df[''Diagnosis'']', 'df_bc[''Diagnosis'']')
            cell.source = cell.source.replace('df = df[features', 'df_bc = df_bc[features')
            cell.source = cell.source.replace('X_clean = df[features]', 'X_clean = df_bc[features]')
        elif 'outputs_breast_cancer/fci_experiment' in cell.source:
            # Rename df to df_bc in k_fold_baf_discovery call
            cell.source = cell.source.replace('k_fold_baf_discovery(\n    df,', 'k_fold_baf_discovery(\n    df_bc,')
            cell.source = cell.source.replace('k_fold_baf_discovery(df,', 'k_fold_baf_discovery(df_bc,')

with open(path, 'w', encoding='utf-8') as f:
    nbformat.write(nb, f)
print('Fixed df -> df_bc in Breast Cancer cells.')
