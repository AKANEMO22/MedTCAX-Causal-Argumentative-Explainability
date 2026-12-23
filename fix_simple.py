import nbformat
path = 'causal_argumentation-main/simple_workflow.ipynb'
with open(path, 'r', encoding='utf-8') as f:
    nb = nbformat.read(f, as_version=4)

count = 0
for cell in nb.cells:
    if cell.cell_type == 'code' and 'cat_cols_filter' in cell.source:
        cell.source = cell.source.replace(
            "cat_cols_filter = [c for c in features if df[c].dtype == 'object']",
            "cat_cols_filter = X_clean.select_dtypes(exclude=[np.number]).columns.tolist()"
        )
        count += 1

with open(path, 'w', encoding='utf-8') as f:
    nbformat.write(nb, f)

print(f'Replaced {count} occurrences in simple_workflow.ipynb')
