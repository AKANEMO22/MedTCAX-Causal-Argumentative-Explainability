import nbformat
path = 'causal_argumentation-main/causal_arg_with_tier.ipynb'
with open(path, 'r', encoding='utf-8') as f:
    nb = nbformat.read(f, as_version=4)

old_features = "features = ['concave_points3', 'concave_points1', 'perimeter3', 'area3', 'radius3', 'perimeter1', 'concavity1', 'area1', 'radius1']"
new_features = "features = ['radius3', 'texture3', 'smoothness3', 'compactness3', 'concavity3', 'symmetry3', 'fractal_dimension3', 'texture2', 'smoothness2', 'symmetry2']"

old_tiers = """tier_groups = {
    1: ['radius1', 'perimeter1', 'area1', 'concavity1', 'concave_points1'],
    2: ['radius3', 'perimeter3', 'area3', 'concave_points3'],
    3: ['Diagnosis']
}"""

new_tiers = """tier_groups = {
    1: ['texture2', 'smoothness2', 'symmetry2'],
    2: ['radius3', 'texture3', 'smoothness3', 'compactness3', 'concavity3', 'symmetry3', 'fractal_dimension3'],
    3: ['Diagnosis']
}"""

for cell in nb.cells:
    if cell.cell_type == 'code':
        if 'fetch_ucirepo(id=17)' in cell.source:
            cell.source = cell.source.replace(old_features, new_features)
        elif 'outputs_breast_cancer/fci_experiment' in cell.source:
            cell.source = cell.source.replace(old_tiers, new_tiers)

with open(path, 'w', encoding='utf-8') as f:
    nbformat.write(nb, f)
print('Updated features and tiers for Breast Cancer.')
