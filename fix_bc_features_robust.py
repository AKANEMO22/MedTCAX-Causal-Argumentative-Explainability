import nbformat
path = 'causal_argumentation-main/causal_arg_with_tier.ipynb'
with open(path, 'r', encoding='utf-8') as f:
    nb = nbformat.read(f, as_version=4)

new_features_line = "features = ['radius3', 'texture3', 'smoothness3', 'compactness3', 'concavity3', 'symmetry3', 'fractal_dimension3', 'texture2', 'smoothness2', 'symmetry2']"

new_tiers = """tier_groups = {
    1: ['texture2', 'smoothness2', 'symmetry2'],
    2: ['radius3', 'texture3', 'smoothness3', 'compactness3', 'concavity3', 'symmetry3', 'fractal_dimension3'],
    3: ['Diagnosis']
}"""

for cell in nb.cells:
    if cell.cell_type == 'code':
        if 'fetch_ucirepo(id=17)' in cell.source:
            lines = cell.source.split('\n')
            for i, line in enumerate(lines):
                if line.startswith('features ='):
                    lines[i] = new_features_line
            cell.source = '\n'.join(lines)
        elif 'outputs_breast_cancer/fci_experiment' in cell.source:
            # We already updated tier_groups in the previous step, but let's just forcefully replace it if it's there
            # Using regex to replace the tier_groups dict block
            import re
            cell.source = re.sub(r'tier_groups = \{.*?\n\}', new_tiers, cell.source, flags=re.DOTALL)

with open(path, 'w', encoding='utf-8') as f:
    nbformat.write(nb, f)
print('Robustly updated features and tiers for Breast Cancer.')
